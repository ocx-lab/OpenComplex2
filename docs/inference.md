# Inference with OpenComplex2

Follow the [installation guide](../README.md#install) and
[get access to the weights](../README.md#download-the-weights). Save `oc2_params.pt` in the repository root
to run the examples below. PyTorch 2.10 is recommended, though any existing PyTorch
2.6+ build for your hardware will work. To enable both small-molecule ligands (RDKit)
and local MSA search (HMMER and LMDB), install with `python -m pip install '.[all]'`.

Run `oc2 --help` for the full list of CLI flags and `oc2 --version` to check the
installed version.

| Task | Python API | Command line |
| --- | --- | --- |
| [Single prediction](#single-prediction) | `model.predict(target)` | `oc2 --ckpt oc2_params.pt --protein ACDEFGHIK` |
| [Ensemble sampling](#ensemble-sampling) | `model.sample(target, num_samples=3)` | `oc2 ... --num-samples 3` |
| [Recompute one index](#reproducibility) | `model.predict(target, sample_index=1)` | Python API only *(CLI starts at 0)* |
| [Multi-chain complex](#complexes-and-json-input) | `oc2.Complex.from_json(path)` | `oc2 ... --input-json FILE` |
| [Custom alignment](#multiple-sequence-alignments) | `oc2.Protein(seq, a3m=path)` | `oc2 ... --protein SEQ:FILE` |
| [Sequence parallelism (4 GPUs)](#sequence-parallelism) | `oc2.load_model(ckpt, sp_size=2)` | `torchrun --nproc-per-node=4 -m opencomplex2 --sp-size 2 ...` |

See also [outputs and mmCIF conventions](#prediction-outputs-and-mmcif),
[performance and memory controls](#performance-and-memory), and
[local MSA search](#local-msa-search).

## Sampling and reproducibility

### Single prediction

Load the checkpoint once and reuse the returned `Model` across sequential requests. The
snippet below uses the [synthetic alignment](../examples/protein.a3m) bundled with the
repository:

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
prediction = model.predict(protein)
print(prediction.summary())
```

`load_model` targets CUDA by default; for CPU execution, pass
`device="cpu", compile=False`. In single-process runs, `predict` always returns a
`Prediction` object (see [sequence parallelism](#sequence-parallelism) for
multi-process return behavior).

### Ensemble sampling

`model.sample` returns a lazy iterator that computes and yields one `Prediction` per
step. Reusing `model` and `protein` from above, the loop below prints each sample's
index, active spread code, and Cα radius of gyration (in Å), then recomputes the second
structure (`sample_index=1`) directly:

```python
for frame in model.sample(protein, num_samples=3, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

second = model.predict(protein, seed=7, sample_index=1, spread="idp")
print(second.summary())
```

You can run this workflow directly via
[`python examples/sample_ensemble.py`](../examples/sample_ensemble.py) (append
`--device cpu` for CPU execution). The equivalent CLI invocation writes all three
structures to disk:

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --num-samples 3 --seed 7 --spread idp --out-dir outputs/ensemble
```

`python -m opencomplex2` may be used interchangeably with `oc2`. Append
`--device cpu --no-compile` to any single-process CLI command for CPU inference.

### Spread presets and seeds

Both `predict` and `sample` default to `seed=42`, `spread="low"`, and `options=None`.
`predict` defaults to `sample_index=0`, whereas `sample` defaults to `num_samples=1`
and always begins at index `0` (matching the CLI). Seeds must be integers in
`[0, 4294967295]` (`2³² − 1`), and sample indices must be non-negative integers.

| Preset | Spread code(s) |
| --- | --- |
| `static` | `0` |
| `low`, `low_medium`, `medium` | `30`, `32`, `34` |
| `medium_high`, `high`, `very_high` | `37`, `41`, `45` |
| `idp` | `37, 41, 45` (cycled across sample indices) |

You can combine presets and numeric codes as a comma-separated string (or pass an `int`
or sequence of values in Python). Under `spread="idp"`, sample indices `0, 1, 2, 3`
use spread codes `37, 41, 45, 37`. When recomputing a specific index, pass the original
`spread` schedule and `options` so the index resolves to the same setting.
Use `oc2.parse_spread(["low", "idp"])` to expand the schedule into the tuple
`(30, 37, 41, 45)` without loading a model.

### Reproducibility

Because the CLI always starts at index `0`, use `model.predict` in Python when you want
to regenerate an individual member (such as `outputs/ensemble/sample_0001.cif` from the
ensemble command above) in a fresh process without computing earlier indices:

```python
second = model.predict(protein, seed=7, sample_index=1, spread="idp")
```

At index `0`, feature choices use the request seed and each rank starts
its noise generator at `seed + rank`. No model initialization draws are
consumed. For later indices, feature choices and CUDA noise use NumPy's
`SeedSequence([seed, sample_index])`. PyTorch CPU noise uses a permutation
of the combined sample index and process rank. For a fixed request seed and
grid, each pair has a distinct 32-bit noise seed. A CPU request therefore
supports up to `2**32 // sp_size**2` samples, with indices starting at zero.
Larger requests raise an error before sampling. The single-process limit
remains `2**32`. CUDA noise generation is unchanged.

Changing `num_samples`, stopping early or drawing random numbers between calls
leaves the other indices unchanged. Use each model sequentially from one thread.

Record the following metadata alongside saved structures to keep runs reproducible:

- **Inputs and weights:** Ordered chains, copy counts, global symmetry (`sym`), exact
  A3M files (including any alignments produced by local search), and the checkpoint
  SHA-256 digest.
- **Sampling settings:** Request `seed`, zero-based `sample_index`, the original
  `spread` argument (note that `summary()` logs only the resolved integer code for that
  sample, such as `41` at index `1` of `"idp"`), and the effective
  `prediction.sampling_options`. This frozen `InferenceOptions` object includes
  defaults and can be passed directly as `options` when replaying a sample.
  Use `dataclasses.asdict(prediction.sampling_options)` for JSON storage.
- **Execution environment:** OC2 source revision or wheel digest, PyTorch and
  NumPy versions, hardware model, `compile` flag and `sp_size`. Two builds with
  the same package version can differ in CPU noise streams and bond diagnostics.
  Keep the original build to reproduce earlier runs.

## Prediction outputs and mmCIF

### Coordinates and mmCIF export

```python
print(prediction.atoms[0], prediction.coordinates[0])
path = prediction.save_mmcif("prediction.cif")
```

`prediction.coordinates` exposes the unrounded atomic positions in Å as a read-only
`float32` array of shape `[n_atoms, 3]`, where row `i` corresponds to
`prediction.atoms[i]` and the matching `_atom_site` record.

Use `prediction.mmcif` to obtain the formatted mmCIF string in memory, or
`prediction.save_mmcif(path)` to stream it to disk (the parent directory must already
exist). `save_mmcif` returns the written `Path` and raises `FileExistsError` if the
file exists unless `overwrite=True` is specified. By contrast, the CLI writes
`<out_dir>/<prefix>_0000.cif`, `<prefix>_0001.cif`, and so on (defaulting to
`outputs/sample_0000.cif`), overwrites existing files, and requires `--prefix` to be a
plain filename stem without path separators.

Exported mmCIF files follow these conventions:

- **Coordinates and B-factors:** Atomic coordinates are rounded to three decimal
  places. `_atom_site.B_iso_or_equiv` is set uniformly to `1.00` and carries no
  confidence information.
- **Chains and entities:** Residue numbering restarts at `1` within each chain. Every
  chain receives a distinct `_struct_asym.id` (`A`–`Z`, then `AA`, `AB`, …), while
  identical molecular copies share an `_entity.id`. Variable-width atom and residue
  identifiers remove fixed PDB column limits.
- **Modified and cyclic polymers:** Modified amino acids preserve their polymer
  sequence positions even on `HETATM` rows. Head-to-tail cyclic proteins record the
  terminal peptide bond (first residue `N` to last residue `C`) in `_struct_conn`.
- **Small-molecule ligands:** Ligands use component ID `UNL` without polymer sequence
  positions and omit an internal bond graph; retain the input SMILES for chemical
  connectivity and stereochemistry. Additional metadata is required for archival PDB
  deposition.

For a `Protein`, `RNA` or `DNA` chain, `chain.residue_names` gives the residue
names of one copy in sequence order. Each atom in that chain has
`atom.res_name == chain.residue_names[atom.res_id - 1]`. For example,
`oc2.Protein("G[MSE]A").residue_names` gives `("GLY", "MSE", "ALA")`.
This property works before sampling and preserves modified residue names.

Within each ligand chain, `prediction.atoms` and `prediction.coordinates` follow the
heavy atoms of the original SMILES in RDKit input order. This includes every
fragment in input order and skips hydrogen atoms, including explicit isotopes.
Each copy has the same order. Check the names against `ligand.heavy_atom_names`
before attaching coordinates to an input graph. For example,
`oc2.Ligand(smiles="NCC#N").heavy_atom_names` gives `("N", "C", "C1", "N1")`.
Canonicalizing a SMILES can change the order. Keep the original string for this
correspondence.

### Reconstruction diagnostics

Diagnostics are available as attributes on `prediction.metrics` and included in the
JSON-serializable dictionary returned by `prediction.summary()` alongside
`request_seed`, `sample_index`, `sp_size`, `spread`, and `n_tokens`.

| Diagnostic | Description |
| --- | --- |
| `solve_loss` | Reconstruction objective value for the selected solver initialization. |
| `valid_bonds_ratio` | Fraction of unique covalent bonds with lengths in `[1.0, 2.0]` Å after copy assignment (`0.0` if no bonds apply). |
| `symmetry` | Point-group family selected during coordinate reconstruction. |
| `ca_rg` | Cα radius of gyration (Å) for single-chain targets with Cα atoms at `sym=1`; `None` otherwise. |

For symmetric assemblies the solver reconciles atom assignments across connected
bonds, including ring closures. It scores assignments by the sum of squared bond
lengths. When copies overlap, this can favour an unrealistically short bond.
At complex junctions where a joint cost table
would exceed 2 MiB, it defers the choice to traceback. This can be approximate.
The bond diagnostic always uses the final unrounded coordinates, counting each
bond once per copy, including bonds across token boundaries. Non-finite geometry
in occupied slots raises an error. The solver ignores padding and retries failed
numerical initializations.

If an exception aborts a `model.sample` loop, previously yielded `Prediction` objects
remain valid. Once the underlying issue is resolved, you can request the failed
`sample_index` directly with `model.predict` using the original settings.

## Targets and complexes

Pass either a single chain object or an ordered `oc2.Complex`. To predict multiple
unrelated targets, iterate over them in an outer loop. Raw sequence strings are not
accepted directly because sequences such as `"ACGT"` are ambiguous across chain types.

| Python API | CLI flag | Description |
| --- | --- | --- |
| `Protein("ACD", a3m="a.a3m")` | `--protein ACD:a.a3m` | Linear protein with optional unpaired A3M |
| `Protein("AGC", cyclic=True)` | `--cyclic-protein AGC` | Head-to-tail cyclic protein (minimum 3 residues) |
| `RNA("ACGU", a3m="r.a3m")` | `--rna ACGU:r.a3m` | RNA with optional unpaired A3M |
| `DNA("ACGT")` | `--dna ACGT` | DNA |
| `Ligand(smiles="CCO")` | `--smiles CCO` | Small-molecule ligand from SMILES (requires RDKit) |

Protein sequences accept the 20 standard one-letter amino acid codes plus 12 bracketed
CCD codes for modified residues (for example, `A[MSE]G` encodes a three-residue chain;
remember to quote bracketed sequences and SMILES in shell commands):

| Canonical A3M letter | Supported modified residue codes |
| --- | --- |
| `K` | `[ALY]`, `[MLZ]`, `[MLY]`, `[M3L]` |
| `L`, `M`, `C`, `P`, `Q` | `[NLE]` → `L`, `[MSE]` → `M`, `[CSO]` → `C`, `[HYP]` → `P`, `[PCA]` → `Q` |
| `S`, `T`, `Y` | `[SEP]` → `S`, `[TPO]` → `T`, `[PTR]` → `Y` |

Supply a single ASCII SMILES without an appended name or internal whitespace.
OC2 ignores atom map numbers when assigning stereochemistry and building
model features. The original SMILES and heavy-atom order are preserved.
Specify stereochemistry when known. The sampler encodes explicit tetrahedral
configurations and assigns E/Z by CIP priority in both RDKit stereo perception
modes. Check the resulting coordinates for agreement with the input.
Unspecified tetrahedral centres are sampled with
the request's random stream. Unspecified double bonds remain unlabelled.

### Complexes and JSON input

Multi-chain complexes preserve chain order in Python and JSON:

```python
import opencomplex2 as oc2

target = oc2.Complex([oc2.Protein("ACD", copies=2), oc2.RNA("GU")])
target_from_file = oc2.Complex.from_json("examples/complex.json")
```

```sh
oc2 --ckpt oc2_params.pt --input-json examples/complex.json --out-dir outputs/complex
```

For [examples/complex.json](../examples/complex.json), `outputs/complex/sample_0000.cif`
contains protein chains `A` and `B` followed by RNA chain `C` using query-only
alignments. To attach a cross-chain alignment, pass `paired_a3m="paired.a3m"` to
`Complex` / `Complex.from_json` or `--paired-a3m paired.a3m` on the CLI (at default
`sym=1`, the paired query row for this complex is `ACDGU`).

A JSON input file contains an array of chain objects, each specifying `type`
(`"protein"`, `"cyclic_protein"`, `"rna"`, `"dna"`, or `"smiles"`) and `seq` (polymer
sequence or SMILES), plus optional `copies` (default `1`), `cyclic` (default `false`,
proteins only), and `a3m` (proteins and RNA, resolved relative to the current working
directory).

When `--input-json` is combined with repeatable CLI flags, JSON entries come first,
followed by CLI chains grouped in the table order above (`--protein`,
`--cyclic-protein`, `--rna`, `--dna`, `--smiles`) while preserving order within each
flag. Per-chain `copies` expand in place before global symmetry `sym` (`--sym`, default
`1`, range `1–60`) replicates the full assembly.

## Multiple sequence alignments

Alignments are optional: any chain or complex without an A3M file defaults to a
single-row query alignment unless you opt in to [local MSA search](#local-msa-search).

Supplied A3M files must begin with a query sequence matching the target:

- Use uppercase ASCII letters for the query. Lowercase insertions in a query
  are rejected for both paired and unpaired alignments. In hit rows, use
  uppercase letters for aligned residues, `-` for gaps and lowercase letters
  for insertions. Dots mark insertion padding. All rows must have the same
  aligned width after removing lowercase letters and dots.
- UTF-8 headers, wrapped rows, `#` comments and NUL separators are supported.
  Internal whitespace and other unexpected sequence characters raise an error.
- Each modified protein residue occupies one column using its canonical one-letter code
  from the table in [Targets and complexes](#targets-and-complexes).

OC2 distinguishes two alignment tracks:

- **Unpaired A3M (per protein or RNA chain):** At `sym=1`, identical chains of the same
  polymer type and cyclization share an entity and must not specify conflicting A3M
  files.
- **Paired A3M (on `Complex`):** Concatenates the protein and RNA entity queries in
  order, omitting DNA and ligands. When `sym > 1`, each chain after `copies` expansion
  contributes a separate block prior to global `sym` replication (for instance, the
  JSON complex above expects `ACDACDGU` at `sym=2`).

Alignment paths are captured when `predict` or `sample` is invoked and read on the
first iteration; each sample then subsamples up to 512 rows per track (always retaining
the query).

## Performance and memory

Pass an `oc2.InferenceOptions(...)` instance via `options=` in Python, or use the
matching hyphenated flags on the CLI (for example, `--chunk-size 256 --online-qkv`):

| Option | Default | Effect |
| --- | --- | --- |
| `step_stride` | `500` | Step stride across the 10,000-step diffusion schedule (positive integer). |
| `self_cond_iters` | `5` | Number of self-conditioning passes at each noise level (positive integer). |
| `compress_target` | `None` | Target token budget; compresses contiguous standard protein segments (up to two residues per token) toward this budget when attainable. |
| `chunk_size` | `None` | Pivotal-attention tile width in tokens. When `None`, uses dense attention up to 512 tokens and 256-token tiles above 512. |
| `online_qkv` | `False` | Recompute QKV projections per tile to reduce peak memory (requires an explicit positive `chunk_size`). |

Changing `step_stride`, `self_cond_iters`, or `compress_target` alters the denoising
trajectory and resulting structures.

`oc2.load_model(ckpt, device="cuda", compile=True, sp_size=1)` loads weights once into
memory. When `ckpt` or the CLI's `--ckpt` is omitted, OC2 checks `OC2_CHECKPOINT`
and then looks for `oc2_params.pt` inside the installed package if the variable
is unset or empty. With `compile=True`, PyTorch compiles pivotal attention on first
use, which requires a local C++ compiler and OpenMP toolchain; if unavailable, pass
`compile=False` (or `--no-compile`) to run eagerly.

### Sequence parallelism

A sequence-parallel grid of width `S` distributes a single prediction across `S²`
processes. With four visible GPUs, run:

```sh
torchrun --nproc-per-node=4 -m opencomplex2 --sp-size 2 \
    --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --out-dir outputs/parallel
```

All four ranks collaborate on each structure, so adding `--num-samples 3` writes three
mmCIF files in total. Under multi-process CUDA execution, `LOCAL_RANK` selects each
process's active GPU and overrides any device index in `--device`. Because grid width
changes how noise tensors are partitioned across ranks, keep `sp_size` fixed when
reproducing an ensemble.

To use sequence parallelism from Python, save the script below as `parallel_predict.py`
and launch it from the repository root with
`torchrun --nproc-per-node=4 parallel_predict.py`:

```python
import opencomplex2 as oc2
import torch.distributed as dist

protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
try:
    model = oc2.load_model("oc2_params.pt", sp_size=2)
    for frame in model.sample(protein, num_samples=3, seed=7):
        if frame is not None:
            frame.save_mmcif(f"parallel_{frame.sample_index:04d}.cif")
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
```

`model.sp_size` gives the width of the process grid. It is 1 for single-process
inference. `model.is_master` identifies the process that receives predictions.
Every rank must pass identical inputs, seeds, and options, step through the iterator in
lockstep, and terminate together. Only rank `0` receives `Prediction` objects
(`parallel_0000.cif` through `parallel_0002.cif`); all other ranks receive `None`. If
your application initializes `torch.distributed` externally, let the caller manage the
process group's lifecycle (the `oc2` CLI handles teardown automatically).

## Local MSA search

`predict` and `sample` never launch database searches implicitly. To populate missing
protein and RNA alignments from local caches or sequence databases before inference,
call `oc2.MSASearch(...).complete(target)`, which returns a new target with resolved
A3M paths:

| Mode | `MSASearch(...)` arguments | CLI flags |
| --- | --- | --- |
| Offline cache lookup only | `cache_dir="msa_cache"` | `--msa-cache-dir msa_cache` |
| Search on cache miss | `msa_path="msa_db"` | `--msa-enabled --msa-path msa_db` |
| Search with separate cache | `msa_path="msa_db", cache_dir="msa_cache"` | `--msa-enabled --msa-path msa_db --msa-cache-dir msa_cache` |

Install the optional search dependencies via `python -m pip install '.[msa]'` (or place
HMMER binaries on `PATH`) and prepare a database directory such as
`msa_db/uniref90_hits.fasta`. In the CLI example below, the first command runs HMMER on
a cache miss, and the second replays the cached alignment offline without HMMER or the
FASTA database:

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK --msa-enabled --msa-path msa_db \
    --msa-cache-dir msa_cache --out-dir outputs/searched
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK \
    --msa-cache-dir msa_cache --out-dir outputs/offline
```

In Python, resolve the target once and pass the completed object to `model.predict` or
`model.sample`:

```python
search = oc2.MSASearch(msa_path="msa_db", cache_dir="msa_cache")
completed = search.complete(oc2.Protein("ACDEFGHIK"))
print(completed.a3m)
prediction = model.predict(completed)
```

Explicit `a3m` paths supplied on a chain or complex always take precedence over search.
Missing or malformed explicit A3Ms, as well as corrupted cache files, raise errors
before any search is launched.

### Cache and database layout

By default, alignments are cached under `<msa_path>/a3m` inside `protein/<digest>.a3m`
or `rna/<digest>.a3m`, where `<digest>` is the SHA-256 hex digest of the canonical
uppercase ASCII query (after mapping modified residues to their parent letters).
Cache-only misses raise `FileNotFoundError`, and passing `--msa-path` without
`--msa-enabled` leaves search disabled.

OC2 resolves search executables from `PATH` first (allowing wrapper scripts) before
falling back to the active Python environment. Provide at least one expected FASTA file
in `msa_path` (or symlink existing databases to these names) for each polymer type
being searched; hits are merged in the listed order and capped at 9,999 sequences per
database:

| Chain type | HMMER tool | Expected FASTA filenames in `msa_path` |
| --- | --- | --- |
| Protein | `jackhmmer` | `sbfd_hits.fasta`, `uniref90_hits.fasta`, `mgnify_hits.fasta` |
| RNA | `nhmmer` | `rf95.fasta`, `rc95.fasta` |

For local `nhmmer` hits covering only a subsegment of an RNA query, OC2 places the hit
at the offset that maximizes sequence matches across aligned rows (breaking ties toward
the earliest, 5' offset); supply an explicit A3M if you need exact placement within
repetitive regions.

A clean search that finds zero hits emits a warning and caches the single query row,
whereas tool failures or malformed alignments raise errors. Start with a fresh cache
directory whenever you update sequence databases, taxonomy tables, or HMMER versions.
For multi-rank jobs, point all ranks at a shared filesystem that supports file locking
(the CLI completes all MSA searches before initializing `torch.distributed`).

### Optional species pairing

Automatic cross-chain pairing is disabled by default; both query-only paired tracks and
user-supplied `paired_a3m` files work without taxonomy tables.

Pass `pair=True` to `MSASearch` (or `--msa-pair` on the CLI) to pair homologs from
matching species across two or more distinct protein or RNA entities. When no explicit
`paired_a3m` is provided, OC2 checks `<cache_dir>/paired/<digest>.a3m` first (keyed by
the ordered entity types, queries, and unpaired A3M contents). In cache-only mode, pass
the same pairing flag to reuse cached paired A3Ms offline without taxonomy tables.

While [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/datasets/taxonomy/) defines public
taxon IDs and lineage hierarchies, constructing a *new* paired A3M locally also
requires mapping sequence headers in your FASTA databases to taxon IDs. Place both
lookup files below inside `msa_path` and ensure `lmdb` is installed
(`python -m pip install '.[msa]'`); OC2 neither downloads taxonomy data nor converts
[NCBI data packages](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-packages/taxonomy/)
into these formats automatically:

- **`taxonomy.mdb`:** Single-file LMDB mapping sequence hit identifiers (stripping
  trailing `/start-end` alignment ranges and normalizing `UniRef90_` prefixes to
  `UniRef100_`) to comma-separated ASCII taxon IDs.
- **`taxonomy_all.npz`:** NumPy archive containing an integer array `results` indexed
  by taxon ID, where zero-based column `7` stores the species-level taxon ID (`0`
  denotes unknown species).

Keep both files synchronized from the same taxonomy snapshot. Hits absent from the
mapping or resolved to species `0` are skipped, whereas malformed IDs or out-of-range
indices abort pairing before any cache entry is written. For each species, OC2 retains
the top hit per entity, keeps rows spanning at least two entities, and pads missing
partners with gaps.
