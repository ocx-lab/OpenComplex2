# Inference with OpenComplex2

Follow the [installation instructions](../README.md#install) and place the local
checkpoint `oc2_params.pt` in the repository root. We recommend PyTorch 2.10.
If your environment already provides PyTorch 2.6 or newer for your device,
you can keep that installation.

Run the examples from the repository root. Use `oc2 --help` for CLI options
and `oc2 --version` for the package version. To include both ligand support and local MSA search, install with
`python -m pip install '.[all]'`.

## Sampling and reproducibility

### Predict one structure

Load the model once and reuse it for sequential requests. This example reads
the [synthetic alignment](../examples/protein.a3m) included in the repository.

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
prediction = model.predict(protein)
print(prediction.summary())
```

The default device is CUDA. For CPU inference, use
`oc2.load_model("oc2_params.pt", device="cpu", compile=False)`.
In a single process, `predict` returns a `Prediction`. For distributed runs,
see [sequence parallelism](#sequence-parallelism).

### Sample an ensemble and recompute one member

Each advance of the iterator computes one structure. Using the same model and
protein, print the sample index, spread code and Cα radius of gyration in Å.

```python
for frame in model.sample(protein, num_samples=3, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

second = model.predict(protein, seed=7, sample_index=1, spread="idp")
print(second.summary())
```

Index 1 selects the second structure directly. You can run this example with
[`python examples/sample_ensemble.py`](../examples/sample_ensemble.py).
Append `--device cpu` to run the script on a CPU. To write all three structures
from the CLI, run

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --num-samples 3 --seed 7 --spread idp
```

For single-process CPU runs, append `--device cpu --no-compile` to the `oc2`
commands. You can also use `python -m opencomplex2` in place of `oc2`.

### Choose a spread and seed

Both methods default to `seed=42`, `spread="low"` and `options=None`.
`predict` defaults to `sample_index=0`. `sample` defaults to `num_samples=1` and
always starts at index zero. Seeds range from 0 to 4,294,967,295 inclusive.
Indices are nonnegative integers. The CLI uses the same indexing.

| Preset | Spread codes |
| --- | --- |
| `static` | 0 |
| `low`, `low_medium`, `medium` | 30, 32, 34 respectively |
| `medium_high`, `high`, `very_high` | 37, 41, 45 respectively |
| `idp` | 37, 41, 45 in a cycle |

Mix presets or codes with commas. Python also accepts integers and ordered sequences.
With `spread="idp"`, indices 0, 1, 2 and 3 use 37, 41, 45 and 37. Pass the original
spread and options when recomputing, even if only one structure is needed.

Index zero uses the request seed and accounts for CPU parameter initialization.
For each later index, OC2 derives an independent stream from NumPy's
`SeedSequence([seed, sample_index])`. Changing the sample count, stopping early
or consuming random numbers between calls does not shift the remaining samples.
For reproducible comparisons, record the OC2 and PyTorch versions alongside
the inputs, A3M rows, weights, settings, hardware and parallel grid. Keep all
of them fixed when recomputing a sample. Changing PyTorch versions can change
coordinates and diagnostics even on the same CPU. Bitwise equality is not
guaranteed. Overlapping calls from different threads are unsupported.

## Read a prediction

### Coordinates and mmCIF

```python
print(prediction.atoms[0], prediction.coordinates[0])
path = prediction.save_mmcif("prediction.cif")
```

Use `prediction.coordinates` for the original, unrounded positions in Å. This
read-only float32 array has shape `[atom, xyz]`. Row `i` corresponds to
`prediction.atoms[i]` and the same row of the mmCIF `_atom_site` table. Residue
numbers start at one in each chain.

Read `prediction.mmcif` to render the text in memory. `save_mmcif` streams
the same rows to a file. The parent directory must exist. The method returns
the file path and raises `FileExistsError` if the file already exists, unless
you pass `overwrite=True`.

The CLI writes a separate mmCIF file for each sample and replaces files with
the same names. The first two default paths are `outputs/sample_0000.cif` and
`outputs/sample_0001.cif`. Use `--out-dir` for the directory and `--prefix`
for the filename prefix. The prefix cannot contain path separators.

Coordinates in the file have three decimal places. The value of
`_atom_site.B_iso_or_equiv` is always 1.00 and conveys no confidence score.
Each chain has its own `_struct_asym.id`. Copies of the same molecule share an
`_entity.id`. Modified amino acids retain their sequence positions, even in
`HETATM` rows. For each cyclic protein, `_struct_conn` records the bond between
the first residue's N and the last residue's C.

Ligands use the component name `UNL` with no polymer sequence position.
Keep the original SMILES for ligand chemistry. The file provides coordinates
and omits the internal ligand bond graph. Archival deposition requires
additional metadata.

### Reconstruction diagnostics

Read each diagnostic from `prediction.metrics`. The `prediction.summary()`
method returns a new JSON-compatible dictionary containing
`request_seed`, `sample_index`, `sp_size`, `spread`, `n_tokens` and four
diagnostics. Save the original input, A3Ms, weights and run settings separately.

| Diagnostic | Meaning |
| --- | --- |
| `solve_loss` | Reconstruction loss for the selected solver start. |
| `valid_bonds_ratio` | Fraction of counted bonds between 1 and 2 Å inclusive, or 0.0 if none were counted. |
| `symmetry` | Point group family selected by reconstruction. |
| `ca_rg` | Cα radius of gyration in Å for a single chain with applicable Cα atoms and `sym=1`. Otherwise `None`. |

An error stops the iterator. Results already returned remain usable. After
addressing the cause, request the failed index directly using its original settings.

## Specify one target

Pass one chain or an ordered `Complex`. To predict unrelated targets, loop over
them outside the model. A string like `"ACGT"` needs an explicit chain type.

| Python | CLI | Sequence or structure |
| --- | --- | --- |
| `Protein("ACD", a3m="a.a3m")` | `--protein ACD:a.a3m` | Protein with an optional unpaired alignment |
| `Protein("AGC", cyclic=True)` | `--cyclic-protein AGC` | Head-to-tail cyclic protein, at least three residues |
| `RNA("ACGU")` | `--rna ACGU` | RNA with an optional unpaired alignment |
| `DNA("ACGT")` | `--dna ACGT` | DNA |
| `Ligand(smiles="CCO")` | `--smiles CCO` | Ligand, requires RDKit |

Protein sequences accept the 20 standard letters and the bracketed codes
`[NLE]`, `[MSE]`, `[CSO]`, `[HYP]`, `[SEP]`, `[TPO]`, `[PTR]`, `[ALY]`, `[MLZ]`,
`[MLY]`, `[M3L]` and `[PCA]`. For example, `A[MSE]G` has three residues.
Quote bracketed sequences and SMILES in shell commands.

### Ordered complexes and JSON

```python
import opencomplex2 as oc2

target = oc2.Complex([oc2.Protein("ACD", copies=2), oc2.RNA("GU")])
```

The same assembly is available in [examples/complex.json](../examples/complex.json).
Load it with `oc2.Complex.from_json("examples/complex.json")` or run

```sh
oc2 --ckpt oc2_params.pt --input-json examples/complex.json --out-dir outputs/complex
```

The file `outputs/complex/sample_0000.cif` has protein chains A and B and RNA
chain C. This example uses only the query sequences. To include a paired alignment, pass
`paired_a3m="paired.a3m"` to `Complex` or `Complex.from_json`, or append
`--paired-a3m paired.a3m` to the command. With the default symmetry, the first
sequence in this file must be `ACDGU`.

Supply a JSON array of objects. Each object needs a `type` (`protein`,
`cyclic_protein`, `rna`, `dna` or `smiles`) and a `seq` (sequence or SMILES).
The optional fields are `copies` (default 1), `cyclic` (default false, protein
only) and `a3m` (protein and RNA). Relative A3M paths use the working directory.

The CLI keeps JSON order first. It then appends repeated flags in the order
shown in the table, preserving order within each type. Copies expand at the
original position. Global `sym` (CLI `--sym`, default 1, range 1–60) repeats
the expanded assembly. Chains receive identifiers in output order, starting
with A through Z, then AA, AB and so on. The mmCIF writer supports variable-width
residue and atom numbers. Available memory still limits the size of a prediction.

## Supply alignments

By default, each missing alignment contributes only its query row.
To fill in missing files, opt in to [local MSA search](#local-msa-search).
Each supplied file must be readable and contain a matching query.
Use uppercase query letters, uppercase aligned residues, dashes for gaps and
lowercase letters for insertions. Each row must have the same alignment width.
Each modified residue contributes one query letter. Use L for NLE, M for MSE,
C for CSO, P for HYP, S for SEP, T for TPO, Y for PTR, Q for PCA and K for
ALY, MLZ, MLY and M3L.

* **Unpaired A3M** goes on the protein or RNA chain. At `sym=1`, identical
  polymer chains with the same type and cyclization share an entity. Conflicting
  files for one entity are rejected.
* **Paired A3M** goes on the complex. Concatenate the protein and RNA entity
  queries in order, omitting DNA and ligands. With `sym>1`, each input chain
  after `copies` expansion contributes separately, before global repetition.
  The JSON example above would use `ACDACDGU` at `sym=2`.

The iterator fixes paths at the time of the call. Its first iteration reads the
alignments. Each sample rebuilds features and samples up to 512 rows per channel,
including the query. Start a new request to see changes to a file.

## Control computation and memory

Pass an `oc2.InferenceOptions(...)` instance as `options`. The CLI uses the
corresponding hyphenated names, for example `--chunk-size 256 --online-qkv`.

| Keyword | Default | Effect |
| --- | --- | --- |
| `step_stride` | 500 | Advance across the 10,000-step schedule with this stride. |
| `self_cond_iters` | 5 | Set the number of self-conditioning passes at each level. |
| `compress_target` | `None` | Request a token budget. Eligible protein runs can group up to two residues per motif. The budget may be unattainable. |
| `chunk_size` | `None` | Use dense attention through 512 tokens and tiles of 256 above that threshold. |
| `online_qkv` | `False` | Recompute projections by tile to reduce memory. Requires an explicit positive chunk size. |

All integer controls above must be positive when supplied. Changing stride,
self-conditioning or compression can change the prediction.

`oc2.load_model(ckpt, device="cuda", compile=True, sp_size=1)` reads the local
checkpoint once. An omitted checkpoint path selects `oc2_params.pt` beside the
installed Python entry module. Specify the path explicitly to use a file in the
working directory. PyTorch compilation may require a local C++ compiler and
OpenMP. If those tools are unavailable, pass `compile=False` or `--no-compile`
to run attention eagerly.

### Sequence parallelism

A grid of width S runs one prediction across S² processes. For example, from the
checkout with four CUDA devices allocated, run

```sh
torchrun --nproc-per-node=4 -m opencomplex2 --sp-size 2 --ckpt oc2_params.pt \
    --protein ACDEFGHIK:examples/protein.a3m
```

In a Python script launched by torchrun, pass `sp_size=2` to `load_model` for this
grid. In multi-process CUDA runs, `LOCAL_RANK` takes precedence over a device
index and sets the process's current CUDA device. Each rank supplies identical
inputs, seed and options, advances every step and stops together. Rank zero
receives a `Prediction`. On other ranks `predict` returns `None` and `sample`
yields `None` at each step. If your script starts a process group through OC2, call
`torch.distributed.destroy_process_group()` on every rank after the last request.
The CLI handles cleanup. Changing the grid changes how noise is generated and
can change the ensemble.

## Local MSA search

Use `completed = oc2.MSASearch(...).complete(target)` before prediction. This
returns a new target with resolved paths. Ordinary `predict` and `sample` calls
never launch a search. An explicit A3M path takes priority, even if it is
invalid. Missing or malformed supplied files and invalid cache entries raise
errors before any search. Only missing protein and RNA files are resolved.

| Mode | Python constructor arguments | CLI flags |
| --- | --- | --- |
| Read existing cache only | `cache_dir="msa_cache"` | `--msa-cache-dir msa_cache` |
| Search on cache miss | `msa_path="msa_db"` | `--msa-enabled --msa-path msa_db` |
| Search with a separate cache | `msa_path="msa_db", cache_dir="msa_cache"` | `--msa-enabled --msa-path msa_db --msa-cache-dir msa_cache` |

The default search cache is `<msa_path>/a3m`. Each chain uses
`<cache_dir>/<protein|rna>/<digest>.a3m`, where
`digest = hashlib.sha256(query.encode("ascii")).hexdigest()` for the uppercase
query after mapping modifications to letters. Cache-only misses raise
`FileNotFoundError`. Passing `--msa-path` alone leaves search disabled.

Install `python -m pip install '.[msa]'` or put HMMER executables on `PATH`.
OC2 uses the first matching executable on `PATH`, including custom scripts,
before checking the active Python installation. Supply at least one FASTA
file per missing chain type in `msa_path`. Use the filenames below or create
links with these names. OC2 combines results in the order listed.

| Type | Tool | FASTA filenames |
| --- | --- | --- |
| Protein | `jackhmmer` | `sbfd_hits.fasta`, `uniref90_hits.fasta`, `mgnify_hits.fasta` |
| RNA | `nhmmer` | `rf95.fasta`, `rc95.fasta` |

Up to 9,999 hits per database are retained in the cache. For local RNA hits
that cover only part of the query, OC2 estimates the offset by counting
matches across the aligned rows. Ties use the earliest offset. Supply an
explicit A3M when you need a specific placement in a repetitive region.

A successful search with no hits warns and caches the query alone. Tool failures
and malformed alignments raise errors. Use a fresh cache directory after changing
database contents, taxonomy or search software. For parallel jobs, share the
same paths and a filesystem supporting file locks across ranks. The CLI resolves
alignments before starting the process group.

### Optional species pairing

By default, supply `paired_a3m` yourself or leave the paired channel query-only.
Neither option needs taxonomy data. For automatic pairing, you must provide
your own compatible taxonomy files. OC2 does not distribute or download them.
The `msa` extra installs software only.

Set `pair=True` on `MSASearch` or add `--msa-pair` to resolve a missing paired file
for two or more protein or RNA entities. A supplied paired file always wins.
The paired cache key includes the ordered entity types, queries and unpaired
A3M contents. Reuse the same option in cache-only mode to read
`<cache_dir>/paired/<digest>.a3m`.

Building a paired file requires `lmdb` (included in the `msa` extra) and both
of these files in `msa_path`.

* `taxonomy.mdb` is a single-file LMDB mapping hit identifiers to comma-separated
  ASCII taxonomy IDs. The lookup ignores alignment coordinates after a slash and
  maps the UniRef90 prefix to UniRef100.
* `taxonomy_all.npz` contains the integer array `results` indexed by taxonomy ID,
  with species IDs in zero-based column 7. Zero denotes an unknown species.

Use matching versions of the two files. Missing keys and unknown species
are skipped. Malformed IDs or IDs outside the table stop pairing before a
paired cache file is written. The best matching hit per entity and species
is retained. A paired row needs hits from at least two entities. Gaps fill
missing partners.
