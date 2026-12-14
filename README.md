![header](img/logo.png)
# OpenComplex2
OpenComplex2 ([OC2](https://www.biorxiv.org/content/10.1101/2025.05.01.651643v2)) is a generative foundation model that bridges static structure prediction and dynamic ensemble modeling of biomolecular systems. Unlike traditional structure prediction methods that focus solely on a single conformation, OC2 can efficiently sample thermodynamically relevant conformational ensembles, providing insights into molecular function that static structures alone cannot capture.

![overview](img/oc2_overview.png)

## Key Features
📊 Equilibrium Ensemble Sampling
* NMR-Validated Distributions: Accurately reproduces experimentally determined conformational ensembles
* MD-Comparable Sampling: Achieves sampling quality comparable to millisecond-scale molecular dynamics simulations at a fraction of the computational cost

🧬 High-Accuracy Structure Prediction
* State-of-the-Art Accuracy: Competitive with specialized structure prediction tools on standard benchmarks
* Ultra-Large Assemblies: Efficiently models assemblies exceeding 15,000 residues through symmetry-aware optimizations
* Precise Small Molecule Modeling: Accurate stereochemical modeling of ligands and identification of multiple binding modes

## Run a prediction

You need a local copy of `oc2_params.pt`. The checkpoint is distributed separately.
This development version has no public download link yet. The package never downloads
weights or submits sequences to a service. You can opt in to local MSA search.

### Install

Create a virtual environment with Python 3.10 or newer from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch 2.10 or newer for your device in this environment. Use a CUDA
build for GPU inference. CPU inference works for small examples and can be slow.
Then install OC2 and check the command-line entry point.

```sh
python -m pip install .
oc2 --help
```

For ligands, install with `python -m pip install '.[ligands]'` to include RDKit.
Place the checkpoint in the working directory for the examples below. To verify your
copy, run `shasum -a 256 oc2_params.pt` or `sha256sum oc2_params.pt`. The expected
SHA-256 is `6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3`.
Verification is manual. Loading checks all model keys and shapes.

### Python

Run [examples/predict.py](examples/predict.py) from the repository root, or paste
the following into Python. The [small synthetic alignment](examples/protein.a3m)
exercises A3M parsing. Its rows are illustrative.

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
result.save_mmcif("prediction.cif")
print(result.summary())
```

The default device is CUDA. The first call may take longer while PyTorch compiles
attention. On CPU, use `oc2.load_model("oc2_params.pt", device="cpu", compile=False)`.

The example prints a summary and writes 70 atoms to `prediction.cif` in mmCIF
format. To replace an existing file, pass `overwrite=True` to `save_mmcif`.
For the same text in memory, read `result.mmcif`.

### Command line

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m
```

On CPU append `--device cpu --no-compile`. The CLI prints a summary and writes
one mmCIF file per sample, starting with `outputs/sample_0000.cif`. Repeating
the command replaces the same file. Use `--out-dir` and `--prefix` to separate runs.

### Search for missing alignments

Install the optional tools with `python -m pip install '.[msa]'`. Supply a local
FASTA database and a writable cache directory. For this small example, use
`msa_db/uniref90_hits.fasta` as the database. A short query may yield no hits.

```python
import opencomplex2 as oc2

target = oc2.Protein("ACDEFGHIK")
search = oc2.MSASearch(msa_path="msa_db", cache_dir="msa_cache")
completed = search.complete(target)
print(completed.a3m)
model = oc2.load_model("oc2_params.pt")
result = model.predict(completed)
```

These commands run the same request with local search enabled and then with
only the cached A3M. The second command needs no search tools or database.

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK --msa-enabled --msa-path msa_db \
    --msa-cache-dir msa_cache --out-dir searched
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK --msa-cache-dir msa_cache --out-dir offline
```

Supplied alignments take priority. Missing per-chain alignments use the cache
before running HMMER. See [local search](docs/inference.md#local-msa-search)
for database names, cache reuse, RNA and optional species pairing.

### Sample an ensemble and recompute one structure

Reuse the loaded model. The iterator computes one structure each time it advances.

```python
for frame in model.sample(protein, num_samples=4, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

third = model.predict(protein, seed=7, sample_index=2, spread="idp")
```

Keep the original seed and zero-based index to recompute a sample directly.
No earlier samples or log files are required. Keep the inputs, alignment rows,
weights, settings and execution environment fixed, including the parallel grid.
Bitwise equality is not guaranteed.

`result.coordinates` contains unrounded coordinates in Å, in the same order as
`result.atoms` and the mmCIF `_atom_site` rows. The file rounds coordinates to
three decimal places. The metrics describe reconstruction. The B-factor field
`_atom_site.B_iso_or_equiv` is fixed at 1.00 and carries no confidence estimate.

See the [inference guide](docs/inference.md) for complexes, A3Ms, sampling controls,
diagnostics and parallel runs. [Contributor checks](CONTRIBUTING.md) run offline
without the checkpoint.

## Citation
If you find our open-sourced code & models helpful to your research, please also consider star🌟 and cite📑 this repo. Thank you for your support!

```
@article{opencomplex2025towards,
  title={Towards Unraveling Biomolecular Conformational Landscapes with a Generative Foundation Model},
  author={OpenComplex Team},
  journal={bioRxiv},
  pages={2025--05},
  year={2025},
  publisher={Cold Spring Harbor Laboratory}
}
```

## Contact Information
For help or issues using the repos, please submit a GitHub issue.

For other communications, please contact Qiwei Ye (qwye@baai.ac.cn).
