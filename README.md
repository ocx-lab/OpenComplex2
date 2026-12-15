<p align="center">
  <img src="img/logo.png" width="420" alt="OpenComplex">
</p>

<h1 align="center">OpenComplex2</h1>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.1101/2025.05.01.651643v2">OC2 Paper (bioRxiv)</a> ·
  OC2.5 Paper (coming soon) ·
  <a href="https://huggingface.co/ocxlabs/OpenComplex2">Model weights (v2.5)</a>
  <br>
  <a href="#quick-start">Quick start</a> ·
  <a href="#ensembles-and-reproducibility">Ensembles</a> ·
  <a href="#complexes-and-alignments">Complexes</a> ·
  <a href="#sequence-parallelism">Sequence parallelism</a> ·
  <a href="docs/inference.md">Inference guide</a>
</p>

**OpenComplex2 (OC2)** is a generative foundation model for biomolecular structure
prediction and conformational ensemble sampling. This repository provides the
**OpenComplex2 v2.5** Python API and command-line interface (`oc2`) for generating
all-atom 3D structures and ensembles in mmCIF format from polymer sequences and ligand
SMILES.

For NPU inference with FlagOS, use
[OpenComplex2-FlagOS](https://github.com/ocx-lab/OpenComplex2-FlagOS).

## Overview

![OpenComplex2 overview showing perturbation responses, multimodal sampling, paired-ensemble analysis and the diffusion architecture](img/oc2_overview.png)

- **(a) Perturbation responses.** Comparing conformational ensembles across conditions
  captures how sequence variations or ligand binding shift state populations beyond
  what a single static structure can show.
- **(b) Multimodal ensemble generation.** OC2 draws independent all-atom samples across
  proteins, RNA, DNA, small-molecule ligands, and their complexes.
- **(c) Paired-ensemble analysis.** Direct structural readouts track changes in domain
  orientation, chain dimensions, and pocket localization, while endpoint-based
  generative free-energy perturbation (gFEP) ranks sequence variants, ligands, and
  targets from state-occupancy shifts.
- **(d) Trunk-free diffusion.** All 32 network blocks run at every denoising step to
  refine SE(3)-invariant pairwise relative geometry, followed by a parameter-free
  solver that reconstructs 3D atomic coordinates.

The foundation model provides structure and ensemble generation (panels b and d).
Downstream task harnesses can consume the model's in-memory predictions and
reconstruction diagnostics to compare ensembles and compute gFEP scores
(panels a and c). See the [prediction interface](docs/inference.md#prediction-outputs-and-mmcif).

## Quick start

> **Model weights:** Inference requires the OpenComplex2 v2.5 checkpoint
> (`oc2_params.pt`) hosted on Hugging Face at
> [`ocxlabs/OpenComplex2`](https://huggingface.co/ocxlabs/OpenComplex2).
> You can install the package and inspect `oc2 --help` without the checkpoint.

### Install

OC2 requires **Python 3.10+** and **PyTorch 2.6+** (2.10 recommended).
To run the examples with [OpenComplex2 v2.5.0](https://github.com/ocx-lab/OpenComplex2/releases/tag/v2.5.0),
clone the release and create a virtual environment. If you already have the
release source, start at the `python -m venv` step in the repository root.

```sh
git clone --branch v2.5.0 --depth 1 https://github.com/ocx-lab/OpenComplex2.git
cd OpenComplex2
python -m venv .venv
source .venv/bin/activate
```

Install [PyTorch for your platform](https://pytorch.org/get-started/locally/) (select a
CUDA build for GPU inference), then install OC2:

```sh
python -m pip install .
oc2 --version
oc2 --help
```

### Download the weights

Sign in to [`ocxlabs/OpenComplex2`](https://huggingface.co/ocxlabs/OpenComplex2)
in a browser and accept the access conditions. Approval is automatic. Download
`oc2_params.pt` from **Files and versions** into the repository root, or run
the following commands there with a read token from the same account.

```sh
python -m pip install -U huggingface_hub
hf auth login
hf download ocxlabs/OpenComplex2 oc2_params.pt --revision f2da44a0d68508f808a2ff93343a5b39c95e4597 --local-dir .
```

If you get HTTP 401, check that `hf auth whoami` shows the account that accepted
the conditions and that its token can read this gated model. Inference runs
offline. OC2 never downloads weights automatically or transmits sequences to
external services.

For either download method, set the path once per shell session. Both
`oc2.load_model()` and the CLI use it unless you supply an explicit path.

```sh
export OC2_CHECKPOINT="$PWD/oc2_params.pt"
```

<details>
<summary>Verify checkpoint SHA-256</summary>

Run `sha256sum oc2_params.pt` (Linux) or `shasum -a 256 oc2_params.pt` (macOS) and
compare against the expected digest:

```text
6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3
```

</details>

### Run a prediction

The examples below run from the repository root on a nine-residue peptide using a
bundled [synthetic alignment](examples/protein.a3m), so no sequence database is
needed. OC2 defaults to CUDA and compiles attention on the first call. For
single-process CPU execution, pass `--device cpu --no-compile` on the CLI or
`device="cpu", compile=False` in Python (note that CPU inference is noticeably slower,
even on small inputs).

#### Command line

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m
```

This writes a 70-atom structure to **`outputs/sample_0000.cif`** (overwriting any
existing file on rerun) and prints a reconstruction summary. Customize the output
location with `--out-dir` and the filename stem with `--prefix`.

#### Python API

Load the model once and reuse it across sequential predictions:

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
result.save_mmcif("prediction.cif")
print(result.summary())
```

Both this snippet and [examples/predict.py](examples/predict.py) write
`prediction.cif`; `save_mmcif` raises `FileExistsError` if the target path already
exists unless `overwrite=True` is passed.

Access unrounded atomic coordinates (in Å, ordered to match `result.atoms`) via
`result.coordinates`, or retrieve the formatted mmCIF text in memory via
`result.mmcif`. See the inference guide for [reconstruction diagnostics](docs/inference.md#reconstruction-diagnostics).
Note that the mmCIF B-factor column is fixed at `1.00` and does not encode a confidence
score.

## Ensembles and reproducibility

On the command line, `--num-samples` writes one mmCIF file per sample while cycling
through the selected [spread schedule](docs/inference.md#spread-presets-and-seeds):

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --num-samples 3 --seed 7 --spread idp --out-dir outputs/ensemble
```

In Python, `model.sample` yields one `Prediction` at a time starting from index `0`,
while `model.predict` computes a single index directly (`sample_index=0` by default).
Reusing `model` and `protein` from the [Python example](#python-api):

```python
for frame in model.sample(protein, num_samples=3, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

second = model.predict(protein, seed=7, sample_index=1, spread="idp")
```

Because each sample is keyed independently by **`(seed, sample_index)`**, the last call
recomputes `outputs/ensemble/sample_0001.cif` directly without generating index `0`.

To reproduce a sample across runs, keep the inputs, alignments, checkpoint, original
`spread` argument, source revision and software/hardware environment fixed (bitwise identity across
environments or PyTorch versions is not guaranteed). See
[examples/sample_ensemble.py](examples/sample_ensemble.py) and the
[reproducibility guide](docs/inference.md#reproducibility) for details.

## Complexes and alignments

Reuse the [loaded model](#python-api) to fold a multi-chain complex, such as a
homodimer (chains A and B) bound to an RNA strand (chain C):

```python
target = oc2.Complex([oc2.Protein("ACD", copies=2), oc2.RNA("GU")])
complex_result = model.predict(target)
```

The same assembly can be loaded from [examples/complex.json](examples/complex.json) via
`oc2.Complex.from_json(path)` or passed directly to the CLI:

```sh
oc2 --ckpt oc2_params.pt --input-json examples/complex.json --out-dir outputs/complex
```

- **Small-molecule ligands** are specified as SMILES and require RDKit
  (`python -m pip install '.[ligands]'`). See [targets and complexes](docs/inference.md#targets-and-complexes)
  for all supported polymer types and modified residues.
- **Multiple sequence alignments (MSAs)** are optional: omit `a3m` (`--protein ACDEFGHIK`
  or `oc2.Protein("ACDEFGHIK")`) for query-only inference, supply
  [unpaired or paired A3M files](docs/inference.md#multiple-sequence-alignments), or
  opt in to [local MSA search](docs/inference.md#local-msa-search).
- **[Species pairing](docs/inference.md#optional-species-pairing)** builds on public
  lineage concepts from [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/datasets/taxonomy/);
  local taxonomy lookup tables are required only when constructing new paired A3Ms from
  search hits.

## Sequence parallelism

To shard **a single prediction** across four GPUs, launch four processes on a 2 × 2
grid (`--sp-size` sets the grid width):

```sh
torchrun --nproc-per-node=4 -m opencomplex2 --sp-size 2 \
    --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --out-dir outputs/parallel
```

When launching a [Python script under `torchrun`](docs/inference.md#sequence-parallelism),
pass `sp_size=2` to `oc2.load_model` and issue identical requests in the same order on
every rank. Only rank `0` receives a `Prediction` (other ranks receive `None`, so guard
output writes with `if result is not None:`). Because grid width affects noise
partitioning, keep `sp_size` fixed when reproducing a sample. See
[performance and memory](docs/inference.md#performance-and-memory) for attention tiling
and token compression options.

## Citation

If you use OpenComplex2 (including the v2.5 model and software) in your research,
please cite the OpenComplex2 preprint below. The companion paper for OpenComplex2 v2.5
will be added upon release.

```bibtex
@article{opencomplex2025towards,
  title={Towards Unraveling Biomolecular Conformational Landscapes with a Generative Foundation Model},
  author={OpenComplex Team},
  journal={bioRxiv},
  pages={2025--05},
  year={2025},
  publisher={Cold Spring Harbor Laboratory},
  doi={10.1101/2025.05.01.651643},
  url={https://www.biorxiv.org/content/10.1101/2025.05.01.651643v2}
}
```

## Contact

For bug reports and usage questions, please open a
[GitHub issue](https://github.com/ocx-lab/OpenComplex2/issues). For other inquiries,
contact Qiwei Ye ([qwye@baai.ac.cn](mailto:qwye@baai.ac.cn)).

[Contributing](CONTRIBUTING.md) · [Code license (Apache 2.0)](LICENSE)
