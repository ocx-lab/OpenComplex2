<p align="center">
  <img src="img/logo.png" width="420" alt="OpenComplex">
</p>

<h1 align="center">OpenComplex2</h1>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.1101/2025.05.01.651643v2">Paper</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#ensembles-and-reproducibility">Ensembles</a> ·
  <a href="#complexes-and-alignments">Complexes</a> ·
  <a href="#sequence-parallelism">Sequence parallelism</a> ·
  <a href="docs/inference.md">Inference guide</a>
</p>

**OpenComplex2 (OC2)** is a generative foundation model for biomolecular structure
prediction and conformational ensemble sampling. Use the Python API or command
line to turn sequences and ligand SMILES into 3D structures in mmCIF format.

## Key Features

- **(a) Responses to perturbations.** A single structure captures one conformation.
  Comparing ensembles across conditions can show how a sequence change or
  ligand binding shifts the balance between conformations.
- **(b) Multimodal ensemble generation.** OC2 generates independent all-atom
  samples of proteins, RNA, DNA, small-molecule ligands and their complexes.
- **(c) Paired-ensemble analysis.** Structural readouts include changes in
  domain orientation, chain dimensions and binding pocket location.
  Endpoint-based gFEP uses shifts in state populations to rank sequence
  variants, ligands or targets.
- **(d) Trunk-free diffusion.** OC2 runs the full network at each denoising
  step to refine relative geometry. A parameter-free solver reconstructs
  3D atomic coordinates.

![OpenComplex2 overview showing perturbation responses, multimodal sampling, paired-ensemble analysis and the diffusion architecture](img/oc2_overview.png)

*The Python API and CLI generate structures and ensembles. The comparisons
and gFEP scoring in panels a and c are downstream analyses outside this package.*

## Quick start

> **Model weights** · Inference requires a local `oc2_params.pt`. The checkpoint
> is distributed separately and has no public download link yet. You can
> install OC2 and run `oc2 --help` without it.

### Install

Use **Python 3.10+** and **PyTorch 2.6+** (2.10 recommended). From the repository
root, create a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
```

Install [PyTorch for your device](https://pytorch.org/get-started/locally/) in
that environment. Choose a CUDA build for GPU inference. Then install OC2.

```sh
python -m pip install .
oc2 --version
oc2 --help
```

Place `oc2_params.pt` in the repository root for these examples. OC2 never
downloads weights or sends sequences to a remote service.

<details>
<summary>Verify the checkpoint with SHA-256</summary>

Run `sha256sum oc2_params.pt` on Linux or `shasum -a 256 oc2_params.pt` on
macOS. Compare the digest with the value below. OC2 does not check it automatically.

```text
6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3
```

</details>

### Run a prediction

Run either example from the repository root. Both use a nine-residue protein
with a [synthetic alignment](examples/protein.a3m). No database is required.
OC2 defaults to CUDA. The first call may take longer while PyTorch compiles
attention. CPU inference can be slow even for this small example.

#### Command line

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m
```

The CLI prints a summary and writes 70 atoms to **`outputs/sample_0000.cif`**.
Rerunning the command replaces the file. Use `--out-dir` for the directory
and `--prefix` for the filename prefix. For CPU inference, append
`--device cpu --no-compile` to any single-process `oc2` command.

#### Python API

Load the model once and reuse it across requests. On CPU, pass
`device="cpu", compile=False` to `oc2.load_model`.

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
result.save_mmcif("prediction.cif")
print(result.summary())
```

This snippet and [examples/predict.py](examples/predict.py) write
`prediction.cif`. By default, `save_mmcif` refuses to replace an existing file.
Pass `overwrite=True` to replace it.

Use `result.coordinates` for unrounded positions in Å, in the order of
`result.atoms`, or `result.mmcif` for the file contents in memory. The
[summary metrics](docs/inference.md#reconstruction-diagnostics) describe
reconstruction. The mmCIF B-factor column is fixed at 1.00 and conveys no confidence score.

## Ensembles and reproducibility

The CLI writes one mmCIF file per sample. This command requests three samples
and cycles through the [spread settings](docs/inference.md#choose-a-spread-and-seed)
in the `idp` preset.

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --num-samples 3 --seed 7 --spread idp --out-dir outputs/ensemble
```

Reuse `model` and `protein` from the [Python example](#python-api).
`model.predict` requests index zero by default. Use `model.sample` to advance
one structure at a time, starting at zero.

```python
for frame in model.sample(protein, num_samples=3, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

second = model.predict(protein, seed=7, sample_index=1, spread="idp")
```

The last line recomputes the second structure (`outputs/ensemble/sample_0001.cif`)
without generating the first. The pair **`(seed, sample_index)`** identifies
a sample independently of the total count.

Keep the inputs, alignments, weights, original spread and execution environment
fixed. Bitwise equality is not guaranteed. See the [runnable example](examples/sample_ensemble.py)
and [reproducibility checklist](docs/inference.md#reproduce-a-sample).

## Complexes and alignments

Reuse the [loaded model](#python-api) to predict two copies of a protein
(chains A and B) and one RNA (chain C) together.

```python
target = oc2.Complex([oc2.Protein("ACD", copies=2), oc2.RNA("GU")])
complex_result = model.predict(target)
```

You can also load [examples/complex.json](examples/complex.json) with
`oc2.Complex.from_json(path)` in Python. The CLI accepts the same file.

```sh
oc2 --ckpt oc2_params.pt --input-json examples/complex.json --out-dir outputs/complex
```

- **Ligands** use SMILES and require RDKit. Install with
  `python -m pip install '.[ligands]'`. See [all input types](docs/inference.md#specify-one-target).
- **Multiple sequence alignments (MSAs)** are optional. Use `--protein ACDEFGHIK`
  or `oc2.Protein("ACDEFGHIK")` for the query alone. You can also supply
  [per-chain or paired A3M files](docs/inference.md#supply-alignments)
  or opt in to [local MSA search](docs/inference.md#local-msa-search).
- **[Species pairing](docs/inference.md#optional-species-pairing)** can use public
  lineage data from [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/datasets/taxonomy/).
  OC2 needs local taxonomy tables only when building a new paired A3M.

## Sequence parallelism

To split **one prediction** across four GPUs, launch four processes on a
2 × 2 grid. The `--sp-size` argument sets the grid width.

```sh
torchrun --nproc-per-node=4 -m opencomplex2 --sp-size 2 \
    --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m \
    --out-dir outputs/parallel
```

In a [Python script launched with torchrun](docs/inference.md#sequence-parallelism),
pass `sp_size=2` to `oc2.load_model`. Every rank must request the same samples
in the same order. Only rank zero receives a `Prediction`. Other ranks receive
`None`, so guard file writes with `if result is not None:`. Keep the grid fixed
when reproducing a sample. See also [memory controls](docs/inference.md#control-computation-and-memory).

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

For questions and bug reports, open a [GitHub issue](https://github.com/ocx-lab/OpenComplex2/issues).
For other inquiries, contact Qiwei Ye at [qwye@baai.ac.cn](mailto:qwye@baai.ac.cn).

[Contributing](CONTRIBUTING.md) · [Code license (Apache 2.0)](LICENSE)
