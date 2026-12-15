# Contributing to OpenComplex2

Report problems in [GitHub Issues](https://github.com/ocx-lab/OpenComplex2/issues).
Include a small reproducible input that you can share, the package revision,
Python and PyTorch versions, hardware, grid width, seed, sample index, spread
and inference settings. Keep checkpoints and sensitive inputs out of issues and
pull requests.

## Local checks

From a checkout, activate a virtual environment with a suitable PyTorch build.
The `ligands` extra enables RDKit tests. The `msa` extra runs HMMER on small,
synthetic FASTA databases and checks species pairing. The `dev` extra includes
Gemmi for an independent check of exported structures. CI runs these checks
with Python 3.11 and PyTorch 2.10.0 on CPU.

```sh
python -m pip install -e '.[dev,ligands,msa]'
export OMP_NUM_THREADS=1
ruff format --check .
ruff check .
python -m pytest -q
```

The tests run offline without a checkpoint. They cover input handling, local
alignments, tensor layout, attention, noise generation, reconstruction and the
Python and CLI interfaces. Include a focused regression test for each behavior
change. Document user-visible changes in the [inference guide](docs/inference.md).

The [Apache License 2.0](LICENSE) covers the code in this repository.
Model weights and external databases are distributed separately.

## Check a local checkpoint

To compare two CPU samples from the installed package with direct index selection
and CLI output, run

```sh
python tests/verify_checkpoint.py oc2_params.pt --device cpu
```

This check uses a short diffusion schedule and synthetic alignment. It compares
atom order, unrounded coordinates and diagnostics across Python calls, then
checks the CLI's mmCIF files against the Python output. It does not measure
prediction accuracy. For a full run, follow the [quick start](README.md#run-a-prediction).

Keep the device, grid, precision, input and weights fixed across comparisons.
Investigate the first difference and measure repeatability on the same system
before proposing a numerical tolerance.

## Where to start

* [model.py](src/opencomplex2/model.py) validates requests before the first
  iteration. Each step builds features, samples relative geometry and reconstructs
  one structure before returning control.
* [inputs.py](src/opencomplex2/inputs.py), [msa.py](src/opencomplex2/msa.py)
  and [features.py](src/opencomplex2/features.py) keep immutable inputs, parsed
  alignments and sample-specific tensors separate.
* [network.py](src/opencomplex2/network.py) defines the checkpoint layout.
  [diffusion.py](src/opencomplex2/diffusion.py) updates ordered pair tiles and
  [parallel.py](src/opencomplex2/parallel.py) implements their communication.
* [solver.py](src/opencomplex2/solver.py) fits atom coordinates with gradients.
  [prediction.py](src/opencomplex2/prediction.py) keeps only CPU results.
  [mmcif.py](src/opencomplex2/mmcif.py) generates the same rows for in-memory
  text and streamed file output.
