# Contributing to OpenComplex2

Use [GitHub Issues](https://github.com/ocx-lab/OpenComplex2/issues) to report a
problem. Include the output of `oc2 --version` (or your Git commit), Python and
PyTorch versions, hardware and a minimal example you can share. For predictions,
include `sp_size`, `seed`, `sample_index`, the original `spread` and any custom
options. Keep checkpoints and private inputs out of issues and pull requests.

## Local checks

From the repository root, activate a virtual environment with PyTorch 2.6 or
newer installed for your device. The `all` extra includes `ligands` and `msa`
for RDKit, local HMMER searches and species pairing. The `dev` extra includes
Gemmi to check exported structures independently. CI runs these checks
on CPU with Python 3.10 and PyTorch 2.6.0, and with Python 3.11 and PyTorch 2.10.0.

```sh
python -m pip install -e '.[dev,all]'
export OMP_NUM_THREADS=1
ruff format --check .
ruff check .
pyright
python -m pytest -q
```

The tests run offline without a checkpoint. Include a focused regression test
for each behavior change. Document user-visible changes in the
[inference guide](docs/inference.md).

## Where to start

Follow a Python call from [`model.py`](src/opencomplex2/model.py) or a command
from [`cli.py`](src/opencomplex2/cli.py). Both use the same inference path.
Each iteration builds features, samples relative geometry and reconstructs
one structure.

| Task | Modules | Tests |
| --- | --- | --- |
| Load weights and select a sample | [model](src/opencomplex2/model.py), [randomness](src/opencomplex2/randomness.py) | [test_model](tests/test_model.py) |
| Parse commands and validate requests | [cli](src/opencomplex2/cli.py), [inputs](src/opencomplex2/inputs.py), [options](src/opencomplex2/options.py) | [test_cli](tests/test_cli.py), [test_inputs](tests/test_inputs.py) |
| Resolve alignments and search locally | [msa](src/opencomplex2/msa.py), [_hmmer](src/opencomplex2/_hmmer.py), [pairing](src/opencomplex2/pairing.py) | [test_search](tests/test_search.py), [test_hmmer](tests/test_hmmer.py), [test_local_search](tests/test_local_search.py) |
| Build per-sample features | [chemistry](src/opencomplex2/chemistry.py), [features](src/opencomplex2/features.py) | [test_features](tests/test_features.py) |
| Sample relative geometry | [network](src/opencomplex2/network.py), [diffusion](src/opencomplex2/diffusion.py), [parallel](src/opencomplex2/parallel.py) | [test_network](tests/test_network.py) |
| Reconstruct coordinates and export mmCIF | [solver](src/opencomplex2/solver.py), [_atoms](src/opencomplex2/_atoms.py), [prediction](src/opencomplex2/prediction.py), [mmcif](src/opencomplex2/mmcif.py) | [test_prediction](tests/test_prediction.py), [test_mmcif](tests/test_mmcif.py) |

## Check a local checkpoint

[`tests/verify_checkpoint.py`](tests/verify_checkpoint.py) is a standalone
script outside the pytest suite. To check a local checkpoint on CPU, run

```sh
python tests/verify_checkpoint.py oc2_params.pt --device cpu
```

The script samples two structures with a short diffusion schedule and a
synthetic alignment. It recomputes both indices in reverse order, compares
atom order, unrounded coordinates and diagnostics, then checks the CLI's mmCIF
files against Python output. It does not measure prediction accuracy. For a
full run, follow the [quick start](README.md#run-a-prediction).

Keep the device, grid, precision, input and weights fixed across comparisons.
Investigate the first difference and measure repeatability on the same system
before proposing a numerical tolerance.

The [Apache License 2.0](LICENSE) covers the code in this repository.
Model weights and external databases are distributed separately.
