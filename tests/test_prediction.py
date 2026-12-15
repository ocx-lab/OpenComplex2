"""Check reconstruction, atom correspondence and mmCIF output."""

import inspect
import json
import subprocess
import sys
import weakref
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from opencomplex2 import InferenceOptions, solver
from opencomplex2._atoms import AtomSite, ChainInfo
from opencomplex2.constants import DENSE_ATOMS, GEOM_DIM
from opencomplex2.parallel import PairGrid
from opencomplex2.prediction import Atom, Prediction


def _features():
    slots = torch.full((2, DENSE_ATOMS), -1, dtype=torch.long)
    slots[0, [0, 2]] = torch.tensor([1, 2])
    slots[1, :2] = torch.tensor([0, 1])
    return {
        "grid": PairGrid(2, torch.device("cpu")),
        "atom_indices": slots,
        "dense_exists": (slots >= 0).float(),
        "n_tokens": 2,
        "sym_multiplier": 1,
        "achiral_mask": torch.zeros(2),
        "single_atom": torch.zeros(2, dtype=torch.bool),
        "entity_id": torch.zeros(2, dtype=torch.long),
        "asu_atoms": [
            [
                AtomSite(1, 0, "GLY", "N", "N", 0, 2),
                AtomSite(2, 1, "MSE", "CA", "C", 0, 0),
                AtomSite(3, 2, "ALA", "C", "C", 1, 1),
            ],
            [AtomSite(1, 0, "UNL", "CL1", "CL", 1, 0)],
        ],
        "chains": [
            ChainInfo(1, "protein", ("GLY", "MSE", "ALA"), True),
            ChainInfo(2, "smiles", (), False),
        ],
        "motif_bonds": [],
    }


def _reconstruct(features, geometry=None):
    if geometry is None:
        geometry = torch.ones((2, 2, GEOM_DIM))
    return solver.reconstruct(
        geometry,
        features,
        request_seed=7,
        sample_index=3,
        sp_size=1,
        spread=45,
        sampling_options=InferenceOptions(),
    )


@pytest.fixture
def prediction(monkeypatch):
    dense = torch.zeros((2, 1, DENSE_ATOMS, 3))
    dense[0, 0, 2] = torch.tensor([1.123456, -2, 3])
    dense[0, 0, 0] = torch.tensor([10, 11, 12])
    dense[1, 0, 1] = torch.tensor([13, 14, 15])
    dense[1, 0, 0] = torch.tensor([16, 17, 18])
    monkeypatch.setattr(solver, "_solve_single_start", lambda *_: (dense, 0.125))
    result = _reconstruct(_features())
    dense.zero_()
    return result


def test_prediction_is_a_result_without_a_public_chain_constructor():
    assert "_chains" not in inspect.signature(Prediction).parameters
    with pytest.raises(TypeError, match="Model.predict"):
        Prediction()


def test_result_types_can_be_imported_without_the_model():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from opencomplex2 import Atom, Metrics, Prediction, PredictionSummary; "
            "assert not {'torch', 'scipy', 'opencomplex2.features'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_export_order_precision_and_cyclization(prediction):
    assert prediction.atoms == (
        Atom("A", 1, "GLY", "N", "N", False),
        Atom("A", 2, "MSE", "CA", "C", True),
        Atom("A", 3, "ALA", "C", "C", False),
        Atom("B", 1, "UNL", "CL1", "CL", True),
    )
    expected = np.array(
        [[1.123456, -2, 3], [10, 11, 12], [13, 14, 15], [16, 17, 18]], dtype=np.float32
    )
    np.testing.assert_array_equal(prediction.coordinates, expected, strict=True)
    with pytest.raises(ValueError, match="read-only"):
        prediction.coordinates[0, 0] = 0
    text = prediction.mmcif
    assert text.startswith("data_OC2\n") and text.endswith("#\n")
    assert "ATOM 1 N N . GLY A 1 1 ? 1.123 -2.000 3.000" in text
    assert "HETATM 2 C CA . MSE A 1 2 ? 10.000 11.000 12.000" in text
    assert "HETATM 4 CL CL1 . UNL B 2 . ? 16.000 17.000 18.000" in text
    assert "covale1 covale A ALA 3 C" in text
    assert "A GLY 1 N" in text


def test_summary_is_independent_and_needs_no_mmcif(prediction, monkeypatch):
    monkeypatch.setattr(Prediction, "mmcif", property(lambda _: pytest.fail("unexpected mmCIF")))
    row = prediction.summary()
    assert json.loads(json.dumps(row)) == {
        "request_seed": 7,
        "sample_index": 3,
        "sp_size": 1,
        "spread": 45,
        "n_tokens": 2,
        "solve_loss": 0.125,
        "valid_bonds_ratio": 0.0,
        "symmetry": "C",
        "ca_rg": None,
    }
    row["request_seed"] = 8
    assert prediction.summary()["request_seed"] == 7
    assert "n_atoms=4" in repr(prediction)
    assert "coordinates" not in repr(prediction)


def test_save_protects_existing_files(prediction, tmp_path):
    path = tmp_path / "sample.cif"
    assert prediction.save_mmcif(str(path)) == path
    assert path.read_text() == prediction.mmcif
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        prediction.save_mmcif(path)
    assert path.read_text() == "keep"
    prediction.save_mmcif(path, overwrite=True)
    assert path.read_text() == prediction.mmcif
    with pytest.raises(FileNotFoundError):
        prediction.save_mmcif(tmp_path / "missing" / path.name)


def test_assign_copies_before_export(monkeypatch):
    features = _features()
    features["sym_multiplier"] = 2
    features["motif_bonds"] = [(0, 1, 0, 1)]
    dense = torch.zeros((2, 2, DENSE_ATOMS, 3))
    dense[0, :, 0, 0] = torch.tensor([-1.0, 1.0])
    dense[1, :, 1, 0] = torch.tensor([2.0, -2.0])
    monkeypatch.setattr(solver, "_solve_single_start", lambda *_: (dense, 0.0))
    result = _reconstruct(features)
    assert "".join(a.chain_id for a in result.atoms) == "AAABCCCD"
    assert result.metrics.valid_bonds_ratio == 1.0
    assert result.metrics.ca_rg is None
    np.testing.assert_array_equal(result.coordinates[[1, 2, 5, 6], 0], [1, 2, -1, -2])
    assert "covale2 covale C ALA 3 C" in result.mmcif
    assert "C GLY 1 N" in result.mmcif


def test_solver_gradients_and_single_chain_radius():
    features = _features()
    features["asu_atoms"] = [
        [AtomSite(1, 1, "MSE", "CA", "C", 0, 0), AtomSite(2, 1, "GLY", "CA", "C", 1, 0)]
    ]
    features["chains"] = [ChainInfo(1, "protein", ("MSE", "GLY"), False)]
    precision = torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(7)
        result = _reconstruct(features)
        assert not torch.is_grad_enabled()
    assert torch.get_float32_matmul_precision() == precision
    assert np.isfinite(result.metrics.solve_loss)
    first, second = result.coordinates
    assert result.metrics.ca_rg == pytest.approx(np.linalg.norm(first - second) / 2, abs=1e-6)


def test_converged_start_skips_remaining_random_draws(monkeypatch):
    offsets = []

    def trial(*args):
        offset = args[-2]
        offsets.append(offset)
        dense = torch.full((2, 1, DENSE_ATOMS, 3), offset)
        return dense, 1e-9 if offset == 5 else 0.1

    monkeypatch.setattr(solver, "_solve_single_start", trial)
    result = _reconstruct(_features())
    assert offsets == [0, 5]
    assert result.metrics.solve_loss == 1e-9
    assert np.all(result.coordinates == 5)


@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
def test_nonfinite_geometry_is_rejected_only_for_occupied_slots(monkeypatch, value):
    # Motif zero uses sparse slots 1 and 2. Its unused dense slots gather
    # sparse slot zero before masking. Padding rows and columns are ignored.
    geometry = torch.ones((3, 3, GEOM_DIM))
    geometry[:, 0, :4] = value
    geometry[2] = geometry[:, 2] = value
    trial = Mock(return_value=(torch.zeros((2, 1, DENSE_ATOMS, 3)), 0.0))
    monkeypatch.setattr(solver, "_solve_single_start", trial)
    _reconstruct(_features(), geometry)
    dense = trial.call_args.args[0]
    assert torch.isfinite(dense).all()
    assert torch.count_nonzero(dense[:, 0, 1]) == 0
    geometry[1, 0, 7] = value  # Distance channel of occupied sparse slot 1.
    with pytest.raises(ValueError, match="Non-finite geometry"):
        _reconstruct(_features(), geometry)
    assert trial.call_count == 1


def test_nonfinite_tile_stops_peers_before_solver_collectives(monkeypatch):
    features = _features()
    features["grid"].mesh = Mock()

    def reduce_validity(valid, *, op):
        assert op == torch.distributed.ReduceOp.MIN
        assert valid.item() == 1
        valid.zero_()  # A different rank found an invalid occupied slot.

    monkeypatch.setattr(solver.dist, "all_reduce", reduce_validity)
    monkeypatch.setattr(solver, "_solve", lambda *_: pytest.fail("solver must not start"))
    with pytest.raises(ValueError, match="Non-finite geometry"):
        _reconstruct(features)


@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
def test_nonfinite_start_is_skipped_even_if_its_loss_looks_best(monkeypatch, value):
    bad = torch.zeros((2, 1, DENSE_ATOMS, 3))
    bad[0, 0, 2, 0] = value
    good = torch.ones_like(bad)
    good[0, 0, 1, 0] = value  # Unused atom.
    trial = Mock(side_effect=[(bad, 0.0), (good, value), (good, 0.5)])
    monkeypatch.setattr(solver, "_solve_single_start", trial)
    result = _reconstruct(_features())
    assert trial.call_count == 3
    assert result.metrics.solve_loss == 0.5
    assert np.all(result.coordinates == 1)


def test_retry_releases_failed_solver_tensors(monkeypatch):
    buffers = []

    def attempt(*args):
        if not buffers:
            scratch = torch.zeros_like(args[0])
            buffers.append(weakref.ref(scratch))
            raise solver._NonFiniteStart("non-finite loss")
        assert buffers[0]() is None
        return torch.zeros((2, 1, DENSE_ATOMS, 3)), 0.0

    monkeypatch.setattr(solver, "_solve_single_start", attempt)
    assert _reconstruct(_features()).metrics.solve_loss == 0.0


def test_nan_starts_restore_precision_and_preserve_cause(monkeypatch):
    features = _features()
    features["achiral_mask"][0] = torch.nan
    trial = Mock(wraps=solver._solve_single_start)
    monkeypatch.setattr(solver, "_solve_single_start", trial)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with (
            torch.random.fork_rng(devices=[]),
            pytest.raises(RuntimeError, match="All structure solver starts") as caught,
        ):
            _reconstruct(features)
        assert isinstance(caught.value.__cause__, solver._NonFiniteStart)
        assert "NaN" in str(caught.value.__cause__)
        assert caught.value.__cause__.__traceback__ is None
        assert torch.get_float32_matmul_precision() == "high"
        assert trial.call_count == 3
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize(
    ("error", "failed_index"),
    [
        (torch.OutOfMemoryError("allocation failed"), 0),
        (torch.OutOfMemoryError("allocation failed"), 1),
        (RuntimeError("collective failed"), 1),
        (ValueError("invalid shape"), 0),
        (AssertionError("invalid state"), 1),
    ],
)
def test_fatal_error_stops_solver_even_with_other_valid_starts(monkeypatch, error, failed_index):
    valid = torch.zeros((2, 1, DENSE_ATOMS, 3)), 0.1
    outcomes = [valid, valid, valid]
    outcomes[failed_index] = error
    trial = Mock(side_effect=outcomes)
    monkeypatch.setattr(solver, "_solve_single_start", trial)
    previous = torch.get_float32_matmul_precision()
    with pytest.raises(type(error)) as caught:
        _reconstruct(_features())
    assert caught.value is error
    assert trial.call_count == failed_index + 1
    assert torch.get_float32_matmul_precision() == previous


def test_symmetric_solver_uses_float32_even_with_float64_default():
    features = _features()
    features["sym_multiplier"] = 2
    geometry = torch.ones((2, 2, GEOM_DIM), dtype=torch.float32)
    previous = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(11)
        try:
            torch.set_default_dtype(torch.float64)
            result = solver.reconstruct(
                geometry,
                features,
                request_seed=11,
                sample_index=0,
                sp_size=1,
                spread=30,
                sampling_options=InferenceOptions(),
            )
            assert torch.get_default_dtype() == torch.float64
        finally:
            torch.set_default_dtype(previous)
    assert result.coordinates.dtype == np.float32
    assert result.metrics.symmetry == "C"
    assert np.isfinite(result.metrics.solve_loss)
