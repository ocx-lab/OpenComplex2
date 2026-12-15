"""Exercise public request lifetimes, index selection and RNG isolation without weights."""

import random
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

import opencomplex2 as oc2
from opencomplex2 import model
from opencomplex2.randomness import (
    _cpu_seed,
    preserve_randomness,
    sample_randomness,
)


def _states():
    algorithm, keys, *rest = np.random.get_state()
    return (
        random.getstate(),
        algorithm,
        keys.tobytes(),
        rest,
        torch.get_rng_state().numpy().tobytes(),
        torch.get_float32_matmul_precision(),
        torch.is_grad_enabled(),
    )


def _small_network():
    return nn.Sequential(nn.Embedding(19, 16), nn.Linear(16, 9), nn.Linear(9, 3, bias=False))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    with preserve_randomness(torch.device("cpu")):
        torch.save(_small_network().state_dict(), path)
    monkeypatch.setattr(model, "OC2Denoiser", _small_network)
    return path


@pytest.fixture
def predictor(checkpoint, monkeypatch):
    # Retain the real feature pipeline and reconstruction. Only replace the denoiser.
    def geometry(network, features, *, spread, options):
        assert not network.training
        assert not torch.is_autocast_enabled("cpu")
        n = features["n_tokens"]
        values = torch.rand(n, n, 134, 4)
        values[..., :3] -= 0.5
        values[..., 3] = 0.5 + 0.2 * values[..., 3]
        return values.flatten(-2)

    monkeypatch.setattr(model, "sample_geometry", geometry)
    return oc2.load_model(checkpoint, device="cpu", compile=False)


@pytest.mark.parametrize("seed", [0, 42, 2**32 - 1])
def test_first_index_seeds_rank_noise_directly(seed):
    device = torch.device("cpu")
    with preserve_randomness(device):
        for rank in (0, 3):
            rng = torch.Generator(device=device).manual_seed(seed + rank)
            expected = torch.randn(5, generator=rng)
            with sample_randomness(seed, 0, rank, device, world_size=4) as ligand:
                assert torch.initial_seed() == seed + rank
                assert torch.equal(torch.randn(5), expected)
                assert random.random() == random.Random(seed).random()
                assert ligand.getrandbits(31) == random.Random(seed).getrandbits(31)
                assert np.random.rand() == np.random.RandomState(seed).rand()


@pytest.mark.parametrize("index", [0, 1, 734])
def test_feature_rng_shared_across_ranks_but_noise_differs(index):
    def draws(rank):
        with sample_randomness(7, index, rank, torch.device("cpu"), world_size=4) as ligand:
            return random.random(), ligand.random(), np.random.rand(), torch.rand(1).item()

    a, b = draws(0), draws(1)
    assert a[:3] == b[:3]
    assert a[3] != b[3]


def test_distinct_cpu_indices_for_previous_seed_collision(predictor):
    target = oc2.Protein("AG")
    a, b = (predictor.predict(target, seed=42, sample_index=i) for i in (1737, 43705))
    assert a.mmcif != b.mmcif
    assert not np.array_equal(a.coordinates, b.coordinates)
    assert predictor.predict(target, seed=42, sample_index=1737).mmcif == a.mmcif


@pytest.mark.parametrize("seed,world_size", [(0, 1), (42, 4), (2**32 - 1, 9)])
def test_cpu_noise_seed_permutation(seed, world_size):
    limit = 2**32 // world_size
    indices = [*range(65536 // world_size), limit - 1]
    seeds = {
        _cpu_seed(seed, i, rank, world_size) % 2**32 for i in indices for rank in range(world_size)
    }
    assert len(seeds) == len(indices) * world_size
    for rank in range(world_size):
        assert _cpu_seed(seed, 0, rank, world_size) == seed + rank


def test_serial_cpu_streams_unchanged():
    indices = (0, 1, 1737, 43705, 2**32 - 1)
    assert [_cpu_seed(42, i, 0, 1) for i in indices] == [
        42,
        3577447604,
        1476011677,
        2835491652,
        683746547,
    ]


def test_parallel_noise_does_not_reuse_another_samples_tile():
    def noise(index, rank):
        with sample_randomness(42, index, rank, torch.device("cpu"), world_size=4):
            return torch.randn(4, 4, 536)

    before = _states()
    a = noise(4400, 3)
    assert not torch.equal(a, noise(4401, 0))
    assert torch.equal(a, noise(4400, 3))
    assert before == _states()


@pytest.mark.parametrize("seed,index,rank", [(42, 197753838, 0), (2**32 - 1, 641351185, 1)])
def test_parallel_permutation_skips_reserved_first_sample_seeds(seed, index, rank):
    # Each counter initially maps to the seed reserved for sample zero, rank one.
    initial = {_cpu_seed(seed, 0, r, 4) % 2**32 for r in range(4)}
    assert _cpu_seed(seed, index, rank, 4) not in initial


@pytest.mark.parametrize("width", [2, 3])
def test_cpu_sample_limit_accounts_for_all_grid_ranks(predictor, monkeypatch, width):
    monkeypatch.setattr(predictor, "_sp_size", width)
    monkeypatch.setattr(predictor, "_rank", width**2 - 1)
    limit = 2**32 // width**2
    target = oc2.Protein("G")
    with pytest.raises(ValueError, match="num_samples"):
        predictor.sample(target, num_samples=limit + 1)
    with pytest.raises(ValueError, match="sample_index"):
        predictor.predict(target, sample_index=limit)

    # Exercise the real request and generator without creating a process group.
    with patch.object(predictor, "_compute", side_effect=lambda *_: torch.initial_seed()):
        assert next(predictor.sample(target, num_samples=limit)) == 42 + width**2 - 1
        assert predictor.predict(target, sample_index=limit - 1) == _cpu_seed(
            42, limit - 1, width**2 - 1, width**2
        )


def test_cuda_stream_unchanged_without_device():
    device = torch.device("cuda:0")
    with (
        patch("torch.random.fork_rng"),
        patch("torch.cuda.device"),
        patch("torch.cuda.manual_seed") as seed_cuda,
    ):
        with sample_randomness(42, 1737, 2, device, world_size=4):
            words = np.random.SeedSequence([42, 1737]).generate_state(4)
            seed_cuda.assert_called_once_with((int(words[0]) + (int(words[1]) << 32) + 2) % 2**64)


def test_checkpoint_resolved_at_call_time(checkpoint, monkeypatch):
    monkeypatch.setenv("OC2_CHECKPOINT", str(checkpoint))
    assert oc2.load_model(device="cpu", compile=False).is_master
    monkeypatch.setenv("OC2_CHECKPOINT", "missing.pt")
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        oc2.load_model(device="cpu", compile=False)
    assert oc2.load_model(checkpoint, device="cpu", compile=False).is_master


def test_cpu_device_index_and_grid_size(checkpoint):
    predictor = oc2.load_model(checkpoint, device="cpu:0", compile=False)
    assert predictor.sp_size == 1
    with pytest.raises(AttributeError):
        predictor.sp_size = 2


def test_only_one_load_and_strict_state_dict(checkpoint):
    before = _states()
    with patch.object(torch, "load", wraps=torch.load) as load:
        predictor = oc2.load_model(checkpoint, device="cpu", compile=False)
        assert predictor.is_master
        load.assert_called_once_with(
            checkpoint, map_location=torch.device("cpu"), weights_only=True
        )
    assert before == _states()

    torch.save({}, checkpoint)
    with pytest.raises(RuntimeError, match="Missing key"):
        oc2.load_model(checkpoint, device="cpu", compile=False)
    assert before == _states()


def test_missing_weights_and_invalid_grid(checkpoint):
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        oc2.load_model(checkpoint.with_name("missing.pt"))
    with pytest.raises(ValueError, match="4 processes"):
        oc2.load_model(checkpoint, device="cpu", sp_size=2)


@pytest.mark.parametrize("initial, expected", [(8, 64), (128, 128)])
def test_compilation_limit_restored_after_failure(initial, expected):
    from torch._dynamo import config

    with config.patch(cache_size_limit=initial):
        with pytest.raises(RuntimeError, match="interrupted"):
            with model._compilation_limits(compiled=True):
                assert config.cache_size_limit == expected
                raise RuntimeError("interrupted")
        assert config.cache_size_limit == initial


@pytest.mark.parametrize(
    "options, error",
    [
        ({"num_samples": 0}, ValueError),
        ({"num_samples": 2**32 + 1}, ValueError),
        ({"num_samples": True}, TypeError),
        ({"seed": -1}, ValueError),
        ({"seed": 2**32}, ValueError),
        ({"seed": False}, TypeError),
        ({"spread": []}, ValueError),
        ({"spread": "low,38"}, ValueError),
        ({"spread": [True]}, TypeError),
        ({"spread": {"low"}}, TypeError),
        ({"options": {}}, TypeError),
    ],
)
def test_invalid_sample_fails_before_iteration(predictor, options, error):
    with pytest.raises(error):
        predictor.sample(oc2.Protein("A", a3m="not-read.a3m"), **options)


@pytest.mark.parametrize(
    "index,error", [(-1, ValueError), (2**32, ValueError), (True, TypeError), (1.0, TypeError)]
)
def test_invalid_index_fails_before_reading_input(predictor, index, error):
    with pytest.raises(error, match="sample_index"):
        predictor.predict(oc2.Protein("A", a3m="not-read.a3m"), sample_index=index)


def test_spread_and_options():
    assert "parse_spread" in oc2.__all__
    assert oc2.parse_spread(["Low Medium", "medium-high", 30, "static,idp"]) == (
        32,
        37,
        30,
        0,
        37,
        41,
        45,
    )
    with pytest.raises(ValueError, match="chunk_size"):
        oc2.InferenceOptions(online_qkv=True)
    with pytest.raises(ValueError, match="step_stride"):
        oc2.InferenceOptions(step_stride=0)
    with pytest.raises(TypeError, match="self_cond_iters"):
        oc2.InferenceOptions(self_cond_iters=True)
    options = oc2.InferenceOptions(online_qkv=True, chunk_size=4)
    with pytest.raises(FrozenInstanceError):
        options.chunk_size = 5


def test_paths_fixed_now_alignments_loaded_once_on_first_next(predictor, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("query.a3m")
    target = oc2.Protein("AG", a3m=path)
    spreads = ["idp"]
    samples = predictor.sample(target, num_samples=2, spread=spreads)
    spreads.clear()
    path.write_text(">query\nAG\n")
    monkeypatch.chdir(tmp_path.parent)
    with patch.object(model, "prepare_features", wraps=model.prepare_features) as prepare:
        first = next(samples)
        assert first.spread == 37 and prepare.call_count == 1
        (tmp_path / path).write_text(">mismatch\nAA\n")
        assert next(samples).spread == 41 and prepare.call_count == 2
        assert (
            prepare.call_args_list[0].kwargs["alignments"]
            is prepare.call_args_list[1].kwargs["alignments"]
        )
        assert list(samples) == []

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="query sequence mismatch"):
        predictor.predict(target)
    with pytest.raises(FileNotFoundError):
        next(predictor.sample(oc2.Protein("AG", a3m="missing.a3m")))


def test_predictions_record_effective_options(predictor):
    target = oc2.Protein("AG")
    assert predictor.predict(target).sampling_options == oc2.InferenceOptions()
    options = oc2.InferenceOptions(self_cond_iters=2, step_stride=750, chunk_size=4)
    sample = next(predictor.sample(target, options=options))
    assert sample.sampling_options == options
    assert "sampling_options" not in sample.summary()


def test_batch_prefix_and_direct_index_after_unrelated_calls(predictor):
    target = oc2.Protein("AG")
    stream = predictor.sample(target, num_samples=2, spread="idp")
    with torch.inference_mode(), torch.autocast("cpu"):
        before = _states()
        first = next(stream)
        assert before == _states()
        assert torch.is_autocast_enabled("cpu")
    predictor.predict(oc2.RNA("G"), seed=123)
    with preserve_randomness(torch.device("cpu")):
        np.random.rand(15)
        torch.randn(7)
        random.random()
        before = _states()
        second = next(stream)
        assert before == _states()

    prefix = predictor.sample(target, num_samples=10, spread="idp")
    assert next(prefix).mmcif == first.mmcif
    assert next(prefix).mmcif == second.mmcif
    assert first.mmcif != second.mmcif
    with patch.object(model, "sample_geometry", wraps=model.sample_geometry) as denoise:
        direct = predictor.predict(target, spread="idp", sample_index=1)
        assert direct.summary() == second.summary()
        assert direct.atoms == second.atoms
        np.testing.assert_array_equal(direct.coordinates, second.coordinates)
        chosen = predictor.predict(target, spread="idp", sample_index=734)
        assert chosen.sample_index == 734 and chosen.spread == 45 and chosen.request_seed == 42
        assert denoise.call_count == 2


def test_second_failure_releases_state_and_keeps_first_result(predictor, monkeypatch):
    target = oc2.Protein("AG")
    samples = predictor.sample(target, num_samples=3)
    first = next(samples)

    def fail(*args, **kwargs):
        torch.randn(5)
        np.random.rand()
        random.random()
        raise torch.OutOfMemoryError("simulated")

    before = _states()
    with monkeypatch.context() as changes:
        changes.setattr(model, "sample_geometry", fail)
        with pytest.raises(
            torch.OutOfMemoryError, match="Sample 1 failed during diffusion"
        ) as error:
            next(samples)
        assert isinstance(error.value.__cause__, torch.OutOfMemoryError)
        assert list(samples) == []
    assert before == _states()
    assert predictor.predict(target).mmcif == first.mmcif


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(2, "missing file", "missing.dat"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte"),
        ModuleNotFoundError("optional dependency", name="optional", path="extension.so"),
    ],
)
def test_sample_preserves_structured_exceptions(predictor, failure):
    before = _states()
    with (
        patch.object(model, "prepare_features", side_effect=failure),
        pytest.raises(type(failure)) as caught,
    ):
        predictor.predict(oc2.Protein("A"), sample_index=4)
    assert caught.value is failure
    if sys.version_info >= (3, 11):
        assert "Sample 4 failed during feature preparation" in failure.__notes__
    assert _states() == before
