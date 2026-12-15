"""Exercise the checkpoint architecture and diffusion without a trained model."""

import random

import torch

from opencomplex2.constants import GEOM_DIM, NUM_SLOTS
from opencomplex2.diffusion import _mask_geometry_, sample_geometry
from opencomplex2.features import prepare_features
from opencomplex2.inputs import RNA, Complex, Protein
from opencomplex2.msa import load_alignments
from opencomplex2.network import OC2Denoiser, PivotalAttention, pivotal_attention_chunk
from opencomplex2.options import InferenceOptions
from opencomplex2.parallel import PairGrid


def test_checkpoint_layout_without_allocating_weights():
    with torch.device("meta"):
        model = OC2Denoiser()
    weights = model.state_dict()
    assert len(weights) == 647
    assert weights["embedder.geom_proj.weight"].shape == (1024, 536)
    assert weights["head.weight"].shape == (536, 1024)
    assert [block.use_msa for block in model.blocks] == [True] * 8 + [False] * 24


def test_attention_adds_the_weighted_sum_of_both_paths_to_the_residual():
    # With scalar identity projections the key and value for pivot j both
    # reduce to y[i, j] + y[j, k]. Compute each pair independently.
    y = torch.tensor([[0.0, 1.0, 2.0], [2.0, 0.0, -1.0], [1.0, 3.0, 0.0]])
    residual = torch.full_like(y, 4.0)
    expected = residual.clone()
    for i in range(3):
        for k in range(3):
            paths = y[i, :] + y[:, k]
            weights = torch.softmax(0.5 * y[i, k] * paths, dim=0)
            expected[i, k] += torch.dot(weights, paths)

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        attention = PivotalAttention(c_z=1, head_dim=1)
        for weight in attention.parameters():
            weight.fill_(1.0)
        attention(
            y.unsqueeze(-1),
            PairGrid(3, torch.device("cpu")),
            attn_fn=pivotal_attention_chunk,
            chunk_size=None,
            online_qkv=False,
            out=residual.unsqueeze(-1),
        )
    torch.testing.assert_close(residual, expected)


def test_attention_tiles_match_dense_attention():
    # A short final chunk on both axes must still attend to all five pivots.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(12)
        attention = PivotalAttention(c_z=16, head_dim=8)
        grid = PairGrid(5, torch.device("cpu"))
        y = torch.randn(5, 5, 16)
        residual = torch.randn_like(y)
        expected = residual.clone()
        attention(
            y,
            grid,
            attn_fn=pivotal_attention_chunk,
            chunk_size=None,
            online_qkv=False,
            out=expected,
        )
        for online in (False, True):
            actual = residual.clone()
            attention(
                y,
                grid,
                attn_fn=pivotal_attention_chunk,
                chunk_size=2,
                online_qkv=online,
                out=actual,
            )
            torch.testing.assert_close(actual, expected)


def test_diffusion_masks_and_noise_draws_with_self_conditioning():
    target = Complex([Protein("AG"), RNA("C")])
    features = prepare_features(
        target,
        alignments=load_alignments(target),
        compress_target=None,
        device=torch.device("cpu"),
        smiles_rng=random.Random(7),
        mesh=None,
    )
    features["achiral_mask"][0] = 1
    options = InferenceOptions(step_stride=7500, self_cond_iters=2, chunk_size=2, online_qkv=True)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(9)
        model = OC2Denoiser(c_z=64, num_blocks=2, msa_blocks=1).eval()
        torch.default_generator.manual_seed(7)
        geometry = sample_geometry(model, features, spread=30, options=options)

        # Initial noise plus one draw per transition (10000 -> 2500 -> 0).
        expected_rng = torch.Generator().manual_seed(7)
        for _ in range(3):
            torch.randn(3, 3, GEOM_DIM, generator=expected_rng)
        assert torch.equal(torch.get_rng_state(), expected_rng.get_state())

    assert geometry.shape == (3, 3, GEOM_DIM)
    assert geometry.dtype == torch.float32
    assert not geometry.requires_grad
    slots = geometry.view(3, 3, NUM_SLOTS, 4)
    assert torch.isfinite(slots).all()
    assert slots[0, ..., :3].count_nonzero() == 0
    assert slots[0, ..., 3].count_nonzero() > 0
    assert slots[:, features["sparse_exists"] == 0].count_nonzero() == 0


def test_nonfinite_unused_channels_do_not_corrupt_later_diffusion_steps():
    target = Complex([Protein("AG"), RNA("C")])
    features = prepare_features(
        target,
        alignments=load_alignments(target),
        compress_target=None,
        device=torch.device("cpu"),
        smiles_rng=random.Random(7),
        mesh=None,
    )
    features["achiral_mask"][0] = 1
    unused = int((features["sparse_exists"][1] == 0).nonzero()[0].item())
    used = int((features["sparse_exists"][1] != 0).nonzero()[0].item())
    options = InferenceOptions(step_stride=10000, self_cond_iters=2)
    calls = 0

    def inject(_model, _inputs, output):
        nonlocal calls
        calls += 1
        if calls == options.self_cond_iters:
            slots = output.view(3, 3, NUM_SLOTS, 4)
            slots[1, 1, unused, 0] = torch.nan
            slots[1, 1, unused, 3] = -torch.inf
            slots[0, 1, used, 1] = torch.inf

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(9)
        model = OC2Denoiser(c_z=64, num_blocks=2, msa_blocks=1).eval()
        torch.default_generator.manual_seed(7)
        baseline = sample_geometry(model, features, spread=30, options=options)
        torch.default_generator.manual_seed(7)
        with model.register_forward_hook(inject):
            result = sample_geometry(model, features, spread=30, options=options)
    assert calls == 2 * options.self_cond_iters
    assert torch.equal(result, baseline)

    # Occupied distances (even on achiral rows) and oriented coordinates
    # must still reach the solver's non-finite input check.
    slots = result.view(3, 3, NUM_SLOTS, 4)
    slots[0, 1, used, 3] = torch.nan
    slots[1, 1, used, 0] = torch.inf
    _mask_geometry_(result, features)
    assert torch.isnan(slots[0, 1, used, 3])
    assert torch.isinf(slots[1, 1, used, 0])
