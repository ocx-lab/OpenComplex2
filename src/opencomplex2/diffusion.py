"""Reverse diffusion in pairwise relative geometry space."""

from __future__ import annotations

import torch
from torch import Tensor

from .constants import GEOM_DIM, NUM_SLOTS
from .features import Features
from .network import OC2Denoiser, chunk_slices
from .options import InferenceOptions

_NUM_STEPS = 10_000
_ETA = 1.0


def _sigmoid_alpha_bar() -> Tensor:
    """Tabulate cumulative signal power from clean (1) to pure noise (0)."""
    s = torch.sigmoid(torch.linspace(-8.0, 8.0, _NUM_STEPS + 1, dtype=torch.float64))
    return ((s[-1] - s) / (s[-1] - s[0])).float()


def _mask_geometry_(geometry: Tensor, features: Features) -> Tensor:
    """Zero absent slots and keep only distances for achiral reference tokens."""
    grid = features["grid"]
    slots = geometry.view(grid.block, grid.block, NUM_SLOTS, 4)
    # Multiplication by zero would carry NaN or Inf into the next denoising step.
    # Keep errors visible in every channel the solver actually uses.
    slots.masked_fill_(features["sparse_exists"][None, grid.j, :, None] == 0, 0)
    slots[..., :3].masked_fill_(features["achiral_mask"][grid.i, None, None, None].bool(), 0)
    return geometry


@torch.no_grad()
def sample_geometry(
    model: OC2Denoiser,
    features: Features,
    *,
    spread: int,
    options: InferenceOptions,
) -> Tensor:
    """Denoise a local pair tile and return [row, column, 134 × 4] in float32.

    Each row provides the reference frame for the column token's atom slots.
    The four channels encode relative xyz and distance in the model's scaled
    representation. Self-conditioning feeds back one anchor distance channel
    per pair across both iterations and noise levels.
    """
    grid = features["grid"]
    device, n = features["tau"].device, grid.block
    chunk_size = options.chunk_size
    if chunk_size is None and grid.n > 512:
        chunk_size = 256  # The pivot axis still spans the full sequence.

    alpha_bars = _sigmoid_alpha_bar().to(device)
    # Unpaired attention is local to one alignment group. True means allowed.
    unpaired_bias = (features["unpaired_mask"].float() - 1.0)[..., None] * 1e9
    anchor_index = features["anchor_ch"][None, grid.j, None].expand(n, -1, 1)

    x_t = torch.randn((n, n, GEOM_DIM), device=device, dtype=torch.float32)
    anchor_distances = None
    t = _NUM_STEPS
    while True:
        ab_t = alpha_bars[t]
        time_embedding = model.time_embedding(ab_t)
        raw_x0 = None
        for pass_index in range(options.self_cond_iters):
            z = model.embedder(
                x_t,
                features["tau"],
                features["bonds"],
                features["count"],
                spread,
                model.work_dtype,
                grid,
                chunk_size=chunk_size,
            )
            raw_x0 = model(
                z,
                anchor_distances,
                time_embedding,
                features["msa_paired"],
                features["msa_unpaired"],
                unpaired_bias,
                grid,
                chunk_size=chunk_size,
                online_qkv=options.online_qkv,
            )
            del z
            anchor_distances = torch.gather(raw_x0, -1, anchor_index)
            if pass_index + 1 < options.self_cond_iters:
                raw_x0 = None

        assert raw_x0 is not None
        pred_x0 = _mask_geometry_(raw_x0.float(), features)
        del raw_x0
        if t == 0:
            return pred_x0

        # Sample one noise tile per transition, independent of the row chunk size.
        t = max(0, t - options.step_stride)
        ab_next = alpha_bars[t]
        variance = (1.0 - ab_next) / (1.0 - ab_t) * (1.0 - ab_t / ab_next)
        sigma = _ETA * variance.clamp_min(0.0).sqrt()
        c_eps = (1.0 - ab_next - sigma.square()).clamp_min(0.0).sqrt()
        noise = torch.randn_like(pred_x0)
        for rows in chunk_slices(n, chunk_size):
            pred_eps = (x_t[rows] - ab_t.sqrt() * pred_x0[rows]) / (
                (1.0 - ab_t).clamp_min(0.0).sqrt()
            )
            x_t[rows] = ab_next.sqrt() * pred_x0[rows] + c_eps * pred_eps + sigma * noise[rows]
            del pred_eps
        del pred_x0, noise
