"""Isolate each sample and reproduce the initial denoiser RNG consumption."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import torch
from torch import nn


@lru_cache(maxsize=8)
def _after_initialization(seed: int, draws: tuple[tuple[str, int], ...]) -> torch.Tensor:
    """Advance a private CPU generator as if OC2 had just been constructed.

    The original run seeds before constructing the network. Strictly loading the
    checkpoint replaces all parameters, but those initial CPU draws still count.
    Use one scratch buffer and cache only the resulting generator state.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    buffer = torch.empty(
        max((size for _, size in draws), default=0), dtype=torch.float32, device="cpu"
    )
    for distribution, size in draws:
        if distribution == "normal":
            buffer[:size].normal_(generator=rng)
        else:
            # The bounds of Linear's uniform initialization do not affect RNG consumption.
            buffer[:size].uniform_(generator=rng)
    return rng.get_state()


def initialization_draws(model: nn.Module) -> tuple[tuple[str, int], ...]:
    """Only Linear and Embedding consume randomness, in registration order."""
    draws = []
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            draws.append(("uniform", layer.weight.numel()))
            if layer.bias is not None:
                draws.append(("uniform", layer.bias.numel()))
        elif isinstance(layer, nn.Embedding):
            draws.append(("normal", layer.weight.numel()))
    return tuple(draws)


@contextmanager
def preserve_randomness(device: torch.device) -> Iterator[None]:
    """Restore the caller's Python, NumPy, CPU and selected CUDA streams on exit."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@contextmanager
def sample_randomness(
    seed: int,
    index: int,
    rank: int,
    device: torch.device,
    draws: tuple[tuple[str, int], ...],
) -> Iterator[random.Random]:
    """Seed feature choices identically across ranks and noise separately per tile.

    Index zero follows the original command, including CPU parameter initialization.
    Later indices start independent streams, without replaying earlier computations.
    """
    with preserve_randomness(device):
        if index == 0:
            sample_seed = seed
            np.random.seed(seed)
        else:
            # Use both integers as entropy. Adding them would alias (s, i) with (s+1, i-1).
            words = np.random.SeedSequence([seed, index]).generate_state(4)
            sample_seed = int(words[0]) | (int(words[1]) << 32)
            np.random.seed(words)

        random.seed(sample_seed)
        tile_seed = (sample_seed + rank) % 2**64
        if device.type == "cuda":
            # Construction consumed CPU draws only. Diffusion and the solver draw on CUDA.
            with torch.cuda.device(device):
                torch.cuda.manual_seed(tile_seed)
        elif index == 0:
            torch.set_rng_state(_after_initialization(tile_seed, draws))
        else:
            torch.default_generator.manual_seed(tile_seed)
        yield random.Random(sample_seed)
