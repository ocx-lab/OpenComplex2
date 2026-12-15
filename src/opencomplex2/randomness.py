"""Isolate feature and noise streams for each sample."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def _mix32(value: int) -> int:
    """Permute a 32-bit word using the reversible MurmurHash3 finalizer."""
    value = ((value ^ (value >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    value = ((value ^ (value >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return value ^ (value >> 16)


def _cpu_seed(seed: int, index: int, rank: int, world_size: int) -> int:
    """Assign seeds with distinct low 32 bits to all (sample, rank) pairs in a request."""
    if not 0 <= rank < world_size or not 0 <= index < 2**32 // world_size:
        raise ValueError("CPU sample and rank must fit the 32-bit seed space")
    if index == 0:
        return seed + rank

    # Mix the rank *before* permuting. Adding it afterwards can reuse another
    # sample's noise on a different rank. The serial permutation stays unchanged.
    slot = index * world_size + rank
    key = _mix32(seed) ^ seed
    while True:
        candidate = _mix32(slot ^ seed) ^ key
        # Index zero reserves seed + rank (including wraparound). Follow the
        # permutation through reserved slots to keep the remaining map bijective.
        slot = (candidate - seed) & 0xFFFFFFFF
        if slot >= world_size:
            return candidate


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
    *,
    world_size: int,
) -> Iterator[random.Random]:
    """Share feature choices across ranks and seed each noise tile directly."""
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
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed((sample_seed + rank) % 2**64)
        else:
            torch.default_generator.manual_seed(_cpu_seed(seed, index, rank, world_size))
        yield random.Random(sample_seed)
