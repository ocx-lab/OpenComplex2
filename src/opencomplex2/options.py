"""Sampling controls shared by the Python and command-line interfaces."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

Spread: TypeAlias = str | int | Sequence[str | int]
DEFAULT_SEED = 42
DEFAULT_SPREAD = "low"
DEFAULT_SAMPLES = 1
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPILE = True
DEFAULT_SP_SIZE = 1
DEFAULT_SYMMETRY = 1

SPREAD_PRESETS = {
    "static": [0],
    "low": [30],
    "low_medium": [32],
    "medium": [34],
    "medium_high": [37],
    "high": [41],
    "very_high": [45],
    "idp": [37, 41, 45],
}
ACTIVE_SPREADS = {c for codes in SPREAD_PRESETS.values() for c in codes}


def validate_seed(seed: int) -> None:
    if type(seed) is not int:
        raise TypeError("seed must be an integer.")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32) for NumPy sampling.")


def positive_int(name: str, value: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True, kw_only=True)
class InferenceOptions:
    """Advanced denoising, compression and memory controls for one request.

    step_stride spans a 10,000-step schedule. Each noise level runs self_cond_iters
    passes. compress_target sets a token budget for eligible protein regions.
    chunk_size counts tokens along each tile axis. Online QKV projects one tile at a time.
    """

    step_stride: int = 500
    self_cond_iters: int = 5
    compress_target: int | None = None
    chunk_size: int | None = None
    online_qkv: bool = False

    def __post_init__(self) -> None:
        positive_int("step_stride", self.step_stride)
        positive_int("self_cond_iters", self.self_cond_iters)
        if self.compress_target is not None:
            positive_int("compress_target", self.compress_target)
        if self.chunk_size is not None:
            positive_int("chunk_size", self.chunk_size)
        if not isinstance(self.online_qkv, bool):
            raise TypeError("online_qkv must be a boolean.")
        if self.online_qkv and self.chunk_size is None:
            raise ValueError("online_qkv=True requires an explicit positive chunk_size.")


def parse_spread(spec: Spread) -> tuple[int, ...]:
    """Expand a spread preset, code, comma-separated string or ordered mixture."""
    if isinstance(spec, (str, int)):
        spec = (spec,)
    if not isinstance(spec, Sequence) or isinstance(spec, (bytes, bytearray)):
        raise TypeError("spread must be a preset, an integer or a sequence of these.")
    if not spec:
        raise ValueError("spread must contain at least one preset or code.")

    codes = []
    for entry in spec:
        if not isinstance(entry, (str, int)) or isinstance(entry, bool):
            raise TypeError("Each spread must be a string or an integer.")
        for part in str(entry).split(","):
            key = part.strip().lower().replace("-", "_").replace(" ", "_")
            if key in SPREAD_PRESETS:
                codes.extend(SPREAD_PRESETS[key])
            elif key.isdigit() and int(key) in ACTIVE_SPREADS:
                codes.append(int(key))
            else:
                raise ValueError(
                    f"Unknown spread {part!r}. Choose from {list(SPREAD_PRESETS)} "
                    f"or {sorted(ACTIVE_SPREADS)}."
                )
    return tuple(codes)


@dataclass(frozen=True)
class SamplingPlan:
    """A fixed choice of sample indices, spread cycle and denoising settings."""

    indices: range
    seed: int
    spreads: tuple[int, ...]
    options: InferenceOptions

    def __post_init__(self) -> None:
        validate_seed(self.seed)
        if not isinstance(self.options, InferenceOptions):
            raise TypeError("options must be an InferenceOptions instance or None.")

    def spread_at(self, index: int) -> int:
        return self.spreads[index % len(self.spreads)]
