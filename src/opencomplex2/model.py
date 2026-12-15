"""Load one denoiser and stream independent prediction requests."""

from __future__ import annotations

import os
import pickle
import random
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from .diffusion import sample_geometry
from .features import prepare_features
from .inputs import Complex, Target, freeze_target
from .msa import Alignments, load_alignments
from .network import OC2Denoiser, pivotal_attention_chunk
from .options import (
    DEFAULT_COMPILE,
    DEFAULT_DEVICE,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_SP_SIZE,
    DEFAULT_SPREAD,
    InferenceOptions,
    SamplingPlan,
    Spread,
    parse_spread,
    positive_int,
)
from .parallel import grid_device, setup_grid
from .prediction import Prediction
from .randomness import initialization_draws, preserve_randomness, sample_randomness
from .solver import reconstruct

DEFAULT_CHECKPOINT = Path(__file__).with_name("oc2_params.pt")
_Path = str | os.PathLike[str]


def check_model_inputs(ckpt: _Path, *, device: str, sp_size: int) -> tuple[Path, torch.device]:
    """Check the checkpoint, device and launch size before starting expensive work."""
    positive_int("sp_size", sp_size)
    path = Path(ckpt).absolute()
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {path}. Supply the local oc2_params.pt path "
            "to load_model or --ckpt. See the README for the expected SHA-256."
        )
    backend = grid_device(torch.device(device), sp_size)
    if backend.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device.")
    if backend.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use device='cpu', compile=False or --device cpu --no-compile."
            )
        if backend.index is not None and backend.index >= torch.cuda.device_count():
            raise ValueError(f"Device {backend} is unavailable. Check the visible CUDA devices.")
    return path, backend


def load_model(
    ckpt: _Path = DEFAULT_CHECKPOINT,
    *,
    device: str = DEFAULT_DEVICE,
    compile: bool = DEFAULT_COMPILE,
    sp_size: int = DEFAULT_SP_SIZE,
) -> Model:
    """Load a local OC2 state dict once, preserving its parameter dtypes.

    Use torchrun with sp_size ** 2 processes for a square sequence grid.
    With no path, look for oc2_params.pt beside this module. No files are downloaded.
    """
    if not isinstance(compile, bool):
        raise TypeError("compile must be a boolean.")
    path, backend = check_model_inputs(ckpt, device=device, sp_size=sp_size)
    if backend.type == "cuda" and backend.index is None:
        backend = torch.device("cuda", torch.cuda.current_device())
    mesh = setup_grid(backend, sp_size)

    with preserve_randomness(backend), torch.inference_mode(False):
        # assign=True replaces every meta tensor without allocating a second full model.
        with torch.device("meta"):
            network = OC2Denoiser()
        try:
            weights = torch.load(path, map_location=backend, weights_only=True)
        except (pickle.UnpicklingError, EOFError) as exc:
            raise ValueError(
                f"Cannot read OC2 weights at {path}. Check the file and its SHA-256."
            ) from exc
        network.load_state_dict(weights, strict=True, assign=True)
        network.eval()
        if compile:
            network.attn_fn = torch.compile(pivotal_attention_chunk, fullgraph=True)
    return Model(network, backend, compile, sp_size, mesh)


class Model:
    """Reusable predictor for sequential calls. Create it with load_model.

    In a distributed job, every rank advances the same iterator. Rank zero
    receives predictions and the other ranks receive None.
    """

    def __init__(
        self,
        network: OC2Denoiser,
        device: torch.device,
        compiled: bool,
        sp_size: int,
        mesh: DeviceMesh | None,
    ) -> None:
        self._network = network
        self._draws = initialization_draws(network)
        self._device = device
        self._compiled = compiled
        self._sp_size = sp_size
        self._mesh = mesh
        self._rank = dist.get_rank() if mesh is not None else 0

    @property
    def is_master(self) -> bool:
        """True in a single process or on rank zero of the parallel grid."""
        return self._rank == 0

    def predict(
        self,
        target: Target,
        *,
        seed: int = DEFAULT_SEED,
        sample_index: int = 0,
        spread: Spread = DEFAULT_SPREAD,
        options: InferenceOptions | None = None,
    ) -> Prediction | None:
        """Compute one zero-based sample without generating earlier samples.

        Use the same seed, spread and options as the original sample request.
        The default selects its first structure. Distributed workers return None.
        """
        if type(sample_index) is not int:
            raise TypeError("sample_index must be an integer.")
        if sample_index < 0:
            raise ValueError("sample_index must be zero or greater.")
        indices = range(sample_index, sample_index + 1)
        return next(self._request(target, indices, seed, spread, options))

    def sample(
        self,
        target: Target,
        *,
        num_samples: int = DEFAULT_SAMPLES,
        seed: int = DEFAULT_SEED,
        spread: Spread = DEFAULT_SPREAD,
        options: InferenceOptions | None = None,
    ) -> Iterator[Prediction | None]:
        """Yield one structure at a time, cycling spread codes from index zero.

        Paths and settings are fixed now. A3Ms are read on the first iteration.
        The sample at each index is independent of the total count and other calls.
        Advance all ranks together. Only rank zero receives predictions.
        """
        positive_int("num_samples", num_samples)
        return self._request(target, range(num_samples), seed, spread, options)

    def _request(
        self,
        target: Target,
        indices: range,
        seed: int,
        spread: Spread,
        options: InferenceOptions | None,
    ) -> Iterator[Prediction | None]:
        # Separate eager validation from the lazy generator below.
        assembly = freeze_target(target)
        plan = SamplingPlan(
            indices, seed, parse_spread(spread), InferenceOptions() if options is None else options
        )
        return self._samples(assembly, plan)

    def _samples(self, target: Complex, plan: SamplingPlan) -> Iterator[Prediction | None]:
        alignments = load_alignments(target)
        for index in plan.indices:
            # Exit all temporary contexts before handing the result to user code.
            with (
                sample_randomness(
                    plan.seed, index, self._rank, self._device, self._draws
                ) as ligand_rng,
                torch.inference_mode(False),
                torch.autocast(self._device.type, enabled=False),
            ):
                result = self._compute(target, alignments, plan, index, ligand_rng)
            yield result
            del result

    def _compute(
        self,
        target: Complex,
        alignments: Alignments,
        plan: SamplingPlan,
        index: int,
        ligand_rng: random.Random,
    ) -> Prediction | None:
        """Keep all sample-level tensors inside this call, outside the suspended iterator."""
        spread = plan.spread_at(index)
        stage = "feature preparation"
        try:
            features = prepare_features(
                target,
                alignments=alignments,
                compress_target=plan.options.compress_target,
                device=self._device,
                smiles_rng=ligand_rng,
                mesh=self._mesh,
            )
            stage = "diffusion"
            with _compilation_limits(self._compiled):
                geometry = sample_geometry(
                    self._network, features, spread=spread, options=plan.options
                )
            stage = "reconstruction"
            return reconstruct(
                geometry,
                features,
                request_seed=plan.seed,
                sample_index=index,
                sp_size=self._sp_size,
                spread=spread,
            )
        except (ValueError, TypeError, ImportError, torch.OutOfMemoryError) as exc:
            raise type(exc)(f"Sample {index} failed during {stage}: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Sample {index} failed during {stage}: {exc}") from exc


def _compilation_limits(compiled: bool):
    if not compiled:
        return nullcontext()
    # Different tile sizes can trigger recompilation. Keep this change local to diffusion.
    config = torch._dynamo.config
    return config.patch(cache_size_limit=max(config.cache_size_limit, 64))
