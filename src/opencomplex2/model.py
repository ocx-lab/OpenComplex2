"""Load one denoiser and stream independent prediction requests."""

from __future__ import annotations

import os
import pickle
import random
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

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
    cpu_sample_limit,
    default_checkpoint,
    parse_spread,
    validate_integer,
    validate_positive_int,
)
from .parallel import grid_device, setup_grid
from .prediction import Prediction
from .randomness import preserve_randomness, sample_randomness
from .solver import reconstruct

__all__ = ["Model", "load_model"]
_Path = str | os.PathLike[str]


def check_model_inputs(ckpt: _Path, *, device: str, sp_size: int) -> tuple[Path, torch.device]:
    """Check the checkpoint, device and launch size before starting expensive work."""
    validate_positive_int("sp_size", sp_size)
    path = Path(ckpt).absolute()
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {path}. Supply the local oc2_params.pt path "
            "to load_model or --ckpt. See the README for the expected SHA-256"
        )
    backend = grid_device(torch.device(device), sp_size)
    if backend.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device")
    if backend.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use device='cpu', compile=False or --device cpu --no-compile"
            )
        if backend.index is not None and backend.index >= torch.cuda.device_count():
            raise ValueError(f"Device {backend} is unavailable. Check the visible CUDA devices")
    else:
        # torch.load accepts "cpu" as a storage location, but rejects "cpu:0".
        backend = torch.device("cpu")
    return path, backend


def load_model(
    ckpt: _Path | None = None,
    *,
    device: str = DEFAULT_DEVICE,
    compile: bool = DEFAULT_COMPILE,
    sp_size: int = DEFAULT_SP_SIZE,
) -> Model:
    """Load a local OC2 state dict once, preserving its parameter dtypes.

    Parameters
    ----------
    ckpt : str or path-like
        Local weights. Defaults to `OC2_CHECKPOINT`, then `oc2_params.pt` in the package.
    device : str
        PyTorch device, such as `"cuda"`, `"cuda:0"` or `"cpu"`.
    compile : bool
        Compile pivotal attention with PyTorch on first use.
    sp_size : int
        Width of the sequence-parallel grid. Launch `sp_size ** 2` processes
        with torchrun for widths greater than one.

    Returns
    -------
    Model
        A predictor that reuses the loaded weights across sequential requests.
    """
    if not isinstance(compile, bool):
        raise TypeError("compile must be a boolean")
    path, backend = check_model_inputs(
        default_checkpoint() if ckpt is None else ckpt, device=device, sp_size=sp_size
    )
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
                f"Cannot read OC2 weights at {path}. Check the file and its SHA-256"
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
        self._device = device
        self._compiled = compiled
        self._sp_size = sp_size
        self._mesh = mesh
        self._rank = dist.get_rank() if mesh is not None else 0

    @property
    def sp_size(self) -> int:
        """Width of the sequence-parallel process grid, or one for local inference."""
        return self._sp_size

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

        Parameters
        ----------
        target : Target
            One chain or an ordered `Complex`.
        seed : int
            Original request seed in [0, 2**32).
        sample_index : int
            Zero-based index. On CPU, use an index below `2**32 // sp_size**2`.
        spread : str, int or sequence
            Original preset, code or cycle. The index selects the active code.
        options : InferenceOptions, optional
            Denoising, compression and memory settings for this request.

        Returns
        -------
        Prediction or None
            The requested structure on rank zero. Other ranks return `None`.
        """
        validate_integer("sample_index", sample_index)
        if sample_index < 0:
            raise ValueError("sample_index must be zero or greater")
        if self._device.type == "cpu" and sample_index >= cpu_sample_limit(self._sp_size):
            raise ValueError(
                f"CPU sample_index must be less than {cpu_sample_limit(self._sp_size)}"
            )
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

        Paths and settings are fixed at call time. A3Ms are read on first iteration.

        Parameters
        ----------
        target : Target
            One chain or an ordered `Complex`.
        num_samples : int
            Positive sample count, at most `2**32 // sp_size**2` on CPU.
            Earlier samples stay unchanged.
        seed : int
            Request seed in [0, 2**32), shared by all ranks.
        spread : str, int or sequence
            Preset, code or ordered cycle. For example, `"idp"` cycles through 37, 41, 45.
        options : InferenceOptions, optional
            Denoising, compression and memory settings shared by the samples.

        Yields
        ------
        Prediction or None
            One structure per index on rank zero. Advance all ranks together,
            including workers that receive `None`.
        """
        validate_positive_int("num_samples", num_samples)
        if self._device.type == "cpu" and num_samples > cpu_sample_limit(self._sp_size):
            raise ValueError(f"CPU num_samples must be at most {cpu_sample_limit(self._sp_size)}")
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
                    plan.seed,
                    index,
                    self._rank,
                    self._device,
                    world_size=self._sp_size**2,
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
                sampling_options=plan.options,
            )
        except Exception as exc:
            context = f"Sample {index} failed during {stage}"
            if type(exc) in (ValueError, TypeError, RuntimeError, torch.OutOfMemoryError):
                raise type(exc)(f"{context}: {exc}") from exc
            if isinstance(exc, (OSError, ImportError, ValueError, TypeError, RuntimeError)):
                # Reconstructing subclasses can lose filenames, codec offsets or import paths.
                if add_note := getattr(exc, "add_note", None):
                    add_note(context)
                raise
            raise RuntimeError(f"{context}: {exc}") from exc


def _compilation_limits(compiled: bool) -> AbstractContextManager[Any]:
    if not compiled:
        return nullcontext()
    from torch._dynamo import config

    # Different tile sizes can trigger recompilation. Keep this change local to diffusion.
    limit = max(config.cache_size_limit, 64)
    # The PyTorch 2.6 Linux CPU wheel omits the stub for the dynamically installed patch method.
    return config.patch(cache_size_limit=limit)  # pyright: ignore[reportAttributeAccessIssue]
