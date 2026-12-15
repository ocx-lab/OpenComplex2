"""Sample structures with OpenComplex2 and write one mmCIF file per sample."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__
from .inputs import DNA, RNA, Complex, Ligand, Protein, load_chains
from .options import (
    DEFAULT_CACHE_SUBDIR,
    DEFAULT_CHECKPOINT,
    DEFAULT_COMPILE,
    DEFAULT_DEVICE,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_SP_SIZE,
    DEFAULT_SPREAD,
    DEFAULT_SYMMETRY,
    SPREAD_PRESETS,
    InferenceOptions,
    cpu_sample_limit,
    default_checkpoint,
    parse_spread,
    validate_positive_int,
    validate_seed,
)

if TYPE_CHECKING:
    from .prediction import Prediction


def _output_path(directory: Path, prefix: str, index: int) -> Path:
    return directory / f"{prefix}_{index:04d}.cif"


def _parser() -> argparse.ArgumentParser:
    out_dir = Path("outputs")
    prefix = "sample"
    parser = argparse.ArgumentParser(
        prog="oc2",
        usage="%(prog)s [OPTIONS]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Predict structures and sample ensembles with OpenComplex2.\n\n"
            "Example from the repository root\n"
            f"  oc2 --ckpt {DEFAULT_CHECKPOINT.name} --protein ACDEFGHIK:examples/protein.a3m\n"
            f"  Writes {_output_path(out_dir, prefix, 0)} by default. Existing files are replaced."
        ),
    )

    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    inputs = parser.add_argument_group(
        "inputs",
        "Supply at least one chain. Repeatable flags follow JSON in the order shown.",
    )
    inputs.add_argument(
        "--input-json", type=Path, metavar="FILE", help="JSON array of chains with type and seq."
    )
    for name, label in (
        ("protein", "Protein"),
        ("cyclic-protein", "Head-to-tail cyclic protein"),
        ("rna", "RNA"),
    ):
        inputs.add_argument(
            f"--{name}",
            action="append",
            default=[],
            metavar="SEQ[:A3M]",
            help=f"{label} and optional unpaired A3M.",
        )
    inputs.add_argument("--dna", action="append", default=[], metavar="SEQ", help="DNA sequence.")
    inputs.add_argument(
        "--smiles", action="append", default=[], help="Ligand SMILES. Requires RDKit."
    )
    inputs.add_argument(
        "--paired-a3m",
        type=Path,
        metavar="FILE",
        help="Paired alignment of protein and RNA entities.",
    )
    inputs.add_argument(
        "--sym",
        type=int,
        metavar="N",
        default=DEFAULT_SYMMETRY,
        help="Symmetry multiplier from 1 to 60 (default: %(default)s).",
    )

    files = parser.add_argument_group("weights and output")
    files.add_argument(
        "--ckpt",
        type=Path,
        metavar="FILE",
        default=default_checkpoint(),
        help=f"Weights (defaults to OC2_CHECKPOINT, then {DEFAULT_CHECKPOINT.name} in the package).",
    )
    files.add_argument(
        "--out-dir",
        type=Path,
        metavar="DIR",
        default=out_dir,
        help="Write mmCIF files here (default: %(default)s).",
    )
    files.add_argument(
        "--prefix", default=prefix, help="Filename prefix without a path (default: %(default)s)."
    )

    sampling = parser.add_argument_group("sampling")
    defaults = InferenceOptions()
    sampling.add_argument(
        "--num-samples",
        type=int,
        metavar="N",
        default=DEFAULT_SAMPLES,
        help="Number of structures (default: %(default)s).",
    )
    sampling.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Request seed (default: %(default)s)."
    )
    sampling.add_argument(
        "--spread",
        default=DEFAULT_SPREAD,
        metavar="PRESET",
        help=(
            "Cycle through comma-separated presets or codes (default: %(default)s). "
            f"Choose from {', '.join(SPREAD_PRESETS)}."
        ),
    )
    sampling.add_argument(
        "--step-stride",
        type=int,
        metavar="N",
        default=defaults.step_stride,
        help="Stride across 10,000 diffusion steps (default: %(default)s).",
    )
    sampling.add_argument(
        "--self-cond-iters",
        type=int,
        metavar="N",
        default=defaults.self_cond_iters,
        help="Self-conditioning passes per level (default: %(default)s).",
    )
    sampling.add_argument(
        "--compress-target",
        type=int,
        metavar="N",
        default=defaults.compress_target,
        help="Target token count after protein compression.",
    )

    runtime = parser.add_argument_group("execution")
    runtime.add_argument(
        "--device", default=DEFAULT_DEVICE, help="CPU or CUDA device (default: %(default)s)."
    )
    runtime.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_COMPILE,
        help="Compile pivotal attention with PyTorch.",
    )
    runtime.add_argument(
        "--chunk-size",
        type=int,
        metavar="N",
        default=defaults.chunk_size,
        help="Tile width in tokens (dense through 512, then 256).",
    )
    runtime.add_argument(
        "--online-qkv",
        action="store_true",
        default=defaults.online_qkv,
        help="Recompute projections per tile. Requires --chunk-size.",
    )
    runtime.add_argument(
        "--sp-size",
        type=int,
        metavar="S",
        default=DEFAULT_SP_SIZE,
        help="Grid width for S² torchrun processes (default: %(default)s).",
    )

    msa = parser.add_argument_group(
        "optional local MSA search",
        "By default, missing alignments use the query sequence alone.",
    )
    msa.add_argument(
        "--msa-enabled",
        action="store_true",
        help="Search for missing A3Ms with HMMER. Needs --msa-path.",
    )
    msa.add_argument(
        "--msa-path",
        type=Path,
        metavar="DIR",
        help=f"FASTA directory. Default cache in DIR/{DEFAULT_CACHE_SUBDIR}.",
    )
    msa.add_argument(
        "--msa-cache-dir",
        type=Path,
        metavar="DIR",
        help="Read cached A3Ms offline or override the search cache.",
    )
    msa.add_argument(
        "--msa-pair",
        action="store_true",
        help=(
            "Use --msa-enabled or --msa-cache-dir to pair hits by species. "
            "New pairings require your own taxonomy.mdb and taxonomy_all.npz."
        ),
    )
    return parser


def _target(args: argparse.Namespace) -> Complex:
    chains = load_chains(args.input_json) if args.input_json else []
    for entries, cyclic in ((args.protein, False), (args.cyclic_protein, True)):
        for entry in entries:
            sequence, _, path = entry.partition(":")
            chains.append(Protein(sequence, a3m=path or None, cyclic=cyclic))
    for entry in args.rna:
        sequence, _, path = entry.partition(":")
        chains.append(RNA(sequence, a3m=path or None))
    chains.extend(DNA(sequence) for sequence in args.dna)
    chains.extend(Ligand(smiles=value) for value in args.smiles)
    return Complex(chains, paired_a3m=args.paired_a3m, sym=args.sym)


def _report(result: Prediction, path: Path, total: int) -> None:
    progress = f"[{result.sample_index + 1}/{total}]"
    metrics = result.metrics
    radius = f"  ca_rg={metrics.ca_rg:.2f} Å" if metrics.ca_rg is not None else ""
    print(
        f"{progress} {path}  n_tokens={result.n_tokens}  spread={result.spread}\n"
        f"{' ' * len(progress)} solve_loss={metrics.solve_loss:.6f}  "
        f"valid_bonds_ratio={metrics.valid_bonds_ratio:.4f}  "
        f"symmetry={metrics.symmetry}{radius}",
        flush=True,
    )


def _validate_request(args: argparse.Namespace) -> tuple[Complex, InferenceOptions]:
    if Path(args.prefix).name != args.prefix or "\\" in args.prefix:
        raise ValueError("--prefix must be a filename prefix. Use --out-dir for the directory")
    target = _target(args)
    options = InferenceOptions(
        step_stride=args.step_stride,
        self_cond_iters=args.self_cond_iters,
        compress_target=args.compress_target,
        chunk_size=args.chunk_size,
        online_qkv=args.online_qkv,
    )
    # Reject invalid requests before allocating the model.
    validate_positive_int("num_samples", args.num_samples)
    validate_positive_int("sp_size", args.sp_size)
    if args.device.partition(":")[0] == "cpu" and args.num_samples > cpu_sample_limit(args.sp_size):
        raise ValueError(f"CPU num_samples must be at most {cpu_sample_limit(args.sp_size)}")
    validate_seed(args.seed)
    parse_spread(args.spread)
    if args.msa_enabled and args.msa_path is None:
        raise ValueError("--msa-enabled requires --msa-path")
    if args.msa_pair and not (args.msa_enabled or args.msa_cache_dir):
        raise ValueError("--msa-pair requires --msa-enabled or --msa-cache-dir")
    return target, options


def _run(args: argparse.Namespace, target: Complex, options: InferenceOptions) -> None:
    from .model import check_model_inputs, load_model

    if args.msa_enabled or args.msa_cache_dir:
        from .msa import MSASearch

        # Search may launch tools and write files before the process group starts.
        check_model_inputs(args.ckpt, device=args.device, sp_size=args.sp_size)
        search = MSASearch(
            msa_path=args.msa_path if args.msa_enabled else None,
            cache_dir=args.msa_cache_dir,
            pair=args.msa_pair,
        )
        target = search.complete(target)
    model = load_model(args.ckpt, device=args.device, compile=args.compile, sp_size=args.sp_size)
    if model.is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    for result in model.sample(
        target, num_samples=args.num_samples, seed=args.seed, spread=args.spread, options=options
    ):
        if result is None:
            continue
        path = _output_path(args.out_dir, args.prefix, result.sample_index)
        result.save_mmcif(path, overwrite=True)
        _report(result, path, args.num_samples)


def main(argv: Sequence[str] | None = None) -> None:
    """Write one mmCIF file per sample on rank zero."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        target, options = _validate_request(args)

        import torch.distributed as dist

        initialized = dist.is_initialized()
        try:
            _run(args, target, options)
        finally:
            if not initialized and dist.is_initialized():
                dist.destroy_process_group()
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        message = ": ".join([*getattr(exc, "__notes__", ()), str(exc)])
        parser.exit(1, f"{parser.prog}: error: {message}\n")
