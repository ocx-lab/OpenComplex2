"""The oc2 command translates flags to the same ordered inputs used by Python."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch.distributed as dist

from .inputs import DNA, RNA, Complex, Ligand, Protein, load_chains
from .model import DEFAULT_CHECKPOINT, check_model_inputs, load_model
from .msa import DEFAULT_CACHE_SUBDIR, MSASearch
from .options import (
    DEFAULT_COMPILE,
    DEFAULT_DEVICE,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_SP_SIZE,
    DEFAULT_SPREAD,
    DEFAULT_SYMMETRY,
    SPREAD_PRESETS,
    InferenceOptions,
    parse_spread,
    positive_int,
    validate_seed,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oc2",
        description="Sample OpenComplex2 structures from local weights and optional A3Ms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inputs = parser.add_argument_group(
        "chains in input order",
        "Append repeatable flags after JSON chains, in the order listed here.",
    )
    inputs.add_argument(
        "--input-json", type=Path, help="JSON array of chain objects with type and seq."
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
            help=f"{label} with optional unpaired alignment.",
        )
    inputs.add_argument("--dna", action="append", default=[], metavar="SEQ", help="DNA sequence.")
    inputs.add_argument(
        "--smiles", action="append", default=[], help="Ligand SMILES, requires RDKit."
    )
    inputs.add_argument(
        "--paired-a3m", type=Path, help="Paired alignment over protein and RNA entities."
    )
    inputs.add_argument(
        "--sym", type=int, default=DEFAULT_SYMMETRY, help="Global symmetry multiplier from 1 to 60."
    )

    msa = parser.add_argument_group("local MSA search")
    msa.add_argument(
        "--msa-enabled",
        action="store_true",
        help="Run local HMMER search for missing alignments. Requires --msa-path.",
    )
    msa.add_argument(
        "--msa-path",
        type=Path,
        help=f"Local FASTA directory. Default cache under <msa-path>/{DEFAULT_CACHE_SUBDIR}.",
    )
    msa.add_argument(
        "--msa-cache-dir",
        type=Path,
        help="Reuse an A3M cache offline, or override the search cache directory.",
    )
    msa.add_argument(
        "--msa-pair",
        action="store_true",
        help=(
            "Resolve species-paired hits with --msa-enabled or --msa-cache-dir. "
            "Building a new pairing requires your own taxonomy files."
        ),
    )

    sampling = parser.add_argument_group("sampling")
    defaults = InferenceOptions()
    sampling.add_argument(
        "--num-samples", type=int, default=DEFAULT_SAMPLES, help="Number of structures."
    )
    sampling.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Seed for the entire request."
    )
    sampling.add_argument(
        "--spread",
        default=DEFAULT_SPREAD,
        help=f"Cycle presets or codes separated by commas. Presets include {', '.join(SPREAD_PRESETS)}.",
    )
    sampling.add_argument(
        "--step-stride",
        type=int,
        default=defaults.step_stride,
        help="Stride across 10,000 diffusion steps.",
    )
    sampling.add_argument(
        "--self-cond-iters",
        type=int,
        default=defaults.self_cond_iters,
        help="Self-conditioning passes per noise level.",
    )
    sampling.add_argument(
        "--compress-target",
        type=int,
        default=defaults.compress_target,
        help="Target token count for protein motif compression.",
    )

    runtime = parser.add_argument_group("execution and output")
    runtime.add_argument(
        "--chunk-size",
        type=int,
        default=defaults.chunk_size,
        help="Tile width in tokens. Automatic width 256 above 512 tokens.",
    )
    runtime.add_argument(
        "--online-qkv",
        action="store_true",
        default=defaults.online_qkv,
        help="Compute projections per tile. Requires --chunk-size.",
    )
    runtime.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_COMPILE,
        help="Compile pivotal attention.",
    )
    runtime.add_argument("--device", default=DEFAULT_DEVICE, help="CPU or CUDA device.")
    runtime.add_argument(
        "--sp-size",
        type=int,
        default=DEFAULT_SP_SIZE,
        help="Grid width S. Launch S² processes with torchrun.",
    )
    runtime.add_argument(
        "--ckpt", type=Path, default=DEFAULT_CHECKPOINT, help="Local OC2 checkpoint."
    )
    runtime.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory. Existing mmCIF files are replaced.",
    )
    runtime.add_argument("--prefix", default="sample", help="mmCIF filename prefix without a path.")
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


def _run(args: argparse.Namespace) -> None:
    if Path(args.prefix).name != args.prefix or "\\" in args.prefix:
        raise ValueError("--prefix must be a filename prefix. Use --out-dir for the directory.")
    target = _target(args)
    options = InferenceOptions(
        step_stride=args.step_stride,
        self_cond_iters=args.self_cond_iters,
        compress_target=args.compress_target,
        chunk_size=args.chunk_size,
        online_qkv=args.online_qkv,
    )
    # Reject invalid requests before allocating the model.
    positive_int("num_samples", args.num_samples)
    validate_seed(args.seed)
    parse_spread(args.spread)
    if args.msa_enabled and args.msa_path is None:
        raise ValueError("--msa-enabled requires --msa-path.")
    if args.msa_pair and not (args.msa_enabled or args.msa_cache_dir):
        raise ValueError("--msa-pair requires --msa-enabled or --msa-cache-dir.")
    if args.msa_enabled or args.msa_cache_dir:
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
        index = result.sample_index
        path = result.save_mmcif(args.out_dir / f"{args.prefix}_{index:04d}.cif", overwrite=True)
        metrics = result.metrics
        radius = f" ca_rg={metrics.ca_rg:.2f}A" if metrics.ca_rg is not None else ""
        print(
            f"[{index + 1}/{args.num_samples}] {path} | tokens={result.n_tokens} spread={result.spread} "
            f"loss={metrics.solve_loss:.6f} valid_bonds={metrics.valid_bonds_ratio:.4f} "
            f"sym={metrics.symmetry}{radius}",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Write one mmCIF file per sample on rank zero."""
    parser = _parser()
    args = parser.parse_args(argv)
    initialized = dist.is_initialized()
    try:
        _run(args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"oc2: {exc}\n")
    finally:
        if not initialized and dist.is_initialized():
            dist.destroy_process_group()
