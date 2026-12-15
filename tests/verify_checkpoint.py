"""Opt-in comparison of the installed CLI, sampling iterator and indexed predictions."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import opencomplex2 as oc2


def verify(checkpoint: Path, device: str, output: Path) -> None:
    alignment = Path(__file__).resolve().parents[1] / "examples" / "protein.a3m"
    target = oc2.Protein("ACDEFGHIK", a3m=alignment)
    options = oc2.InferenceOptions(step_stride=10_000, self_cond_iters=1)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "opencomplex2",
            "--device",
            device,
            "--no-compile",
            "--ckpt",
            str(checkpoint),
            "--protein",
            f"{target.sequence}:{alignment}",
            "--step-stride",
            str(options.step_stride),
            "--self-cond-iters",
            str(options.self_cond_iters),
            "--spread",
            "idp",
            "--num-samples",
            "2",
            "--out-dir",
            str(output),
        ],
        check=True,
    )
    model = oc2.load_model(checkpoint, device=device, compile=False)
    samples = list(model.sample(target, num_samples=2, spread="idp", options=options))
    for i in (1, 0):
        direct = model.predict(target, sample_index=i, spread="idp", options=options)
        sample = samples[i]
        if sample is None or direct is None:
            raise RuntimeError(f"Missing prediction at index {i}.")
        if sample.sample_index != i or sample.spread != (37, 41)[i]:
            raise RuntimeError(f"Unexpected sample metadata at index {i}.")
        if sample.atoms != direct.atoms or sample.summary() != direct.summary():
            raise RuntimeError(f"Atom order or diagnostics differ at index {i}.")
        np.testing.assert_array_equal(sample.coordinates, direct.coordinates)
        if sample.mmcif != (output / f"sample_{i:04d}.cif").read_text(encoding="ascii"):
            raise RuntimeError(f"CLI output differs at index {i}.")
        print(f"Exact match at index {i} for {len(sample.atoms)} atoms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        verify(args.checkpoint, args.device, Path(directory))
