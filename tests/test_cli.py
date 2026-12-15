"""Parse real oc2 commands and write mmCIF files without loading trained weights."""

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from shlex import split
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import opencomplex2 as oc2
from opencomplex2 import cli
from opencomplex2._atoms import ChainInfo


@pytest.fixture
def loader(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OC2_CHECKPOINT", raising=False)
    model = Mock(spec=oc2.Model, is_master=True)
    model.sample.return_value = iter(())
    load = Mock(return_value=model)
    monkeypatch.setattr("opencomplex2.model.load_model", load)
    return load


def _prediction(index, spread, radius=None):
    return oc2.Prediction._create(
        sampling_options=oc2.InferenceOptions(),
        request_seed=42,
        sample_index=index,
        sp_size=1,
        spread=spread,
        n_tokens=1,
        metrics=oc2.Metrics(0.125, 0.75, "C", radius),
        atoms=(oc2.Atom("A", 1, "GLY", "CA", "C", False),),
        coordinates=np.array([[index, 0, 0]], dtype=np.float32),
        chains=(ChainInfo(1, "protein", ("GLY",), False),),
    )


def test_checkpoint_environment_and_override(loader, monkeypatch):
    monkeypatch.setenv("OC2_CHECKPOINT", "shared.pt")
    cli.main(["--protein", "G"])
    assert loader.call_args.args[0] == Path("shared.pt")
    cli.main(["--protein", "G", "--ckpt", "explicit.pt"])
    assert loader.call_args.args[0] == Path("explicit.pt")


def test_defaults_and_overwrite(loader, capsys):
    prediction = _prediction(0, 30, radius=1.25)
    loader.return_value.sample.return_value = iter([prediction])
    destination = Path("outputs/sample_0000.cif")
    destination.parent.mkdir()
    destination.write_text("old result")

    cli.main(["--protein", "G"])

    assert loader.call_args.args[0].name == "oc2_params.pt"
    assert loader.call_args.kwargs == {"device": "cuda", "compile": True, "sp_size": 1}
    loader.return_value.sample.assert_called_once_with(
        oc2.Complex([oc2.Protein("G")]),
        num_samples=1,
        seed=42,
        spread="low",
        options=oc2.InferenceOptions(
            step_stride=500,
            self_cond_iters=5,
            compress_target=None,
            chunk_size=None,
            online_qkv=False,
        ),
    )
    assert destination.read_text() == prediction.mmcif
    report = capsys.readouterr().out
    assert str(destination) in report
    assert "n_tokens=1" in report
    assert "solve_loss=0.125000" in report
    assert "valid_bonds_ratio=0.7500" in report
    assert "symmetry=C" in report
    assert "ca_rg=1.25 Å" in report


@pytest.mark.parametrize("prefix", ["../previous", r"..\previous", "absolute"])
def test_prefix_cannot_redirect_output(loader, tmp_path, capsys, prefix):
    destination = tmp_path / "previous_0000.cif"
    destination.write_text("keep")
    if prefix == "absolute":
        prefix = str(tmp_path / "previous")
    loader.return_value.sample.return_value = iter([_prediction(0, 30)])

    with pytest.raises(SystemExit) as error:
        cli.main(["--protein", "G", "--prefix", prefix, "--out-dir", "outputs"])
    assert error.value.code != 0
    assert "--prefix" in capsys.readouterr().err
    assert destination.read_text() == "keep"
    loader.assert_not_called()


def test_json_first_then_flags_grouped_by_chain_type(loader):
    Path("chains.json").write_text(json.dumps([{"type": "rna", "seq": "GC", "copies": 2}]))
    cli.main(
        split(
            "--dna AT --protein CA: --rna U:run:1.a3m --input-json chains.json "
            "--cyclic-protein AGC --smiles CCO --protein GG:run:2.a3m "
            "--paired-a3m paired.a3m --sym 2"
        )
    )
    target = loader.return_value.sample.call_args.args[0]
    assert target == oc2.Complex(
        [
            oc2.RNA("GC", copies=2),
            oc2.Protein("CA"),
            oc2.Protein("GG", a3m="run:2.a3m"),
            oc2.Protein("AGC", cyclic=True),
            oc2.RNA("U", a3m="run:1.a3m"),
            oc2.DNA("AT"),
            oc2.Ligand(smiles="CCO"),
        ],
        paired_a3m=Path("paired.a3m"),
        sym=2,
    )


def test_advanced_options_and_numbered_output(loader, capsys):
    predictions = [_prediction(0, 37), _prediction(1, 41)]
    loader.return_value.sample.return_value = iter(predictions)
    cli.main(
        split(
            "--protein AGC --ckpt model.pt --device cpu --no-compile --sp-size 2 "
            "--seed 9 --spread idp --num-samples 2 --step-stride 200 --self-cond-iters 3 "
            "--chunk-size 4 --online-qkv --compress-target 2 --out-dir run --prefix frame"
        )
    )
    loader.assert_called_once_with(Path("model.pt"), device="cpu", compile=False, sp_size=2)
    loader.return_value.sample.assert_called_once_with(
        oc2.Complex([oc2.Protein("AGC")]),
        num_samples=2,
        seed=9,
        spread="idp",
        options=oc2.InferenceOptions(
            step_stride=200, self_cond_iters=3, chunk_size=4, online_qkv=True, compress_target=2
        ),
    )
    for index, result in enumerate(predictions):
        assert Path(f"run/frame_{index:04d}.cif").read_text() == result.mmcif
    output = capsys.readouterr().out
    assert "spread=37" in output and "spread=41" in output
    assert "ca_rg=" not in output


def test_worker_advances_every_sample_without_output(loader, capsys):
    worker = loader.return_value
    worker.is_master = False
    samples = iter([None, None])
    worker.sample.return_value = samples
    cli.main(split("--protein G --sp-size 2 --num-samples 2"))
    assert list(samples) == []
    assert not Path("outputs").exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("command", "detail"),
    [
        ("", "at least one chain"),
        ("--protein AG --seed -1", "seed"),
        ("--protein AG --num-samples 0", "num_samples"),
        ("--protein AG --device cpu:0 --sp-size 2 --num-samples 1073741825", "num_samples"),
        ("--protein AG --online-qkv", "chunk_size"),
        ("--protein AG --spread unknown", "Unknown spread"),
        ("--input-json missing.json", "missing.json"),
    ],
)
def test_invalid_requests_fail_before_model_loading(loader, capsys, command, detail):
    with pytest.raises(SystemExit) as error:
        cli.main(split(command))
    assert error.value.code != 0
    assert detail in capsys.readouterr().err
    loader.assert_not_called()


def test_empty_checkpoint_reports_path_and_remedy(tmp_path, capsys):
    checkpoint = tmp_path / "empty.pt"
    checkpoint.touch()
    with pytest.raises(SystemExit) as error:
        cli.main(["--protein", "AG", "--device", "cpu", "--ckpt", str(checkpoint)])
    assert error.value.code != 0
    message = capsys.readouterr().err
    assert str(checkpoint) in message and "SHA-256" in message


def test_help_requires_no_model(loader, capsys):
    with pytest.raises(SystemExit) as exit_status:
        cli.main(["--help"])
    assert exit_status.value.code == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith("usage: oc2 [OPTIONS]")
    assert "--paired-a3m" in help_text and "--no-compile" in help_text
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("args", "status"),
    [
        (["--help"], 0),
        (["--version"], 0),
        (["chains.json"], 2),
        (["--protein", "AG", "--seed", "-1"], 1),
        (["--protein", "AG", "--sp-size", "0"], 1),
    ],
)
def test_cli_early_exits_do_not_import_runtime_dependencies(args, status):
    process = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "opencomplex2", *args],
        text=True,
        capture_output=True,
    )
    assert process.returncode == status, process.stderr
    imported = {
        line.rsplit("|", 1)[-1].strip().split(".")[0]
        for line in process.stderr.splitlines()
        if line.startswith("import time:")
    }
    assert "argparse" in imported
    assert imported.isdisjoint({"torch", "scipy", "numpy", "filelock", "hmmer", "rdkit", "lmdb"})
    if status:
        assert "oc2: error:" in process.stderr
    elif "--version" in args:
        assert process.stdout.strip() == f"oc2 {oc2.__version__}"
        try:
            installed = version("opencomplex2")
        except PackageNotFoundError:
            installed = "unknown"
        assert oc2.__version__ == installed


def test_cli_msa_path_and_enabled_flags(loader, tmp_path, monkeypatch):
    run = Mock(return_value=[("hit", "ACD")])
    monkeypatch.setattr("opencomplex2.msa._run_hmmer_search", run)
    seq = "ACD"
    msa_path = tmp_path / "msa_db"
    msa_path.mkdir()
    (msa_path / "sbfd_hits.fasta").write_text(f">HIT1\n{seq}\n")
    Path("weights.pt").touch()
    request = ["--protein", seq, "--device", "cpu", "--ckpt", "weights.pt"]

    cli.main([*request, "--msa-path", str(msa_path)])
    assert loader.return_value.sample.call_args.args[0].chains[0].a3m is None
    run.assert_not_called()

    cli.main([*request, "--msa-enabled", "--msa-path", str(msa_path)])
    target = loader.return_value.sample.call_args.args[0]
    a3m_path = target.chains[0].a3m
    assert a3m_path is not None and Path(a3m_path).is_file()
    assert Path(a3m_path).parent == msa_path / "a3m" / "protein"
    cli.main([*request, "--msa-cache-dir", str(msa_path / "a3m")])
    assert loader.return_value.sample.call_args.args[0] == target
    run.assert_called_once()


def test_cli_msa_enabled_without_path_fails_before_model_loading(loader, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--protein", "AG", "--msa-enabled"])
    assert error.value.code != 0
    assert "--msa-path" in capsys.readouterr().err
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("checkpoint", "device", "width", "detail"),
    [
        ("missing.pt", "cpu", "1", "missing.pt"),
        ("weights.pt", "cpu", "0", "sp_size"),
        ("weights.pt", "cpu", "2", "4 processes"),
        ("weights.pt", "meta", "1", "CPU or CUDA"),
        ("weights.pt", "cuda:1", "1", "cuda:1"),
    ],
)
def test_invalid_runtime_never_starts_search(
    loader, monkeypatch, capsys, checkpoint, device, width, detail
):
    Path("weights.pt").touch()
    Path("sbfd_hits.fasta").touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    run = Mock(return_value=[("hit", "AG")])
    monkeypatch.setattr("opencomplex2.msa._run_hmmer_search", run)
    with pytest.raises(SystemExit) as error:
        cli.main(
            split(
                f"--protein AG --msa-enabled --msa-path . --device {device} "
                f"--ckpt {checkpoint} --sp-size {width}"
            )
        )
    assert error.value.code != 0
    assert detail in capsys.readouterr().err
    run.assert_not_called()
    loader.assert_not_called()
    assert not Path("a3m").exists()


def test_missing_database_precedes_model_loading(loader, capsys):
    Path("weights.pt").touch()
    with pytest.raises(SystemExit):
        cli.main(split("--protein AG --device cpu --ckpt weights.pt --msa-enabled --msa-path ."))
    assert "No protein sequence databases" in capsys.readouterr().err
    loader.assert_not_called()


def test_msa_pair_requires_explicit_resolution(loader, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--protein", "AG", "--msa-pair"])
    assert "--msa-pair requires" in capsys.readouterr().err
    loader.assert_not_called()
