"""Local search boundaries that can be tested without an installed HMMER binary."""

import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from opencomplex2 import _hmmer


def test_protein_fragments_are_joined_before_sampling(tmp_path):
    path = tmp_path / "hits.sto"
    path.write_text(
        "# STOCKHOLM 1.0\n"
        "query A-C\nfirst ATC\nsecond A.-\nthird A.C\n#=GC RF x.x\n\n"
        "query DE\nfirst D-\nsecond -E\nthird DE\n#=GC RF xx\n//\n"
    )
    expected = [("first", "AtCD-"), ("second", "A--E"), ("third", "ACDE")]
    assert _hmmer._parse_stockholm(path, "ACDE", random.Random(3), 9, is_rna=False) == expected
    selected = sorted(random.Random(3).sample(range(3), 2))
    assert _hmmer._parse_stockholm(path, "ACDE", random.Random(3), 2, is_rna=False) == [
        expected[i] for i in selected
    ]


def test_rna_uses_all_reference_fragments_and_pads_local_hits(tmp_path):
    path = tmp_path / "hits.sto"
    path.write_text(
        "# STOCKHOLM 1.0\n"
        "first ACa\nsecond AC.\n#=GC RF xx.\n\n"
        "first GU\nsecond G-\n#=GC RF xx\n//\n"
    )
    assert _hmmer._parse_stockholm(path, "UACGUA", random.Random(0), 10, is_rna=True) == [
        ("first", "-ACaGU-"),
        ("second", "-ACG--"),
    ]


def test_jackhmmer_renumbers_all_rows_for_duplicate_target_ids(tmp_path):
    path = tmp_path / "hits.sto"
    path.write_text("# STOCKHOLM 1.0\n0|query A-C\n1|hit/1-2 A-C\n2|hit/1-2 A*C\n#=GC RF x.x\n//\n")
    assert _hmmer._parse_stockholm(path, "AC", random.Random(3), 10, is_rna=False) == [
        ("1|hit/1-2", "AC"),
        ("2|hit/1-2", "AC"),
    ]


@pytest.mark.parametrize(
    ("rna", "text"),
    [(False, "# STOCKHOLM 1.0\nquery AC\n//\n"), (True, "")],
)
def test_valid_no_hit_results(tmp_path, rna, text):
    path = tmp_path / "hits.sto"
    path.write_text(text)
    assert _hmmer._parse_stockholm(path, "AC", random.Random(0), 1, is_rna=rna) == []


@pytest.mark.parametrize(
    ("rna", "text", "message"),
    [
        (False, "", "header"),
        (False, "unrecognized output\n", "header"),
        (False, "# STOCKHOLM 1.0\nquery AC\n", "Truncated"),
        (False, "# STOCKHOLM 1.0\nquery AA\n//\n", "query"),
        (False, "# STOCKHOLM 1.0\nquery AC\nhit A?\n//\n", "line 3"),
        (False, "# STOCKHOLM 1.0\nquery AC\nhit A*\n//\n", "stop symbol"),
        (False, "# STOCKHOLM 1.0\nquery AC\nok AC\nbad A\n//\n", "hit length"),
        (False, "# STOCKHOLM 1.0\nquery AC\n//\nhit AC\n", "terminator"),
        (True, "# STOCKHOLM 1.0\n//\n", "hit rows"),
        (True, "# STOCKHOLM 1.0\nhit AC\n//\n", "RF"),
        (True, "# STOCKHOLM 1.0\nhit AC\n#=GC RF x\n//\n", "hit length"),
        (True, "# STOCKHOLM 1.0\nhit ACG\n#=GC RF xxx\n//\n", "match width"),
    ],
)
def test_invalid_output_cannot_be_cached_as_zero_hits(tmp_path, rna, text, message):
    path = tmp_path / "hits.sto"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        _hmmer._parse_stockholm(path, "AC", random.Random(1), 1, is_rna=rna)


@pytest.mark.parametrize(
    ("status", "stdout", "stderr", "message"),
    [
        (0, "", "", "no alignment file"),
        (1, "invalid option", "", "invalid option"),
        (2, "", "could not read", "could not read"),
        (3, "", "", "exit code 3"),
    ],
)
def test_failed_search_and_missing_output_are_errors(monkeypatch, status, stdout, stderr, message):
    def run(command, **kwargs):
        assert Path(command[-1]).is_absolute()
        assert Path(command[-2]).read_text() == ">query\nAC\n"
        return subprocess.CompletedProcess(command, status, stdout, stderr)

    monkeypatch.setattr(_hmmer, "_resolve_hmmer_binary", lambda name: name)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match=message):
        _hmmer._run_hmmer_search("AC", "rf95", Path("-db.fasta"), is_rna=True, cpus=1, max_hits=1)


def test_path_override_takes_precedence_over_installed_program(tmp_path, monkeypatch):
    wrapper = tmp_path / "jackhmmer"
    wrapper.write_text("#!/bin/sh\n# Replaces 'from hmmer import jackhmmer_entry'\necho custom\n")
    wrapper.chmod(0o755)
    installed = tmp_path / "bin" / "jackhmmer"
    installed.parent.mkdir()
    installed.write_text("#!/bin/sh\necho installed\n")
    installed.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(installed.parent / "python"))
    bundled = tmp_path / "bundled"
    monkeypatch.setitem(sys.modules, "hmmer", SimpleNamespace(jackhmmer=bundled, path=str))

    monkeypatch.setenv("PATH", str(tmp_path))
    program = _hmmer._resolve_hmmer_binary("jackhmmer")
    assert subprocess.check_output([program], text=True).strip() == "custom"

    wrapper.unlink()
    program = _hmmer._resolve_hmmer_binary("jackhmmer")
    assert subprocess.check_output([program], text=True).strip() == "installed"

    installed.unlink()
    assert _hmmer._resolve_hmmer_binary("jackhmmer") == str(bundled)


def test_missing_binary_has_remedy(monkeypatch):
    monkeypatch.setattr(_hmmer.shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "hmmer", None)
    with pytest.raises(FileNotFoundError, match="nhmmer.*PATH"):
        _hmmer._resolve_hmmer_binary("nhmmer")
