"""Run local HMMER tools and convert one Stockholm alignment to unpaired A3M hits."""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def _resolve_hmmer_binary(program: str) -> str:
    """Prefer a native executable on PATH, then look in the active Python installation."""
    found = shutil.which(program) or shutil.which(program, path=str(Path(sys.executable).parent))
    if found:
        # The pip entry point extracts a fresh temporary binary on every invocation.
        try:
            with open(found, "rb") as stream:
                if b"from hmmer import" not in stream.read(256):
                    return found
        except OSError:
            return found  # Execute-only files are valid, too.

    try:
        import hmmer
    except ImportError:
        hmmer = None
    if hmmer is not None:
        directory = getattr(hmmer, "BIN_DIR", None)
        if directory and (binary := shutil.which(program, path=directory)):
            return binary
        if hasattr(hmmer, "path") and hasattr(hmmer, program):
            return str(hmmer.path(getattr(hmmer, program)))
    if found:
        return found
    raise FileNotFoundError(
        f"HMMER executable {program!r} not found. Install the 'hmmer' package or add HMMER to PATH."
    )


def _stockholm_fragments(path: Path) -> Iterator[tuple[str, str]]:
    """Yield aligned row fragments and RF annotations from a single HMMER result."""
    with path.open(encoding="utf-8", errors="replace") as stream:
        if next(stream, "").split() != ["#", "STOCKHOLM", "1.0"]:
            raise ValueError("Missing Stockholm header")
        for number, line in enumerate(stream, start=2):
            line = line.strip()
            if not line:
                continue
            if line == "//":
                if any(rest.strip() for rest in stream):
                    raise ValueError("Unexpected data after Stockholm terminator")
                return
            if line.startswith("#"):
                parts = line.split(maxsplit=2)
                if parts[:2] != ["#=GC", "RF"]:
                    continue
                fields = ["#=GC RF", *parts[2:]]
            else:
                fields = line.split()
            if len(fields) != 2 or not re.fullmatch(r"[A-Za-z.*-]+", fields[1]):
                raise ValueError(f"Invalid Stockholm row at line {number}")
            yield fields[0], fields[1]
    raise ValueError("Truncated Stockholm alignment (missing //)")


def _to_a3m(aligned: str, reference: str) -> str:
    """Keep reference columns and lowercase insertions between them."""
    chars = []
    for ref, hit in zip(reference, aligned, strict=True):
        if ref.isalpha():
            if hit == "*":
                raise ValueError("A3M cannot represent a stop symbol at a reference position")
            chars.append("-" if hit in ".-" else hit.upper())
        elif hit.isalpha():
            chars.append(hit.lower())
    return "".join(chars)


def _pad_rna_hits(query: str, hits: list[tuple[str, str]], width: int) -> list[tuple[str, str]]:
    """Place nhmmer's local alignment at the offset with the most query matches."""
    if width == len(query):
        return hits
    query_bytes = np.frombuffer(query.encode("ascii"), dtype=np.uint8)
    aligned = b"".join(re.sub("[a-z]", "", seq).encode("ascii") for _, seq in hits)
    rows = np.frombuffer(aligned, dtype=np.uint8).reshape(len(hits), width)
    extra = len(query) - width
    offset = max(
        range(extra + 1),
        key=lambda i: int(np.count_nonzero(rows == query_bytes[i : i + width])),
    )
    left, right = "-" * offset, "-" * (extra - offset)
    return [(name, left + seq + right) for name, seq in hits]


def _parse_stockholm(
    path: Path, query: str, rng: random.Random, max_hits: int, *, is_rna: bool
) -> list[tuple[str, str]]:
    """Sample complete hit names, preserving input order across interleaved blocks."""
    # Only nhmmer produces an empty file for a successful search with no hits.
    if is_rna and path.stat().st_size == 0:
        return []

    widths: dict[str, int] = {}
    query_parts, rf_parts = [], []
    for name, fragment in _stockholm_fragments(path):
        # HMMER prefixes every row with its index when the database has duplicate IDs.
        if name == "query" or re.fullmatch(r"\d+\|query", name):
            query_parts.append(fragment)
        elif name == "#=GC RF":
            rf_parts.append(fragment)
        else:
            widths[name] = widths.get(name, 0) + len(fragment)

    query_row = "".join(query_parts)
    rf = "".join(rf_parts)
    if is_rna:
        if not widths or not rf:
            raise ValueError("Expected hit rows and an RF annotation in nhmmer output")
        reference = rf
    else:
        if query_row.replace("-", "").replace(".", "").upper() != query:
            raise ValueError("Missing or mismatched query in jackhmmer output")
        if rf and len(rf) != len(query_row):
            raise ValueError("Stockholm RF length differs from query row length")
        reference = query_row

    width = sum(char.isalpha() for char in reference)
    if not 0 < width <= len(query):
        raise ValueError(f"Invalid Stockholm match width {width} for query length {len(query)}")
    if any(length != len(reference) for length in widths.values()):
        raise ValueError("Stockholm hit length differs from reference length")
    if not widths:
        return []

    # A database can yield many more hits than the cap. Retain only sampled sequences.
    indices = set(rng.sample(range(len(widths)), min(max_hits, len(widths))))
    selected: dict[str, list[str]] = {name: [] for i, name in enumerate(widths) if i in indices}
    for name, fragment in _stockholm_fragments(path):
        if name in selected:
            selected[name].append(fragment)
    hits = [(name, _to_a3m("".join(parts), reference)) for name, parts in selected.items()]
    return _pad_rna_hits(query, hits, width) if is_rna else hits


def _run_hmmer_search(
    query: str,
    db_name: str,
    db_path: Path,
    *,
    is_rna: bool,
    cpus: int,
    max_hits: int,
) -> list[tuple[str, str]]:
    """Search one FASTA database and return ordered (hit identifier, A3M row) pairs."""
    seq_hash = hashlib.md5(query.encode("ascii"), usedforsecurity=False).hexdigest()
    db_hash = hashlib.md5(f"{seq_hash}/{db_name}".encode("ascii"), usedforsecurity=False)
    rng = random.Random(int(db_hash.hexdigest()[-4:], 16) % 9973)
    # HMMER treats zero as a request for a non-reproducible seed.
    seed = rng.randint(1, 72)

    if is_rna:
        program = "nhmmer"
        f3 = "0.00005" if len(query) >= 50 else "0.02"
        flags = ["-E", "0.001", "--incE", "0.001", "--rna", "--watson", "--F3", f3]
    else:
        program = "jackhmmer"
        flags = ["-N", "1", "-E", "0.0001", "--incE", "0.0001"]
        flags.extend(["--F1", "0.0005", "--F2", "0.00005", "--F3", "0.0000005"])

    binary = _resolve_hmmer_binary(program)
    with tempfile.TemporaryDirectory(prefix="oc2_hmmer_") as tmpdir:
        fasta = Path(tmpdir) / "query.fasta"
        stockholm = Path(tmpdir) / "hits.sto"
        fasta.write_text(f">query\n{query}\n", encoding="ascii")
        command = [
            binary,
            *flags,
            "-o",
            os.devnull,
            "--notextw",
            "--seed",
            str(seed),
            "--cpu",
            str(cpus),
            "-A",
            str(stockholm),
            str(fasta),
            str(db_path.absolute()),
        ]
        proc = subprocess.run(
            command, capture_output=True, text=True, errors="replace", check=False
        )
        if proc.returncode:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"{program} failed on {db_path.name}: {detail}")
        if not stockholm.is_file():
            raise RuntimeError(f"{program} produced no alignment file for {db_path.name}")
        try:
            return _parse_stockholm(stockholm, query, rng, max_hits, is_rna=is_rna)
        except ValueError as exc:
            raise ValueError(f"Invalid {program} output for {db_path.name}: {exc}") from exc
