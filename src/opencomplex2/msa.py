"""A3M loading, optional local HMMER search, entity columns and per-sample tracks."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import warnings
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import NamedTuple, TypeVar, cast

import numpy as np
from filelock import FileLock

from ._hmmer import _run_hmmer_search
from .chemistry import describe_polymer
from .constants import MAX_MSA_SEQS
from .inputs import DNA, RNA, Chain, Complex, Ligand, Protein, Target, as_complex, expanded_chains
from .options import DEFAULT_CACHE_SUBDIR
from .pairing import paired_hits

__all__ = ["MSASearch"]

_Target = TypeVar("_Target", bound=Target)

_MAX_INSERTIONS = 32
_RNA_LOWERCASE_BIT = 0x20

DEFAULT_PROTEIN_DBS: tuple[str, ...] = ("sbfd_hits", "uniref90_hits", "mgnify_hits")
DEFAULT_RNA_DBS: tuple[str, ...] = ("rf95", "rc95")
DEFAULT_HMMER_CPUS = 8
DEFAULT_MAX_HITS_PER_DB = 9999


def _entity_key(chain: Protein | RNA | DNA) -> tuple[str, str, bool]:
    """Cyclization distinguishes otherwise identical polymer sequences."""
    return chain.kind, chain.sequence, isinstance(chain, Protein) and chain.cyclic


def _write_a3m_atomic(path: Path, query: str, hits: Sequence[tuple[str, str]]) -> None:
    """Write an A3M file atomically so partial searches never corrupt cached files."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(f">query\n{query}\n")
            for name, sequence in hits:
                stream.write(f">{name}\n{sequence}\n")
        _parse_a3m(tmp_path, tmp_path.read_bytes(), len(query))
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _a3m_records(path: Path, raw: bytes) -> Iterator[tuple[str, str]]:
    """Yield one UTF-8 header and wrapped ASCII sequence at a time."""
    header = None
    parts: list[str] = []
    index = -1
    try:
        for line in io.BytesIO(raw.replace(b"\x00", b"\n").replace(b"\r", b"\n")):
            text = line.strip(b" \t\n").decode("utf-8")
            if not text or text.startswith("#"):
                continue
            if text.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = text[1:].strip()
                parts.clear()
                index += 1
            elif header is None:
                raise ValueError(f"A3M {path} expected a header before the first sequence")
            elif re.search(r"[^A-Za-z.-]", text):
                raise ValueError(f"A3M {path} row {index} contains an invalid sequence character")
            else:
                parts.append(text.replace(".", ""))  # Gaps in insertion columns
    except UnicodeDecodeError as exc:
        raise ValueError(f"A3M {path} must contain UTF-8 text") from exc
    if header is not None:
        yield header, "".join(parts)


class MSASearch:
    """Use supplied A3Ms first, then cached files, then optional local searches.

    Parameters
    ----------
    msa_path : str or path-like, optional
        Directory of local FASTA databases for HMMER. If omitted, supply
        `cache_dir`. A cache miss then raises `FileNotFoundError`.
    cache_dir : str or path-like, optional
        Directory for cached alignments. Defaults to `<msa_path>/a3m`.
    pair : bool, optional
        Resolve a missing paired A3M for two or more protein or RNA entities.
        Building a new pairing requires your own `taxonomy.mdb` and
        `taxonomy_all.npz` in `msa_path`.
    """

    def __init__(
        self,
        *,
        msa_path: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        pair: bool = False,
    ) -> None:
        if not isinstance(pair, bool):
            raise TypeError("pair must be a boolean")
        self.pair = pair
        self.msa_path = Path(msa_path) if msa_path is not None else None
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        elif self.msa_path is not None:
            self.cache_dir = self.msa_path / DEFAULT_CACHE_SUBDIR
        else:
            raise ValueError("Provide msa_path, cache_dir, or both")

    def _databases_for(self, kind: str) -> list[tuple[str, Path]]:
        assert self.msa_path is not None
        names = DEFAULT_RNA_DBS if kind == "rna" else DEFAULT_PROTEIN_DBS
        available = [
            (name, self.msa_path / f"{name}.fasta")
            for name in names
            if (self.msa_path / f"{name}.fasta").is_file()
        ]
        if not available:
            expected = ", ".join(f"{name}.fasta" for name in names)
            raise FileNotFoundError(
                f"No {kind} sequence databases found in {self.msa_path} (expected {expected})"
            )
        return available

    def _search_missing(self, kind: str, query: str, path: Path) -> None:
        databases = self._databases_for(kind)
        # All ranks resolve the same paths before joining the process group.
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if path.is_file():
                return
            affinity = getattr(os, "sched_getaffinity", None)
            cores = len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
            cpus = min(cores, DEFAULT_HMMER_CPUS)

            def search(db: tuple[str, Path]) -> list[tuple[str, str]]:
                name, database = db
                return _run_hmmer_search(
                    query,
                    name,
                    database,
                    is_rna=kind == "rna",
                    cpus=cpus,
                    max_hits=DEFAULT_MAX_HITS_PER_DB,
                )

            # map preserves database order regardless of which worker finishes first.
            with ThreadPoolExecutor(max_workers=min(len(databases), cores // cpus)) as pool:
                hits = [hit for rows in pool.map(search, databases) for hit in rows]
            if not hits:
                warnings.warn(
                    f"No {kind} hits found. Caching a query-only A3M at {path}.",
                    UserWarning,
                    stacklevel=3,
                )
            _write_a3m_atomic(path, query, hits)

    def _complete_paired(self, assembly: Complex, entities: Sequence[Entity]) -> Complex:
        polymers = [e for e in entities if e.kind in ("protein", "rna")]
        if len(polymers) < 2:
            return assembly

        # Pairing depends on the actual rows, even for files inside the cache.
        digest = hashlib.sha256()
        files = []
        for entity in polymers:
            assert entity.path is not None
            raw = entity.path.read_bytes()
            digest.update(f"{entity.kind}:{entity.query}\n".encode("ascii"))
            digest.update(hashlib.sha256(raw).digest())
            files.append((entity.query, entity.path, raw))
        path = self.cache_dir / "paired" / f"{digest.hexdigest()}.a3m"
        query = "".join(e.query for e in polymers)
        if self.msa_path is not None and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(path) + ".lock"):
                if not path.is_file():
                    inputs = [
                        (sequence, islice(_a3m_records(source, raw), 1, None))
                        for sequence, source, raw in files
                    ]
                    hits = paired_hits(inputs, self.msa_path, seed=int(path.stem[-8:], 16))
                    _write_a3m_atomic(path, query, hits)
        _read_alignment(path, query, paired=True)
        return replace(assembly, paired_a3m=path)

    def complete(self, target: _Target) -> _Target:
        """Return a chain or complex of the same type with resolved A3M paths."""
        assembly = as_complex(target)
        supplied = {
            _entity_key(chain): chain.a3m
            for chain in assembly.chains
            if isinstance(chain, (Protein, RNA)) and chain.a3m is not None
        }
        chains: list[Chain] = []
        missing: dict[tuple[str, str], Path] = {}
        pending: list[int] = []
        for chain in assembly.chains:
            if isinstance(chain, (Protein, RNA)) and chain.a3m is None:
                key = _entity_key(chain)
                # With global symmetry each input chain has its own alignment columns.
                path = supplied.get(key) if assembly.sym == 1 else None
                if path is None:
                    _, query = describe_polymer(chain.kind, chain.sequence)
                    digest = hashlib.sha256(query.encode("ascii")).hexdigest()
                    path = self.cache_dir / chain.kind / f"{digest}.a3m"
                    if self.msa_path is not None and not path.exists():
                        pending.append(len(chains))
                        missing[(chain.kind, query)] = path
                chain = replace(chain, a3m=path)
            chains.append(chain)

        if missing:
            # Validate all supplied paths (including paired files) and cache hits first.
            available = list(chains)
            for index in pending:
                available[index] = assembly.chains[index]
            load_alignments(replace(assembly, chains=tuple(available)))
            for (kind, query), dest in missing.items():
                self._search_missing(kind, query, dest)

        completed = replace(assembly, chains=tuple(chains))
        alignments = load_alignments(completed)
        if self.pair and completed.paired_a3m is None:
            completed = self._complete_paired(completed, alignments.entities)
        return cast(_Target, completed if isinstance(target, Complex) else completed.chains[0])


class _Rows(NamedTuple):
    letters: np.ndarray
    insertions: np.ndarray


def _parse_a3m(path: Path, raw: bytes, width: int) -> _Rows:
    """Decode [row, column] letters and clipped insertions shared by adjacent sites."""
    letters, insertions = bytearray(), bytearray()
    no_insertions = bytes(width)
    for index, (_, sequence) in enumerate(_a3m_records(path, raw)):
        codes = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
        # Validated characters below 'a' are aligned letters or '-'.
        aligned = codes < ord("a")
        length = np.count_nonzero(aligned)
        if index == 0 and length != len(codes):
            raise ValueError(
                f"A3M {path} query sequence must use uppercase letters without insertions"
            )
        if length != width:
            raise ValueError(f"A3M {path} row {index} length {length} != expected {width}")
        letters.extend(codes[aligned])
        if len(codes) == width:
            insertions.extend(no_insertions)
        else:
            # Keep wide integers until clipping, even for very long insertion runs.
            gaps = np.diff(np.flatnonzero(aligned), prepend=-1, append=len(codes)) - 1
            counts = np.minimum(gaps[:-1] + gaps[1:], _MAX_INSERTIONS)
            insertions.extend(counts.astype(np.uint8))
    if not letters:
        raise ValueError(f"Empty A3M file: {path}")
    rows = _Rows(
        np.frombuffer(letters, dtype=np.uint8).reshape(-1, width),
        np.frombuffer(insertions, dtype=np.uint8).reshape(-1, width),
    )
    for array in rows:
        array.flags.writeable = False
    return rows


@dataclass
class Entity:
    """One block of MSA columns, possibly shared by multiple chains."""

    kind: str
    residues: tuple[str, ...]
    query: str
    columns: slice
    path: Path | None
    rows: _Rows | None = None


@dataclass
class Alignments:
    """Parsed once per request. Row sampling happens anew for every structure."""

    entities: list[Entity]
    chain_entities: list[int]
    paired_columns: list[int]
    paired: _Rows | None


def _index_entities(target: Complex) -> tuple[list[Entity], list[int]]:
    """Assign columns in chain order. Only non-symmetric polymers share entities."""
    entities: list[Entity] = []
    chain_entities = []
    seen = {}
    offset = 0
    for chain in expanded_chains(target):
        path = Path(chain.a3m) if isinstance(chain, (Protein, RNA)) and chain.a3m else None
        if isinstance(chain, Ligand):
            residues, query = (), "X"
        else:
            key = _entity_key(chain)
            if target.sym == 1 and key in seen:
                index = seen[key]
                previous = entities[index].path
                if path and previous and path != previous and not path.samefile(previous):
                    raise ValueError(
                        f"Conflicting A3M files for identical chains: {previous} and {path}"
                    )
                entities[index].path = previous or path
                chain_entities.append(index)
                continue
            seen[key] = len(entities)
            residues, query = describe_polymer(chain.kind, chain.sequence)
        columns = slice(offset, offset + len(query))
        chain_entities.append(len(entities))
        entities.append(Entity(chain.kind, residues, query, columns, path))
        offset = columns.stop
    return entities, chain_entities


def _read_alignment(path: Path, query: str, *, paired: bool = False) -> _Rows:
    rows = _parse_a3m(path, path.read_bytes(), len(query))
    _check_query(rows, path, query, paired)
    return rows


def _check_query(rows: _Rows, path: Path, query: str, paired: bool) -> None:
    if not np.array_equal(rows.letters[0], [ord(char) for char in query]):
        label = "Paired A3M" if paired else "A3M"
        raise ValueError(f"{label} query sequence mismatch in {path}")


def load_alignments(target: Complex) -> Alignments:
    """Read each A3M once and verify query letters before any random draws."""
    entities, chain_entities = _index_entities(target)
    parsed: dict[Path, _Rows] = {}

    def read(path: Path, query: str, *, paired: bool = False) -> _Rows:
        if path not in parsed:
            parsed[path] = _read_alignment(path, query, paired=paired)
        else:
            _check_query(parsed[path], path, query, paired)
        return parsed[path]

    paired_columns, paired_queries = [], []
    for entity in entities:
        if entity.kind in ("protein", "rna"):
            paired_columns.extend(range(entity.columns.start, entity.columns.stop))
            paired_queries.append(entity.query)
            if entity.path is not None:
                entity.rows = read(entity.path, entity.query)
    paired = None
    if target.paired_a3m is not None:
        if not paired_columns:
            raise ValueError("A paired A3M requires at least one protein or RNA chain")
        paired = read(Path(target.paired_a3m), "".join(paired_queries), paired=True)
    return Alignments(entities, chain_entities, paired_columns, paired)


class Track(NamedTuple):
    """Aligned letters, insertions and query matches, all [row, entity column]."""

    letters: np.ndarray
    insertions: np.ndarray
    matches: np.ndarray


def _sample_hits(count: int) -> np.ndarray:
    return np.random.permutation(count - 1)[: MAX_MSA_SEQS - 1] + 1


def sample_alignments(alignments: Alignments) -> tuple[Track, Track, np.ndarray]:
    """Build paired and unpaired tracks plus unpaired attention group IDs."""
    width = alignments.entities[-1].columns.stop
    query = np.full(width, ord("."), dtype=np.uint8)
    query_mask = np.zeros_like(query)
    group_ids = np.zeros(width, dtype=np.int64)
    group = 0
    unpaired_hits = []
    for entity in alignments.entities:
        if entity.kind == "dna":
            continue
        group += 1
        cols = entity.columns
        # Group IDs are compared for equality. Every non-DNA entity needs its own ID.
        group_ids[cols] = group
        query_mask[cols] = 1
        rna_bit = _RNA_LOWERCASE_BIT if entity.kind == "rna" else 0
        query[cols] = [ord(char) | rna_bit for char in entity.query]
        rows = entity.rows
        if rows is not None and len(rows.letters) > 1:
            # Even short unpaired alignments are shuffled, unlike paired alignments.
            selection = _sample_hits(len(rows.letters))
            unpaired_hits.append(
                (cols, rows.letters[selection] | rna_bit, rows.insertions[selection])
            )

    def with_query(count: int) -> Track:
        letters = np.full((count, width), ord("."), dtype=np.uint8)
        matches = np.zeros_like(letters)
        letters[0], matches[0] = query, query_mask
        return Track(letters, np.zeros_like(letters), matches)

    unpaired = with_query(1 + max((len(hits) for _, hits, _ in unpaired_hits), default=0))
    for cols, hits, insertions in unpaired_hits:
        matches = hits == query[cols]
        keep = np.flatnonzero(matches.any(axis=1))
        unpaired.letters[keep + 1, cols] = hits[keep]
        unpaired.insertions[keep + 1, cols] = insertions[keep]
        unpaired.matches[keep + 1, cols] = matches[keep]
    # Retain empty rows between hits so every entity keeps its sampled row indices.
    end = 1 + int(np.flatnonzero(unpaired.matches.any(axis=1)).max(initial=0))
    unpaired = Track(*(array[:end] for array in unpaired))

    if alignments.paired is None:
        paired = with_query(1)
    else:
        letters, insertions = alignments.paired
        if len(letters) > MAX_MSA_SEQS:
            selected = np.r_[0, _sample_hits(len(letters))]
            letters, insertions = letters[selected], insertions[selected]
        paired = with_query(len(letters))
        columns = alignments.paired_columns
        polymer_query = query[columns]
        # In a mixed alignment only the RNA columns carry the lowercase bit.
        hits = letters[1:] | (polymer_query & _RNA_LOWERCASE_BIT)
        paired.letters[1:, columns] = hits
        paired.insertions[1:, columns] = insertions[1:]
        paired.matches[1:, columns] = hits == polymer_query
    return paired, unpaired, group_ids
