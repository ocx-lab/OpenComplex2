"""Offline A3M loading, entity columns and per-sample alignment tracks."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple, TypeVar, cast

import numpy as np

from .chemistry import describe_polymer
from .constants import MAX_MSA_SEQS
from .inputs import DNA, RNA, Chain, Complex, Ligand, Protein, Target, as_complex, expanded_chains

_Target = TypeVar("_Target", bound=Target)


def _entity_key(chain: Protein | RNA | DNA) -> tuple[str, str, bool]:
    """Cyclization distinguishes otherwise identical polymer sequences."""
    return chain.kind, chain.sequence, isinstance(chain, Protein) and chain.cyclic


class MSASearch:
    """Resolve existing unpaired A3Ms offline. No external search is performed.

    Local hits use cache_dir/<protein|rna>/<sha256>.a3m. Hash the uppercase query
    letters after replacing bracketed protein modifications by their query letters.
    """

    def __init__(self, *, cache_dir: str | os.PathLike[str]) -> None:
        self.cache_dir = Path(cache_dir)

    def complete(self, target: _Target) -> _Target:
        """Validate supplied and cached A3Ms. A missing file raises FileNotFoundError."""
        assembly = as_complex(target)
        supplied = {
            _entity_key(chain): chain.a3m
            for chain in assembly.chains
            if isinstance(chain, (Protein, RNA)) and chain.a3m is not None
        }
        chains: list[Chain] = []
        for chain in assembly.chains:
            if isinstance(chain, (Protein, RNA)) and chain.a3m is None:
                key = _entity_key(chain)
                # With global symmetry each input chain has its own alignment columns.
                path = supplied.get(key) if assembly.sym == 1 else None
                if path is None:
                    _, query = describe_polymer(chain.kind, chain.sequence)
                    digest = hashlib.sha256(query.encode("ascii")).hexdigest()
                    path = self.cache_dir / chain.kind / f"{digest}.a3m"
                chain = replace(chain, a3m=path)
            chains.append(chain)
        completed = replace(assembly, chains=tuple(chains))
        load_alignments(completed)
        return cast(_Target, completed if isinstance(target, Complex) else completed.chains[0])


class _Rows(NamedTuple):
    letters: np.ndarray
    insertions: np.ndarray


def _parse_a3m(path: Path, raw: bytes, width: int) -> _Rows:
    """Decode [row, column] letters and clipped insertions shared by adjacent sites."""
    sequences: list[str] = []
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"A3M {path} must contain UTF-8 text") from exc
    for line in content.replace("\x00", "\n").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith(">"):
            sequences.append("")
        elif sequences:
            sequences[-1] += text
    if not sequences:
        raise ValueError(f"Empty A3M file: {path}")

    letters, insertions = [], []
    for index, sequence in enumerate(sequences):
        aligned, gaps, count = [], [], 0
        for char in sequence:
            if char == "-" or "A" <= char <= "Z":
                aligned.append(ord(char))
                gaps.append(min(count, 32))
                count = 0
            elif index > 0 and "a" <= char <= "z":
                count += 1
        if len(aligned) != width:
            raise ValueError(f"A3M {path} row {index} length {len(aligned)} != expected {width}")
        gaps.append(min(count, 32))
        letters.append(aligned)
        insertions.append([min(a + b, 32) for a, b in zip(gaps, gaps[1:], strict=False)])
    rows = _Rows(np.asarray(letters, dtype=np.int64), np.asarray(insertions, dtype=np.int64))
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


def load_alignments(target: Complex) -> Alignments:
    """Read each A3M once and verify query letters before any random draws."""
    entities, chain_entities = _index_entities(target)
    parsed: dict[Path, _Rows] = {}

    def read(path: Path, query: str, *, paired: bool = False) -> _Rows:
        if path not in parsed:
            raw = path.read_bytes()
            parsed[path] = _parse_a3m(path, raw, len(query))
        rows = parsed[path]
        if not np.array_equal(rows.letters[0], [ord(char) for char in query]):
            label = "Paired A3M" if paired else "A3M"
            raise ValueError(f"{label} query sequence mismatch in {path}")
        return rows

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
    query = np.full(width, ord("."), dtype=np.int64)
    query_mask = np.zeros_like(query)
    group_ids = np.zeros_like(query)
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
        rna_bit = 32 if entity.kind == "rna" else 0
        query[cols] = [ord(char) | rna_bit for char in entity.query]
        rows = entity.rows
        if rows is not None and len(rows.letters) > 1:
            # Even short unpaired alignments are shuffled, unlike paired alignments.
            selection = _sample_hits(len(rows.letters))
            unpaired_hits.append(
                (cols, rows.letters[selection] | rna_bit, rows.insertions[selection])
            )

    def with_query(count: int) -> Track:
        letters = np.full((count, width), ord("."), dtype=np.int64)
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
        hits = letters[1:] | (polymer_query & 32)
        paired.letters[1:, columns] = hits
        paired.insertions[1:, columns] = insertions[1:]
        paired.matches[1:, columns] = hits == polymer_query
    return paired, unpaired, group_ids
