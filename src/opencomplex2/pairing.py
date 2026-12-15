"""Optional species pairing of validated, ordered A3M hits."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .constants import MAX_MSA_SEQS

_MAX_LINEAGES_PER_HIT = 16
_SPECIES_COLUMN = 7


def _load_lineages(path: Path) -> np.ndarray:
    try:
        with np.load(path, allow_pickle=False) as data:
            results = data["results"]
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read taxonomy results from {path}") from exc
    if results.ndim != 2 or results.shape[1] <= _SPECIES_COLUMN or results.dtype.kind not in "iu":
        raise ValueError(f"Expected an integer results array with at least 8 columns in {path}")
    return results


def _species_ids(raw: bytes, lineages: np.ndarray, rng: random.Random) -> list[int]:
    ids = []
    seen = set()
    for token in raw.split(b","):
        if not token.isdigit():
            raise ValueError("Expected comma-separated numeric taxonomy IDs")
        tid = int(token)
        if tid >= len(lineages):
            raise ValueError(f"Taxonomy ID {tid} is outside the table in taxonomy_all.npz")
        species = int(lineages[tid, _SPECIES_COLUMN])
        if species > 0 and species not in seen:
            seen.add(species)
            ids.append(species)
    if len(ids) > _MAX_LINEAGES_PER_HIT:
        return rng.sample(ids, _MAX_LINEAGES_PER_HIT)
    return ids


def paired_hits(
    inputs: Sequence[tuple[str, Iterable[tuple[str, str]]]],
    db_dir: Path,
    *,
    seed: int,
) -> list[tuple[str, str]]:
    """Match hits by species, retaining entity order and padding missing partners."""
    try:
        import lmdb
    except ImportError as exc:
        raise ImportError("Species pairing requires lmdb. Install the 'msa' extra") from exc

    taxon_mdb = db_dir / "taxonomy.mdb"
    if not taxon_mdb.is_file():
        raise FileNotFoundError(f"Species pairing requires {taxon_mdb}")
    lineages = _load_lineages(db_dir / "taxonomy_all.npz")
    rng = random.Random(seed)
    best_by_entity: list[dict[int, tuple[int, str]]] = [{} for _ in inputs]
    species_entities: dict[int, set[int]] = {}
    try:
        with (
            lmdb.open(str(taxon_mdb), subdir=False, lock=False, readonly=True) as env,
            env.begin() as txn,
        ):
            for e_idx, (query, records) in enumerate(inputs):
                entity_best = best_by_entity[e_idx]
                for header, seq in records:
                    if not header:
                        continue
                    target_id = header.split()[0].split("/")[0]
                    # HMMER adds numeric prefixes to distinguish duplicate database IDs.
                    prefix, sep, name = target_id.partition("|")
                    if sep and prefix.isdigit():
                        target_id = name
                    if target_id.startswith("UniRef90_"):
                        target_id = "UniRef100_" + target_id.removeprefix("UniRef90_")
                    raw_tax = txn.get(target_id.encode("utf-8"))
                    if raw_tax is None:
                        continue
                    try:
                        species_ids = _species_ids(raw_tax, lineages, rng)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid record for {target_id!r} in {taxon_mdb}: {exc}"
                        ) from exc
                    if not species_ids:
                        continue
                    aligned = [c for c in seq if c == "-" or "A" <= c <= "Z"]
                    score = sum(a == b for a, b in zip(aligned, query, strict=True))
                    for sid in species_ids:
                        previous = entity_best.get(sid)
                        if previous is None or score > previous[0]:
                            entity_best[sid] = (score, seq)
                        species_entities.setdefault(sid, set()).add(e_idx)
    except lmdb.Error as exc:
        raise ValueError(f"Cannot read taxonomy database {taxon_mdb}: {exc}") from exc

    shared = [
        (len(idxs), rng.random(), sid) for sid, idxs in species_entities.items() if len(idxs) >= 2
    ]
    shared.sort(key=lambda item: (-item[0], item[1]))
    selected_species = [sid for _, _, sid in shared[: MAX_MSA_SEQS - 1]]

    rows: list[tuple[str, str]] = []
    for sid in selected_species:
        parts = [
            best_by_entity[e_idx][sid][1] if sid in best_by_entity[e_idx] else "-" * len(query)
            for e_idx, (query, _) in enumerate(inputs)
        ]
        rows.append((f"taxid_{sid}", "".join(parts)))
    return rows
