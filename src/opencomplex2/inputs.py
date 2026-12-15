"""Immutable chains, assemblies and the ordered JSON input format."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from typing import ClassVar, TypeAlias

from .chemistry import describe_polymer, ligand_atom_names, validate_smiles_text
from .options import DEFAULT_SYMMETRY, validate_positive_int

__all__ = ["DNA", "RNA", "Chain", "Complex", "Ligand", "Protein", "Target"]

_Path: TypeAlias = str | os.PathLike[str]


def _check_path(name: str, path: _Path | None) -> None:
    if path is None:
        return
    if not isinstance(path, (str, os.PathLike)) or not isinstance(os.fspath(path), str):
        raise TypeError(f"{name} must be a string or a path")
    if not os.fspath(path):
        raise ValueError(f"{name} must be a nonempty path")


def _nonempty(name: str, text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a string")
    if not text.strip():
        raise ValueError(f"{name} cannot be empty")
    return text.strip()


def _sequence(kind: str, sequence: str, cyclic: bool = False) -> str:
    sequence = _nonempty(f"{kind} sequence", sequence)
    if not sequence.isascii():
        raise ValueError(f"Expected ASCII {kind} residue codes")
    sequence = sequence.upper()
    residues, _ = describe_polymer(kind, sequence)
    if cyclic and len(residues) < 3:
        raise ValueError("Cyclic proteins require at least 3 residues")
    return sequence


class _Polymer:
    kind: ClassVar[str]
    sequence: str

    @property
    def residue_names(self) -> tuple[str, ...]:
        """Prediction residue names for one copy, in sequence order.

        For an atom in this chain, residue_names[atom.res_id - 1] matches
        atom.res_name. Modified residues retain their CCD names.
        """
        return describe_polymer(self.kind, self.sequence)[0]


@dataclass(frozen=True)
class Protein(_Polymer):
    """Protein sequence with optional [CCD] residues and head-to-tail cyclization."""

    kind: ClassVar[str] = "protein"
    sequence: str
    _: KW_ONLY
    a3m: _Path | None = None
    copies: int = 1
    cyclic: bool = False

    def __post_init__(self) -> None:
        validate_positive_int("copies", self.copies)
        _check_path("a3m", self.a3m)
        if not isinstance(self.cyclic, bool):
            raise TypeError("cyclic must be a boolean")
        object.__setattr__(self, "sequence", _sequence(self.kind, self.sequence, self.cyclic))


@dataclass(frozen=True)
class RNA(_Polymer):
    """RNA sequence with an optional unpaired A3M."""

    kind: ClassVar[str] = "rna"
    sequence: str
    _: KW_ONLY
    a3m: _Path | None = None
    copies: int = 1

    def __post_init__(self) -> None:
        validate_positive_int("copies", self.copies)
        _check_path("a3m", self.a3m)
        object.__setattr__(self, "sequence", _sequence(self.kind, self.sequence))


@dataclass(frozen=True)
class DNA(_Polymer):
    """DNA sequence. DNA does not contribute columns to the paired A3M."""

    kind: ClassVar[str] = "dna"
    sequence: str
    _: KW_ONLY
    copies: int = 1

    def __post_init__(self) -> None:
        validate_positive_int("copies", self.copies)
        object.__setattr__(self, "sequence", _sequence(self.kind, self.sequence))


@dataclass(frozen=True, kw_only=True)
class Ligand:
    """One ligand specified by SMILES, parsed with RDKit during featurization."""

    kind: ClassVar[str] = "smiles"
    smiles: str
    copies: int = 1

    def __post_init__(self) -> None:
        validate_positive_int("copies", self.copies)
        smiles = _nonempty("smiles", self.smiles)
        validate_smiles_text(smiles)
        object.__setattr__(self, "smiles", smiles)

    @property
    def heavy_atom_names(self) -> tuple[str, ...]:
        """Prediction atom names for one copy, in input SMILES heavy-atom order.

        Includes all fragments and excludes hydrogens. Reading this property
        requires RDKit and performs no sampling.
        """
        return ligand_atom_names(self.smiles)


Chain: TypeAlias = Protein | RNA | DNA | Ligand


@dataclass(frozen=True)
class Complex:
    """An ordered assembly for a single prediction.

    Parameters
    ----------
    chains : sequence of Chain
        One or more chains. Each chain's copies expand in place.
    paired_a3m : str or path-like, optional
        Paired alignment in protein and RNA entity order.
    sym : int
        Whole-assembly symmetry multiplier from 1 to 60, applied after copies.
    """

    chains: tuple[Chain, ...]
    paired_a3m: _Path | None
    sym: int

    def __init__(
        self,
        chains: Sequence[Chain],
        *,
        paired_a3m: _Path | None = None,
        sym: int = DEFAULT_SYMMETRY,
    ) -> None:
        if not isinstance(chains, Sequence) or isinstance(chains, (str, bytes)):
            raise TypeError("chains must be an ordered sequence of chain objects")
        ordered = tuple(chains)
        if not ordered:
            raise ValueError("Provide at least one chain")
        if not all(isinstance(chain, Chain) for chain in ordered):
            raise TypeError("Each chain must be a Protein, RNA, DNA or Ligand")
        _check_path("paired_a3m", paired_a3m)
        validate_positive_int("sym", sym)
        if sym > 60:
            raise ValueError("sym must be in [1, 60]")
        object.__setattr__(self, "chains", ordered)
        object.__setattr__(self, "paired_a3m", paired_a3m)
        object.__setattr__(self, "sym", sym)

    @classmethod
    def from_json(
        cls, path: _Path, *, paired_a3m: _Path | None = None, sym: int = DEFAULT_SYMMETRY
    ) -> Complex:
        """Read a chain array. Relative A3M paths use the process working directory."""
        return cls(load_chains(path), paired_a3m=paired_a3m, sym=sym)


Target: TypeAlias = Chain | Complex


def as_complex(target: Target) -> Complex:
    """Normalize a single chain or assembly without guessing from raw strings."""
    if isinstance(target, Complex):
        return target
    if isinstance(target, Chain):
        return Complex([target])
    raise TypeError(
        "Expected one target. Use Complex([...]) for one assembly or loop over separate targets"
    )


def expanded_chains(target: Complex) -> Iterator[Chain]:
    """Expand copies in place, before applying whole-assembly symmetry."""
    for chain in target.chains:
        for _ in range(chain.copies):
            yield chain


def freeze_target(target: Target) -> Complex:
    """Capture paths when a request starts, without opening or resolving any files."""
    assembly = as_complex(target)
    chains = [
        replace(chain, a3m=Path(chain.a3m).absolute())
        if isinstance(chain, (Protein, RNA)) and chain.a3m is not None
        else chain
        for chain in assembly.chains
    ]
    paired = Path(assembly.paired_a3m).absolute() if assembly.paired_a3m is not None else None
    return Complex(chains, paired_a3m=paired, sym=assembly.sym)


def _json_chain(item: object) -> Chain:
    if not isinstance(item, dict):
        raise TypeError("Expected an object with type and seq")
    if "type" not in item or "seq" not in item:
        raise ValueError("Both type and seq are required")
    name = _nonempty("type", item["type"]).lower().replace("-", "_")
    kind = name.removeprefix("cyclic_")
    cyclic = item.get("cyclic", False)
    if not isinstance(cyclic, bool):
        raise TypeError("cyclic must be a boolean")
    cyclic = cyclic or name.startswith("cyclic_")
    seq, copies = item["seq"], item.get("copies", 1)
    a3m = item.get("a3m")
    if a3m == "":
        a3m = None
    if kind == "protein":
        return Protein(seq, a3m=a3m, copies=copies, cyclic=cyclic)
    if cyclic:
        raise ValueError("Head-to-tail cyclization is supported only for protein chains")
    if kind == "rna":
        return RNA(seq, a3m=a3m, copies=copies)
    if a3m is not None:
        raise ValueError("Unpaired A3M is supported only for protein and RNA chains")
    if kind == "dna":
        return DNA(seq, copies=copies)
    if kind == "smiles":
        return Ligand(smiles=seq, copies=copies)
    raise ValueError("Unknown chain type. Choose protein, cyclic_protein, rna, dna or smiles")


def load_chains(path: _Path) -> list[Chain]:
    """Read JSON entries in order so that the CLI can append more chains."""
    with Path(path).open(encoding="utf-8") as stream:
        entries = json.load(stream)
    if not isinstance(entries, list):
        raise TypeError("The JSON input must be an array of chains")
    chains = []
    for index, item in enumerate(entries):
        try:
            chains.append(_json_chain(item))
        except TypeError as exc:
            raise TypeError(f"JSON chain {index + 1}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"JSON chain {index + 1}: {exc}") from exc
    return chains
