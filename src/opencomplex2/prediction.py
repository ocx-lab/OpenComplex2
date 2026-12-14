"""Compact, CPU-only results and PDB export."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from os import PathLike
from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

from .chemistry import RES_TO_ID
from .constants import PDB_CHAINS


class Atom(NamedTuple):
    """One exported atom. Residue numbers start at one in each chain."""

    chain_id: str
    res_id: int
    res_name: str
    atom_name: str
    element: str
    hetero: bool


@dataclass(frozen=True)
class Metrics:
    """Reconstruction diagnostics.

    symmetry names the selected point group. ca_rg is the single-chain
    Cα radius of gyration in Å when available.
    """

    solve_loss: float
    valid_bonds_ratio: float
    symmetry: str
    ca_rg: float | None


class PredictionSummary(TypedDict):
    """One row of scalar sample metadata and reconstruction diagnostics."""

    request_seed: int
    sample_index: int
    sp_size: int
    spread: int
    n_tokens: int
    solve_loss: float
    valid_bonds_ratio: float
    symmetry: str
    ca_rg: float | None


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Prediction:
    """One sample, numbered from zero within its request.

    Read-only float32 coordinates have shape [atom, xyz] in Å before PDB
    rounding. Row i describes atoms[i]. TER records consume PDB serial
    numbers but have no coordinate rows.
    """

    request_seed: int
    sample_index: int
    sp_size: int
    spread: int
    n_tokens: int
    metrics: Metrics
    atoms: tuple[Atom, ...]
    coordinates: NDArray[np.float32]
    _cyclic_lens: tuple[int, ...]

    def __repr__(self) -> str:
        fields = ", ".join(f"{key}={value!r}" for key, value in self.summary().items())
        return f"Prediction({fields}, n_atoms={len(self.atoms)})"

    def summary(self) -> PredictionSummary:
        """Return a fresh dictionary suitable for a single JSON or CSV row."""
        return {
            "request_seed": self.request_seed,
            "sample_index": self.sample_index,
            "sp_size": self.sp_size,
            "spread": self.spread,
            "n_tokens": self.n_tokens,
            "solve_loss": self.metrics.solve_loss,
            "valid_bonds_ratio": self.metrics.valid_bonds_ratio,
            "symmetry": self.metrics.symmetry,
            "ca_rg": self.metrics.ca_rg,
        }

    @property
    def pdb(self) -> str:
        """Render PDB text in atom order, including the final newline."""
        lines: list[str] = []
        connections: list[str] = []
        serial = 1
        rows = zip(self.atoms, self.coordinates, strict=True)
        chains = groupby(rows, key=lambda row: row[0].chain_id)
        for (chain_id, chain), cyclic_length in zip(chains, self._cyclic_lens, strict=True):
            n_serial = c_serial = 0
            atom = None
            for atom, xyz in chain:
                if cyclic_length:
                    if atom.res_id == 1 and atom.atom_name == "N":
                        n_serial = serial
                    elif atom.res_id == cyclic_length and atom.atom_name == "C":
                        c_serial = serial
                lines.append(_atom_line(serial, atom, xyz))
                serial += 1

            if n_serial and c_serial:
                connections.append(f"CONECT{n_serial:>5}{c_serial:>5}".ljust(80))
                connections.append(f"CONECT{c_serial:>5}{n_serial:>5}".ljust(80))
            assert atom is not None  # groupby always yields at least one atom per chain.
            terminator = f"TER   {serial:>5}      {atom.res_name:>3} {chain_id}{atom.res_id:>4}"
            lines.append(terminator.ljust(80))
            serial += 1

        lines.extend(connections)
        lines.append("END".ljust(80))
        return "\n".join(lines) + "\n"

    def save_pdb(self, path: str | PathLike[str], *, overwrite: bool = False) -> Path:
        """Write to an existing directory. Refuse to replace a file unless requested."""
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")
        destination = Path(path)
        with destination.open("w" if overwrite else "x", encoding="ascii", newline="\n") as stream:
            stream.write(self.pdb)
        return destination


def _atom_line(serial: int, atom: Atom, xyz: NDArray[np.float32]) -> str:
    record = "HETATM" if atom.hetero else "ATOM"
    name = atom.atom_name
    if len(name) != 4:
        name = f" {name:<3}" if len(atom.element) == 1 else f"{name:<4}"
    return (
        f"{record:<6}{serial:>5} {name} {atom.res_name:>3} {atom.chain_id}{atom.res_id:>4}    "
        f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}  1.00  1.00          {atom.element:>2}  "
    ).ljust(80)


def export_atoms(
    dense: NDArray[np.float32],
    asu_atoms: list[list[tuple[int, int, str, str, str, int, int]]],
) -> tuple[tuple[Atom, ...], NDArray[np.float32]]:
    """Gather [token, symmetry copy, slot, xyz] into compact rows in PDB order.

    The asymmetric unit lists atoms in residue and chemical component order.
    Each global copy gets a fresh set of chain identifiers.
    """
    copies = dense.shape[1]
    count = copies * sum(len(chain) for chain in asu_atoms)
    coordinates = np.empty((count, 3), dtype=np.float32)
    atoms: list[Atom] = []
    for copy_index in range(copies):
        for chain_index, chain in enumerate(asu_atoms):
            chain_id = PDB_CHAINS[copy_index * len(asu_atoms) + chain_index]
            for res_id, _, res_name, name, element, token, slot in chain:
                coordinates[len(atoms)] = dense[token, copy_index, slot]
                hetero = not RES_TO_ID.get(res_name)
                atoms.append(Atom(chain_id, res_id, res_name, name, element, hetero))
    coordinates.setflags(write=False)
    return tuple(atoms), coordinates
