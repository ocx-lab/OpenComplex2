"""Chain metadata and atom identities shared by features, reconstruction and mmCIF."""

from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class ChainInfo:
    """One output chain. Copies share a chemical entity even with separate MSA columns."""

    entity_id: int
    kind: str
    residues: tuple[str, ...]
    cyclic: bool


class AtomSite(NamedTuple):
    """Map one asymmetric-unit atom to a solver coordinate in every symmetry copy.

    The first two fields determine export order. Residue numbers start at one
    per chain and atom order starts at zero per residue. The token and slot
    are zero-based indices into the solver's dense coordinates.
    """

    res_id: int
    order: int
    res_name: str
    atom_name: str
    element: str
    token: int
    slot: int


class Atom(NamedTuple):
    """One exported atom. Residue numbers start at one in each chain."""

    chain_id: str
    res_id: int
    res_name: str
    atom_name: str
    element: str
    hetero: bool
