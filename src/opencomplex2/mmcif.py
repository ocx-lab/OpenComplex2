"""PDBx/mmCIF coordinate export for a single OC2 prediction."""

from __future__ import annotations

from collections.abc import Iterator
from string import ascii_uppercase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .features import ChainInfo
    from .prediction import Atom


_POLYMER_TYPES = {
    "protein": "polypeptide(L)",
    "dna": "polydeoxyribonucleotide",
    "rna": "polyribonucleotide",
}


def chain_id(index: int) -> str:
    """Map a zero-based chain index to A, ..., Z, AA, AB, ..."""
    name = ""
    while index >= 0:
        index, letter = divmod(index, len(ascii_uppercase))
        name = ascii_uppercase[letter] + name
        index -= 1
    return name


def _header(category: str, fields: str) -> str:
    return "#\nloop_\n" + "".join(f"_{category}.{field}\n" for field in fields.split())


def _entities(chains: dict[str, ChainInfo]) -> Iterator[str]:
    """Describe each distinct molecule once and map every copy to it."""
    entities = {chain.entity_id: chain for chain in chains.values()}
    yield _header("entity", "id type")
    for entity_id, chain in entities.items():
        kind = "non-polymer" if chain.kind == "smiles" else "polymer"
        yield f"{entity_id} {kind}\n"

    polymers = [chain for chain in entities.values() if chain.kind != "smiles"]
    if polymers:
        yield _header("entity_poly", "entity_id type")
        for chain in polymers:
            yield f"{chain.entity_id} {_POLYMER_TYPES[chain.kind]}\n"
        yield _header("entity_poly_seq", "entity_id num mon_id hetero")
        for chain in polymers:
            for number, residue in enumerate(chain.residues, 1):
                yield f"{chain.entity_id} {number} {residue} n\n"

    yield _header("struct_asym", "id entity_id")
    for asym_id, chain in chains.items():
        yield f"{asym_id} {chain.entity_id}\n"


def _cyclic_bonds(chains: dict[str, ChainInfo]) -> Iterator[str]:
    """Connect the terminal carbonyl C to the first backbone N in each cyclic copy."""
    cyclic = [(key, chain.residues) for key, chain in chains.items() if chain.cyclic]
    if not cyclic:
        return
    yield _header(
        "struct_conn",
        "id conn_type_id "
        "ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_seq_id ptnr1_label_atom_id "
        "ptnr1_auth_asym_id ptnr1_auth_comp_id ptnr1_auth_seq_id ptnr1_symmetry "
        "ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_seq_id ptnr2_label_atom_id "
        "ptnr2_auth_asym_id ptnr2_auth_comp_id ptnr2_auth_seq_id ptnr2_symmetry",
    )
    for number, (asym_id, residues) in enumerate(cyclic, 1):
        last = f"{asym_id} {residues[-1]} {len(residues)}"
        first = f"{asym_id} {residues[0]} 1"
        yield f"covale{number} covale {last} C {last} 1_555 {first} N {first} 1_555\n"


def mmcif_lines(
    chains: tuple[ChainInfo, ...], atoms: tuple[Atom, ...], coordinates: NDArray[np.float32]
) -> Iterator[str]:
    """Yield an ASCII data block with one atom site per [atom, xyz] row in Å."""
    by_id = {chain_id(i): chain for i, chain in enumerate(chains)}
    yield "data_OC2\n_entry.id OC2\n"
    yield from _entities(by_id)
    yield from _cyclic_bonds(by_id)
    yield _header(
        "atom_site",
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id "
        "label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code "
        "Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv "
        "auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num",
    )
    for serial, (atom, xyz) in enumerate(zip(atoms, coordinates, strict=True), 1):
        chain = by_id[atom.chain_id]
        # Modified polymer residues keep sequence positions even on HETATM rows.
        seq_id = "." if chain.kind == "smiles" else str(atom.res_id)
        group = "HETATM" if atom.hetero else "ATOM"
        # OC2 emits template or element-based identifiers. Sugar atoms contain primes.
        name = f'"{atom.atom_name}"' if "'" in atom.atom_name else atom.atom_name
        yield (
            f"{group} {serial} {atom.element} {name} . {atom.res_name} "
            f"{atom.chain_id} {chain.entity_id} {seq_id} ? "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 1.00 "
            f"{atom.res_id} {atom.res_name} {atom.chain_id} {name} 1\n"
        )
    yield "#\n"
