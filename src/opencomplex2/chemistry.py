"""Residue templates and ligand graphs in model and output order."""

from __future__ import annotations

import re
from functools import cache, lru_cache
from typing import TYPE_CHECKING, NamedTuple

from .constants import ATOM_TO_SLOT

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol

# The insertion order of these tables determines the checkpoint residue IDs.
_AA_SIDE = {
    "ALA": ("CB", "CA-CB"),
    "CYS": ("CB SG", "CA-CB CB-SG"),
    "ASP": ("CB CG OD1 OD2", "CA-CB CB-CG CG-OD1 CG-OD2"),
    "GLU": ("CB CG CD OE1 OE2", "CA-CB CB-CG CG-CD CD-OE1 CD-OE2"),
    "PHE": ("CB CG CD1 CD2 CE1 CE2 CZ", "CA-CB CB-CG CG-CD1 CG-CD2 CD1-CE1 CD2-CE2 CE1-CZ CE2-CZ"),
    "GLY": ("", ""),
    "HIS": ("CB CG ND1 CD2 CE1 NE2", "CA-CB CB-CG CG-ND1 CG-CD2 ND1-CE1 CD2-NE2 CE1-NE2"),
    "ILE": ("CB CG1 CG2 CD1", "CA-CB CB-CG1 CB-CG2 CG1-CD1"),
    "LYS": ("CB CG CD CE NZ", "CA-CB CB-CG CG-CD CD-CE CE-NZ"),
    "LEU": ("CB CG CD1 CD2", "CA-CB CB-CG CG-CD1 CG-CD2"),
    "MET": ("CB CG SD CE", "CA-CB CB-CG CG-SD SD-CE"),
    "ASN": ("CB CG OD1 ND2", "CA-CB CB-CG CG-OD1 CG-ND2"),
    "PRO": ("CB CG CD", "N-CD CA-CB CB-CG CG-CD"),
    "GLN": ("CB CG CD OE1 NE2", "CA-CB CB-CG CG-CD CD-OE1 CD-NE2"),
    "ARG": ("CB CG CD NE CZ NH1 NH2", "CA-CB CB-CG CG-CD CD-NE NE-CZ CZ-NH1 CZ-NH2"),
    "SER": ("CB OG", "CA-CB CB-OG"),
    "THR": ("CB OG1 CG2", "CA-CB CB-OG1 CB-CG2"),
    "VAL": ("CB CG1 CG2", "CA-CB CB-CG1 CB-CG2"),
    "TRP": (
        "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
        "CA-CB CB-CG CG-CD1 CG-CD2 CD1-NE1 CD2-CE2 CD2-CE3 NE1-CE2 CE2-CZ2 CE3-CZ3 CZ2-CH2 CZ3-CH2",
    ),
    "TYR": (
        "CB CG CD1 CD2 CE1 CE2 CZ OH",
        "CA-CB CB-CG CG-CD1 CG-CD2 CD1-CE1 CD2-CE2 CE1-CZ CE2-CZ CZ-OH",
    ),
}
# CCD query letter, polymer heavy atoms in CCD order (with R/S labels), and side-chain bonds.
_MODIFIED_AA = {
    "NLE": ("L", "N CA:S C O CB CG CD CE", "CB-CG CG-CD CD-CE"),
    "MSE": ("M", "N CA:S C O CB CG SE CE", "CB-CG CG-SE SE-CE"),
    "CSO": ("C", "N CA:R CB SG C O OD", "CB-SG SG-OD"),
    "HYP": ("P", "N CA:S C O CB CG:R CD OD1", "N-CD CB-CG CG-CD CG-OD1"),
    "SEP": ("S", "N CA:S CB OG C O P O1P O2P O3P", "CB-OG OG-P P=O1P P-O2P P-O3P"),
    "TPO": ("T", "N CA:S CB:R CG2 OG1 P O1P O2P O3P C O", "CB-CG2 CB-OG1 OG1-P P=O1P P-O2P P-O3P"),
    "PTR": (
        "Y",
        "N CA:S C O CB CG CD1 CD2 CE1 CE2 CZ OH P O1P O2P O3P",
        "CB-CG CG=CD1 CG-CD2 CD1-CE1 CD2=CE2 CE1=CZ CE2-CZ CZ-OH OH-P P=O1P P-O2P P-O3P",
    ),
    "ALY": (
        "K",
        "OH CH CH3 NZ CE CD CG CB CA:S N C O",
        "OH=CH CH-CH3 CH-NZ NZ-CE CE-CD CD-CG CG-CB",
    ),
    "MLZ": ("K", "N CA:S CB CG CD CE NZ CM C O", "CB-CG CG-CD CD-CE CE-NZ NZ-CM"),
    "MLY": ("K", "N CA:S CB CG CD CE NZ CH1 CH2 C O", "CB-CG CG-CD CD-CE CE-NZ NZ-CH1 NZ-CH2"),
    "M3L": (
        "K",
        "N CA:S CB CG CD CE NZ C O CM1 CM2 CM3",
        "CB-CG CG-CD CD-CE CE-NZ NZ-CM1 NZ-CM2 NZ-CM3",
    ),
    "PCA": ("Q", "N CA:S CB CG CD OE C O", "N-CD CB-CG CG-CD CD=OE"),
}
_DNA_BB = "P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' C1'"
_DNA_BONDS = "P-OP1 P-OP2 P-O5' O5'-C5' C5'-C4' C4'-O4' C4'-C3' O4'-C1' C3'-O3' C3'-C2' C2'-C1'"
_NA_BASES = {
    "A": (
        "N9 C8 N7 C5 C6 N6 N1 C2 N3 C4",
        "C1'-N9 N9-C8 N9-C4 C8-N7 N7-C5 C5-C6 C5-C4 C6-N6 C6-N1 N1-C2 C2-N3 N3-C4",
    ),
    "C": ("N1 C2 O2 N3 C4 N4 C5 C6", "C1'-N1 N1-C2 N1-C6 C2-O2 C2-N3 N3-C4 C4-N4 C4-C5 C5-C6"),
    "G": (
        "N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
        "C1'-N9 N9-C8 N9-C4 C8-N7 N7-C5 C5-C6 C5-C4 C6-O6 C6-N1 N1-C2 C2-N2 C2-N3 N3-C4",
    ),
    "T": (
        "N1 C2 O2 N3 C4 O4 C5 C7 C6",
        "C1'-N1 N1-C2 N1-C6 C2-O2 C2-N3 N3-C4 C4-O4 C4-C5 C5-C7 C5-C6",
    ),
    "U": ("N1 C2 O2 N3 C4 O4 C5 C6", "C1'-N1 N1-C2 N1-C6 C2-O2 C2-N3 N3-C4 C4-O4 C4-C5 C5-C6"),
}

AMINO_ACIDS = _AA_SIDE.keys() | _MODIFIED_AA.keys()
COMMON_RESIDUES = ("", *_AA_SIDE, "DA", "DC", "DG", "DT", "A", "C", "G", "U")
RES_TO_ID = {r: i for i, r in enumerate(COMMON_RESIDUES)}
RES_MAPS = {
    "protein": dict(zip("ACDEFGHIKLMNPQRSTVWY", _AA_SIDE, strict=True)),
    "dna": {"A": "DA", "C": "DC", "G": "DG", "T": "DT"},
    "rna": {"A": "A", "C": "C", "G": "G", "U": "U"},
}
RES_MAPS["protein"].update({f"[{name}]": name for name in _MODIFIED_AA})


class _AtomSlot(NamedTuple):
    name: str
    element: str
    export_order: int
    sparse_slot: int


class _ResidueTemplate(NamedTuple):
    atoms: tuple[_AtomSlot, ...]
    bonds: tuple[tuple[int, int], ...]
    head: int
    tail: int


class _AtomTokenSpec(NamedTuple):
    name: str
    element: str
    type_id: int
    achiral: bool


class _AtomGraph(NamedTuple):
    atoms: tuple[_AtomTokenSpec, ...]
    bonds: tuple[tuple[int, int, int], ...]


class _ModifiedTemplate(NamedTuple):
    graph: _AtomGraph
    head: int
    tail: int


def _make_template(
    atom_names: str, bond_str: str, frame: tuple[str, ...], *, head: str, tail: str
) -> _ResidueTemplate:
    export_atoms = atom_names.split()
    export_order = {a: i for i, a in enumerate(export_atoms)}
    ordered = [*frame, *(a for a in export_atoms if a not in frame)]
    loc = {a: i for i, a in enumerate(ordered)}
    atoms = tuple(_AtomSlot(a, a[0], export_order[a], ATOM_TO_SLOT[a]) for a in ordered)
    bonds = tuple((loc[u], loc[v]) for u, v in (b.split("-") for b in bond_str.split()))
    return _ResidueTemplate(atoms, bonds, head=loc[head], tail=loc[tail])


RESIDUE_TEMPLATES = {
    aa: _make_template(
        f"N CA C O {sa}", f"N-CA CA-C C-O {sb}", ("CA", "N", "C"), head="N", tail="C"
    )
    for aa, (sa, sb) in _AA_SIDE.items()
}
for _r in ("DA", "DC", "DG", "DT", "A", "C", "G", "U"):
    _ba, _bb = _NA_BASES[_r[-1]]
    _atoms, _bonds = (
        (_DNA_BB, _DNA_BONDS)
        if len(_r) == 2
        else (_DNA_BB.replace("C2'", "C2' O2'"), f"{_DNA_BONDS} C2'-O2'")
    )
    RESIDUE_TEMPLATES[_r] = _make_template(
        f"{_atoms} {_ba}", f"{_bonds} {_bb}", ("C1'", "O4'", "C2'"), head="P", tail="O3'"
    )


def describe_polymer(kind: str, sequence: str) -> tuple[tuple[str, ...], str]:
    """Return CCD names and one uppercase alignment letter per residue."""
    codes = re.findall(r"\[[A-Z0-9]+\]|.", sequence, re.DOTALL) if "[" in sequence else sequence
    try:
        residues = tuple(RES_MAPS[kind][code] for code in codes)
    except KeyError as exc:
        raise ValueError(f"Unsupported {kind} residue {exc.args[0]!r}") from None
    query = "".join(
        _MODIFIED_AA[name][0] if name in _MODIFIED_AA else code
        for name, code in zip(residues, codes, strict=True)
    )
    return residues, query


def _atom_type_id(atomic_number: int, stereo: str) -> int:
    return 29 + (atomic_number - 1) * 3 + "NRS".index(stereo.upper())


@cache
def modified_template(name: str) -> _ModifiedTemplate:
    """Expand a modified residue into atom tokens with peptide link indices."""
    _, atom_str, side_bonds = _MODIFIED_AA[name]
    atomic_numbers = {"C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "SE": 34}
    atoms, loc = [], {}
    for idx, spec in enumerate(atom_str.split()):
        atom, _, stereo = spec.partition(":")
        elem = "SE" if atom == "SE" else atom[0]
        loc[atom] = idx
        # Polymer atom tokens use single-point frames, including atoms with a CCD R/S label.
        type_id = _atom_type_id(atomic_numbers[elem], stereo or "N")
        atoms.append(_AtomTokenSpec(atom, elem, type_id, achiral=True))
    bonds = []
    for bond in f"N-CA CA-C C=O CA-CB {side_bonds}".split():
        u, sep, v = re.split("([-=])", bond)
        bonds.append((loc[u], loc[v], 2 if sep == "=" else 1))
    graph = _AtomGraph(tuple(atoms), tuple(bonds))
    return _ModifiedTemplate(graph, head=loc["N"], tail=loc["C"])


def validate_smiles_text(smiles: str) -> None:
    """Reject trailing names or controls that RDKit could silently ignore."""
    if not smiles or not smiles.isascii() or not smiles.isprintable() or " " in smiles:
        raise ValueError("Expected one SMILES string without whitespace or extra text")


def _read_smiles(smiles: str) -> Mol:
    validate_smiles_text(smiles)
    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        raise ImportError("Ligands require RDKit. Install the 'ligands' extra or rdkit") from exc

    # Suppress parser diagnostics that include the original SMILES.
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError("Invalid ligand SMILES")
    # Atom maps label input rows. They must not break chemical symmetry or
    # affect RDKit's ligand priorities when it assigns tetrahedral stereo.
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    heavy = [a.GetAtomicNum() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if not heavy or 0 in heavy:
        raise ValueError("SMILES must contain heavy atoms without wildcards (*)")
    allowed = (
        Chem.BondType.ZERO,
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    )
    for bond in mol.GetBonds():
        if bond.GetBondType() not in allowed:
            raise ValueError(f"Unsupported SMILES bond type {bond.GetBondType()}")
    return mol


def _heavy_atom_names(mol: Mol) -> tuple[str, ...]:
    """Names follow the input graph, restarting element counters for each chain."""
    counts: dict[str, int] = {}
    names = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        element = atom.GetSymbol()
        index = counts.get(element, 0)
        names.append(f"{element}{index}" if index else element)
        counts[element] = index + 1
    return tuple(names)


def ligand_atom_names(smiles: str) -> tuple[str, ...]:
    """Read the heavy-atom order without generating a conformer."""
    return _heavy_atom_names(_read_smiles(smiles))


@lru_cache(maxsize=32)
def _smiles_template(smiles: str) -> tuple[Mol, _AtomGraph | None]:
    mol = _read_smiles(smiles)
    from rdkit import Chem

    unassigned = any(
        s.type == Chem.StereoType.Atom_Tetrahedral and s.specified != Chem.StereoSpecified.Specified
        for s in Chem.FindPotentialStereo(mol)
    )
    return mol, None if unassigned else _embed_smiles(mol, 42)


def parse_smiles(smiles: str, seed: int) -> _AtomGraph:
    """Resample unspecified tetrahedral centres and reuse the ligand graph otherwise."""
    mol, fixed_graph = _smiles_template(smiles)
    return fixed_graph if fixed_graph is not None else _embed_smiles(mol, seed)


def _embed_smiles(mol: Mol, seed: int) -> _AtomGraph:
    from rdkit import Chem
    from rdkit.Chem.rdDistGeom import EmbedMultipleConfs, ETKDGv3
    from rdkit.Chem.rdForceFieldHelpers import UFFOptimizeMoleculeConfs
    from rdkit.Chem.rdmolops import AddHs, AssignAtomChiralTagsFromStructure, RemoveHs

    mol = AddHs(mol)
    etkdg = ETKDGv3()
    etkdg.useRandomCoords, etkdg.numThreads, etkdg.randomSeed = True, 1, seed
    if len(EmbedMultipleConfs(mol, 1, etkdg)) != 1:
        raise RuntimeError("RDKit ETKDGv3 conformer generation failed for ligand")
    UFFOptimizeMoleculeConfs(mol, numThreads=1)
    mol = RemoveHs(mol)
    Chem.Kekulize(mol)
    # Infer only atom chirality from the conformer. An unspecified double bond
    # must stay unspecified even if embedding happens to favour one isomer.
    AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=False)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centres = dict(Chem.FindMolChiralCenters(mol))

    old_to_new, atoms_out = {}, []
    heavy = (a for a in mol.GetAtoms() if a.GetAtomicNum() != 1)
    for a, name in zip(heavy, _heavy_atom_names(mol), strict=True):
        old_to_new[a.GetIdx()] = len(atoms_out)
        tag = centres.get(a.GetIdx(), "n").lower()
        type_id = _atom_type_id(a.GetAtomicNum(), tag)
        atoms_out.append(_AtomTokenSpec(name, a.GetSymbol().upper(), type_id, achiral=tag == "n"))

    # RDKit may report cis/trans relative to the stored neighbours. Their
    # priorities can differ on the two ends, so only CIP labels give E/Z.
    specified = [
        b.GetIdx()
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE
        and b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
    ]
    stereo_codes = {}
    if specified:
        Chem.AssignCIPLabels(mol, atomsToLabel=[], bondsToLabel=specified)
        for idx in specified:
            bond = mol.GetBondWithIdx(idx)
            label = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else None
            if label not in ("E", "Z"):
                raise ValueError("Cannot resolve specified double-bond stereochemistry")
            stereo_codes[idx] = 10 if label == "E" else 20
    bonds_out = []
    for b in mol.GetBonds():
        u, v = old_to_new.get(b.GetBeginAtomIdx()), old_to_new.get(b.GetEndAtomIdx())
        if u is None or v is None or b.GetBondType() == Chem.BondType.ZERO:
            continue
        u, v = sorted((u, v))
        order = int(b.GetBondTypeAsDouble())  # Kekulized above
        bonds_out.append((u, v, order + stereo_codes.get(b.GetIdx(), 0)))
    return _AtomGraph(tuple(atoms_out), tuple(bonds_out))
