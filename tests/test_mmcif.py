"""Exercise coordinate export independently of network inference."""

import random

import numpy as np
import pytest
import torch

from opencomplex2 import DNA, RNA, Atom, Complex, Ligand, Protein
from opencomplex2._atoms import AtomSite, ChainInfo
from opencomplex2.constants import DENSE_ATOMS
from opencomplex2.features import prepare_features
from opencomplex2.mmcif import chain_id, mmcif_lines
from opencomplex2.msa import load_alignments
from opencomplex2.prediction import export_atoms


def test_chain_ids_expand_without_collisions():
    names = [chain_id(i) for i in range(703)]
    assert names[25:28] == ["Z", "AA", "AB"]
    assert names[-2:] == ["ZZ", "AAA"]
    assert len(set(names)) == len(names)


def test_output_chain_ids_match_atom_sites_after_the_first_alphabet():
    # Keep one atom per chain to isolate the mapping from the size of the model.
    dense = np.zeros((65, 1, DENSE_ATOMS, 3), dtype=np.float32)
    sites = [[AtomSite(1, 0, "GLY", "N", "N", i, 0)] for i in range(65)]
    atoms, coordinates = export_atoms(dense, sites)
    chains = (ChainInfo(1, "protein", ("GLY",), False),) * 65
    text = "".join(mmcif_lines(chains, atoms, coordinates))
    assert text.count("1 1 GLY n\n") == 1
    for number, asym_id in [(26, "Z"), (27, "AA"), (65, "BM")]:
        assert atoms[number - 1].chain_id == asym_id
        assert f"\n{asym_id} 1\n" in text
        assert f"ATOM {number} N N . GLY {asym_id} 1 1 ?" in text


def test_large_atom_and_residue_numbers():
    # Generate only the export rows. No pair tensor is needed for a long chain.
    chain = ChainInfo(1, "protein", ("HIS",) * 10_001, False)
    names = "N CA C O CB CG ND1 CD2 CE1 NE2".split()
    atoms = tuple(
        Atom("A", number, "HIS", name, name[0], False)
        for number in range(1, len(chain.residues) + 1)
        for name in names
    )
    coordinates = np.zeros((len(atoms), 3), dtype=np.float32)
    sites = (row for row in mmcif_lines((chain,), atoms, coordinates) if row.startswith("ATOM "))
    assert any(row.startswith("ATOM 100010 N NE2 . HIS A 1 10001 ? ") for row in sites)


def test_gemmi_reads_cyclic_copies_nucleic_acids_and_ligands():
    gemmi = pytest.importorskip("gemmi")
    pytest.importorskip("rdkit")
    target = Complex(
        [Protein("A[MSE]G", cyclic=True, copies=2), RNA("GU"), DNA("AT"), Ligand(smiles="CCO")],
        sym=2,
    )
    features = prepare_features(
        target,
        alignments=load_alignments(target),
        compress_target=None,
        device=torch.device("cpu"),
        smiles_rng=random.Random(42),
        mesh=None,
    )
    shape = (features["n_tokens"], target.sym, DENSE_ATOMS, 3)
    dense = np.random.default_rng(7).standard_normal(shape, dtype=np.float32)
    atoms, coordinates = export_atoms(dense, features["asu_atoms"])
    chains = tuple(features["chains"]) * target.sym
    text = "".join(mmcif_lines(chains, atoms, coordinates))
    block = gemmi.cif.read_string(text).sole_block()
    structure = gemmi.make_structure_from_block(block)
    model = structure[0]
    assert model.count_atom_sites() == len(atoms)
    assert list(block.find_values("_entity_poly_seq.mon_id")) == [
        "ALA",
        "MSE",
        "GLY",
        "G",
        "U",
        "DA",
        "DT",
    ]
    assert [list(entity.subchains) for entity in structure.entities] == [
        ["A", "B", "F", "G"],
        ["C", "H"],
        ["D", "I"],
        ["E", "J"],
    ]
    assert [link.partner1.chain_name for link in structure.connections] == ["A", "B", "F", "G"]
    for link in structure.connections:
        assert link.partner1.chain_name == link.partner2.chain_name
        assert model.find_cra(link.partner1).atom.name == "C"
        assert model.find_cra(link.partner2).atom.name == "N"

    rows = list(model.all())
    assert [row.atom.name for row in rows] == [atom.atom_name for atom in atoms]
    assert [row.residue.name for row in rows] == [atom.res_name for atom in atoms]
    xyz = [list(row.atom.pos) for row in rows]
    np.testing.assert_allclose(xyz, coordinates, atol=0.000501, rtol=0)
