"""Check symmetry-copy assignment and physical bond diagnostics."""

import random
from itertools import product

import numpy as np
import pytest
import torch

from opencomplex2 import InferenceOptions, solver
from opencomplex2.constants import DENSE_ATOMS, GEOM_DIM
from opencomplex2.features import prepare_features
from opencomplex2.inputs import Complex, Protein
from opencomplex2.msa import load_alignments


def _protein(sequence, *, copies=1, budget=None):
    target = Complex([Protein(sequence)], sym=copies)
    return prepare_features(
        target,
        alignments=load_alignments(target),
        compress_target=budget,
        device=torch.device("cpu"),
        smiles_rng=random.Random(42),
        mesh=None,
    )


def _rotations(group, copies):
    return solver._point_group_rotations(group, copies, torch.device("cpu")).numpy()


def test_c2_proline_closes_in_both_exported_chains(monkeypatch):
    features = _protein("P", copies=2)
    slots = {a.atom_name: a.slot for a in features["asu_atoms"][0]}
    # The pentagon has 1.5 Å edges but CG lies closer to the other copy's CD.
    angle = np.arange(5) * 2 * np.pi / 5
    radius = 1.5 / (2 * np.sin(np.pi / 5))
    ring = radius * np.stack((np.cos(angle), np.sin(angle), np.zeros(5)), axis=1)
    ring[:, 0] += radius * np.cos(np.pi / 5) + 0.685
    atoms = dict(zip(("CA", "N", "CD", "CG", "CB"), ring, strict=True))
    atoms["C"] = atoms["CA"] + [1.5, 0, 0]
    atoms["O"] = atoms["C"] + [0, 1.25, 0]
    orbit = np.zeros((1, 2, DENSE_ATOMS, 3), dtype=np.float32)
    rotations = _rotations("C", 2)
    for name, slot in slots.items():
        orbit[0, :, slot] = rotations @ atoms[name]
    exchanged = orbit.copy()
    exchanged[0, :, slots["CD"]] = orbit[0, ::-1, slots["CD"]]
    broken = exchanged[0, :, slots["CD"]] - exchanged[0, :, slots["N"]]
    np.testing.assert_allclose(np.linalg.norm(broken, axis=-1), 3.417, atol=0.001)
    monkeypatch.setattr(solver, "_solve_single_start", lambda *_: (torch.from_numpy(exchanged), 0))
    result = solver.reconstruct(
        torch.ones((1, 1, GEOM_DIM)),
        features,
        request_seed=7,
        sample_index=0,
        sp_size=1,
        spread=30,
        sampling_options=InferenceOptions(),
    )
    assert result.metrics.valid_bonds_ratio == 1.0
    for chain in ("A", "B"):
        xyz = {
            atom.atom_name: coord
            for atom, coord in zip(result.atoms, result.coordinates, strict=True)
            if atom.chain_id == chain
        }
        assert np.linalg.norm(xyz["CD"] - xyz["N"]) == pytest.approx(1.5)
        for name, slot in slots.items():
            np.testing.assert_array_equal(xyz[name], orbit[0, int(chain == "B"), slot])


@pytest.mark.parametrize(("group", "copies"), [("C", 2), ("C", 3), ("D", 6), ("T", 12), ("O", 24)])
def test_fused_rings_match_exhaustive_assignment(group, copies):
    # Positions on symmetry axes create tied assignments. The first five
    # edges are two fused triangles, the last completes a tetrahedron.
    xyz = np.array([[1, -2, 1], [0, 0, -1], [-2, -2, -2], [1, 1, 0]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3), (0, 2)]
    rotations = _rotations(group, copies)
    orbit = np.einsum("gab,ib->iga", rotations, xyz)[:, :, None]
    # The last atom fixes the arbitrary overall rotation.
    choices = np.array([(*p, 0) for p in product(range(copies), repeat=3)])
    candidates = orbit[np.arange(4), choices, 0]
    for count in (5, 6):
        i, j = np.asarray(edges[:count]).T
        best = np.square(candidates[:, i] - candidates[:, j]).sum((1, 2)).min()
        bonds = [(a, b, 0, 0) for a, b in edges[:count]]
        ordered, _ = solver._assign_symmetric_copies(orbit, bonds, rotations)
        scores = np.square(ordered[i] - ordered[j]).sum((0, 2, 3))
        np.testing.assert_allclose(scores, best, atol=1e-5)
        expected = np.einsum("gab,ib->iga", rotations, ordered[:, 0, 0])
        np.testing.assert_allclose(ordered[:, :, 0], expected, atol=1e-6)
        for before, after in zip(orbit, ordered, strict=True):
            assert sorted(map(tuple, before[:, 0])) == sorted(map(tuple, after[:, 0]))


def test_icosahedral_copy_order():
    rotations = _rotations("I", 60)
    xyz = np.array([[30, 12, 17], [31.5, 12, 17], [33, 12, 17]])
    shifted = np.einsum("iab,ib->ia", rotations[[1, 2, 0]], xyz)
    orbit = np.einsum("gab,ib->iga", rotations, shifted)[:, :, None]
    ordered, ratio = solver._assign_symmetric_copies(orbit, [(0, 1, 0, 0), (1, 2, 0, 0)], rotations)
    np.testing.assert_allclose(
        ordered[:, :, 0], np.einsum("gab,ib->iga", rotations, xyz), atol=1e-5
    )
    assert ratio == 1.0


def test_overlapping_rings_report_short_bonds_from_final_assignment():
    # Each input ring has 1.5 Å edges. Copies near the axis can introduce
    # shorter edges during assignment. Check the diagnostic independently.
    rotations = _rotations("C", 2)
    angle = np.arange(5) * 2 * np.pi / 5
    radius = 1.5 / (2 * np.sin(np.pi / 5))
    ring = radius * np.stack((np.sin(angle), np.zeros(5), np.cos(angle)), axis=1)
    orbit = np.einsum("gab,ib->iga", rotations, ring + [-0.25, 0.25, 0])[:, :, None]
    bonds = [(i, (i + 1) % 5, 0, 0) for i in range(5)]
    ordered, ratio = solver._assign_symmetric_copies(orbit, bonds, rotations)
    lengths = np.linalg.norm(ordered - np.roll(ordered, 1, axis=0), axis=-1)
    assert ratio == np.mean((1 <= lengths) & (lengths <= 2))


def test_incompatible_cycle_counts_only_final_bonds():
    # Each edge can be made 1.5 Å in isolation. Only two can be short together.
    rotations = _rotations("C", 2)
    angle = np.arange(3) * np.pi / 3
    xyz = 1.5 * np.stack((np.cos(angle), np.sin(angle), np.zeros(3)), axis=1)
    orbit = np.einsum("gab,ib->iga", rotations, xyz)[:, :, None]
    bonds = [(0, 1, 0, 0), (1, 2, 0, 0), (2, 0, 0, 0)]
    ordered, ratio = solver._assign_symmetric_copies(orbit, bonds, rotations)
    lengths = np.linalg.norm(ordered - np.roll(ordered, 1, axis=0), axis=-1)
    assert ratio == np.mean((1 <= lengths) & (lengths <= 2)) == 2 / 3


@pytest.mark.parametrize("budget", [None, 1])
def test_bond_counts_do_not_depend_on_compression(budget):
    features = _protein("AG", budget=budget)
    if budget is None:
        assert features["bonds"].tolist() == [[0, 1], [4, 0]]
    coords = np.zeros((features["n_tokens"], 1, DENSE_ATOMS, 3))
    positions = {
        "CA": [0, 0, 0],
        "C": [1.5, 0, 0],
        "N": [-1.5, 0, 0],
        "O": [1.5, 1.25, 0],
        "CB": [0, 0, 1.5],
    }
    for atom in features["asu_atoms"][0]:
        # The first CA is at the origin. Only the peptide C-N is too long.
        offset = np.array([6 * (atom.res_id - 1), 0, 0])
        coords[atom.token, 0, atom.slot] = positions[atom.atom_name] + offset
    assert len(features["motif_bonds"]) == 8
    _, ratio = solver._assign_symmetric_copies(coords, features["motif_bonds"], _rotations("C", 1))
    assert ratio == 7 / 8


def test_duplicate_edges_count_once_after_copy_assignment():
    rotations = _rotations("C", 3)
    points = np.array([[10.0, 0, 0], [11.5, 0, 0], [13.0, 0, 0]])
    coords = np.einsum("gab,ib->iga", rotations, points)[:, :, None]
    coords[1] = np.roll(coords[1], 1, axis=0)
    bonds = [(0, 1, 0, 0), (1, 0, 0, 0), (1, 2, 0, 0), (0, 2, 0, 0)]
    ordered, ratio = solver._assign_symmetric_copies(coords, bonds, rotations)
    assert ratio == 2 / 3
    np.testing.assert_allclose(np.linalg.norm(np.diff(ordered, axis=0), axis=-1), 1.5, atol=1e-6)
