"""Inspect feature values without loading the denoiser or checkpoint."""

import random

import numpy as np
import pytest
import torch

from opencomplex2.chemistry import modified_template
from opencomplex2.constants import ATOM_TO_SLOT
from opencomplex2.features import prepare_features
from opencomplex2.inputs import DNA, RNA, Complex, Ligand, Protein
from opencomplex2.msa import load_alignments
from opencomplex2.randomness import preserve_randomness


def _prepare(target, *, compress_target=None, alignments=None):
    return prepare_features(
        target,
        alignments=alignments or load_alignments(target),
        compress_target=compress_target,
        device=torch.device("cpu"),
        smiles_rng=random.Random(42),
        mesh=None,
    )


def letters(tensor):
    return ["".join(map(chr, row)) for row in tensor[..., 0].tolist()]


def test_entity_columns_and_paired_rna_with_insertions(tmp_path):
    a = tmp_path / "a.a3m"
    a.write_text("# comment\n>query\nA.C\x00>hit\naAaaG\n")
    b = tmp_path / "b.a3m"
    b.write_text(">query\nG\nU\n>hit\nG-" + "b" * 40 + "\n")
    pair = tmp_path / "pair.a3m"
    pair.write_text(">query\nACGU\n>pair\n-CaAU\n")
    target = Complex([Protein("AC", copies=2, a3m=a), DNA("T"), RNA("GU", a3m=b)], paired_a3m=pair)
    features = _prepare(target)
    assert features["entity_id"].tolist() == [0, 0, 0, 0, 1, 2, 2]
    assert features["unpaired_mask"][0].tolist() == [True] * 4 + [False] * 3
    unpaired, paired = features["msa_unpaired"], features["msa_paired"]
    assert letters(unpaired["msa"]) == ["ACAC.gu", "AGAG.g-"]
    assert letters(paired["msa"]) == ["ACAC.gu", "-C-C.au"]
    assert unpaired["ins"][0].count_nonzero() == 0
    assert unpaired["ins"][1, :, 0].tolist() == [3, 2, 3, 2, 0, 0, 32]
    assert paired["ins"][1, :, 0].tolist() == [0, 1, 0, 1, 0, 1, 0]
    assert paired["cmp"][1, :, 0].tolist() == [0, 1, 0, 1, 0, 0, 1]
    assert paired["msa"][:, :, 1].count_nonzero() == 0


def test_paired_columns_expand_under_symmetry_and_skip_non_msa_chains(tmp_path):
    path = tmp_path / "pair.a3m"
    target = Complex(
        [DNA("A"), Protein("AC", copies=2), Ligand(smiles="CCO")], sym=2, paired_a3m=path
    )
    path.write_text(">query\nACAC\n")
    alignments = load_alignments(target)
    assert alignments.paired_columns == [1, 2, 3, 4]
    assert alignments.chain_entities == [0, 1, 2, 3]
    path.write_text(">query\nACAG\n")
    with pytest.raises(ValueError, match="Paired A3M query"):
        load_alignments(target)
    with pytest.raises(ValueError, match="protein or RNA"):
        load_alignments(Complex([DNA("GT")], paired_a3m=path))


def test_rows_are_reused_but_sampled_afresh_each_time(tmp_path):
    path = tmp_path / "deep.a3m"
    query = ">query\nAG\n"
    path.write_text(query + "".join(f">row{i}\nA{chr(65 + i % 20)}\n" for i in range(600)))
    target = Complex([Protein("AG", a3m=path)], paired_a3m=path)
    alignments = load_alignments(target)
    path.write_text(query)
    with preserve_randomness(torch.device("cpu")):
        np.random.seed(17)
        expected = np.random.RandomState(17)
        for _ in range(2):
            features = _prepare(target, alignments=alignments)
            for key in ["msa_unpaired", "msa_paired"]:
                selected = expected.permutation(600)[:511]
                track = features[key]["msa"]
                assert track.shape == (512, 2, 2)
                assert track[1:, 1, 0].tolist() == (65 + selected % 20).tolist()
    refreshed = _prepare(target)
    for key in ["msa_unpaired", "msa_paired"]:
        assert letters(refreshed[key]["msa"]) == ["AG"]


def test_modified_residue_and_backbone_compression_preserve_cyclic_endpoints():
    target = Complex([Protein("ACD[MSE]FGH", cyclic=True)])
    with preserve_randomness(torch.device("cpu")):
        random.seed(3)
        features = _prepare(target, compress_target=1)
    assert features["n_tokens"] == 12  # A, CD, eight MSE atoms, FG, H
    assert features["chains"][0].cyclic and len(features["chains"][0].residues) == 7
    assert features["single_atom"].tolist() == [False] * 2 + [True] * 8 + [False] * 2
    sites = features["asu_atoms"][0]
    # The frame begins with CA, but the exported residue begins with N.
    assert [site.atom_name for site in sites if site.res_id == 1] == ["N", "CA", "C", "O", "CB"]
    assert [site.atom_name for site in sites if site.res_id == 4] == [
        "N",
        "CA",
        "C",
        "O",
        "CB",
        "CG",
        "SE",
        "CE",
    ]
    assert (11, 0, 2, 1) in features["motif_bonds"]
    assert (1, 1, 2, 17) in features["motif_bonds"]
    assert letters(features["msa_unpaired"]["seq"]) == ["AC" + "M" * 8 + "FH"]
    assert features["msa_paired"]["seq"][0, [1, 10], 1].tolist() == [ord("D"), ord("G")]
    assert torch.equal(features["dense_exists"].bool(), features["atom_indices"] >= 0)


def test_polymer_links_and_anchor_channels_use_the_correct_atom_slots():
    features = _prepare(Complex([Protein("A[ALY]G"), RNA("AC"), DNA("AT")]))
    sites = {(atom.token, atom.slot): atom for chain in features["asu_atoms"] for atom in chain}
    links = []
    for i, j, slot_i, slot_j in features["motif_bonds"]:
        source, dest = sites[i, slot_i], sites[j, slot_j]
        if source.res_id < dest.res_id:
            links.append((source.atom_name, dest.atom_name))
    assert links == [("C", "N"), ("C", "N"), ("O3'", "P"), ("O3'", "P")]
    ca = ATOM_TO_SLOT["CA"] * 4 + 3
    sugar = ATOM_TO_SLOT["C1'"] * 4 + 3
    assert features["anchor_ch"].tolist() == [ca] + [3] * 12 + [ca] + [sugar] * 4


def test_cached_modified_template_contains_only_immutable_values():
    template = modified_template("ALY")
    assert template.graph.atoms[template.head].name == "N"
    assert template.graph.atoms[template.tail].name == "C"
    assert isinstance(template.graph.atoms, tuple)
    assert isinstance(template.graph.bonds, tuple)


def test_large_assembly_keeps_only_asymmetric_unit_atoms_in_features():
    target = Complex([RNA("G", copies=80)], sym=60)
    features = _prepare(target)
    # 110,400 exported atoms require only 80 tokens prior to symmetry expansion.
    assert features["n_tokens"] == len(features["asu_atoms"]) == 80
    assert features["count"].tolist() == [60] * 80
    assert target.sym * sum(map(len, features["asu_atoms"])) == 110_400
    assert features["bonds"].shape == (80, 80)


def test_unpaired_attention_separates_more_than_255_entities():
    # Global symmetry gives each input copy its own entity and one MSA column here.
    features = _prepare(Complex([Protein("A", copies=256)], sym=2))
    assert features["entity_id"].tolist() == list(range(256))
    assert torch.equal(features["unpaired_mask"], torch.eye(256, dtype=torch.bool))


@pytest.mark.parametrize(
    ("smiles", "names"),
    [
        ("NCC#N", ("N", "C", "C1", "N1")),
        ("[H]OC(Cl)CCl", ("O", "C", "Cl", "C1", "Cl1")),
        ("[Na+].CC(=O)[O-]", ("Na", "C", "C1", "O", "O1")),
    ],
)
def test_ligand_input_order_survives_compression_and_copies(smiles, names):
    pytest.importorskip("rdkit")
    ligand = Ligand(smiles=smiles, copies=2)
    assert ligand.heavy_atom_names == names
    target = Complex([Protein("GAGG"), ligand])
    for budget in (None, 1):
        features = _prepare(target, compress_target=budget)
        for chain in features["asu_atoms"][1:]:
            assert tuple(site.atom_name for site in chain) == names
            assert tuple(site.order for site in chain) == tuple(range(len(names)))


def test_ligand_copies_share_atom_order_but_have_distinct_entity_ids():
    pytest.importorskip("rdkit")
    features = _prepare(Complex([Ligand(smiles="CCO", copies=2)]))
    assert features["entity_id"].tolist() == [0, 0, 0, 1, 1, 1]
    for chain in features["asu_atoms"]:
        assert [site.atom_name for site in chain] == ["C", "C1", "O"]
    assert features["bonds"][0, 1] == features["bonds"][1, 0] == 1
