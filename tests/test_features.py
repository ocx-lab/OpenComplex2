"""Inspect feature values without loading the denoiser or checkpoint."""

import random

import numpy as np
import pytest
import torch

from opencomplex2.features import prepare_features
from opencomplex2.inputs import DNA, RNA, Complex, Ligand, Protein
from opencomplex2.msa import load_alignments
from opencomplex2.randomness import preserve_randomness


def features(target, *, compress_target=None, alignments=None):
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
    a.write_text("# comment\n>query\nAxC\x00>hit\naAaaG\n")
    b = tmp_path / "b.a3m"
    b.write_text(">query\nG\nU\n>hit\nG-" + "b" * 40 + "\n")
    pair = tmp_path / "pair.a3m"
    pair.write_text(">query\nACGU\n>pair\n-CaAU\n")
    target = Complex([Protein("AC", copies=2, a3m=a), DNA("T"), RNA("GU", a3m=b)], paired_a3m=pair)
    feats = features(target)
    assert feats["entity_id"].tolist() == [0, 0, 0, 0, 1, 2, 2]
    assert feats["unpaired_mask"][0].tolist() == [True] * 4 + [False] * 3
    unpaired, paired = feats["msa_unpaired"], feats["msa_paired"]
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
            feats = features(target, alignments=alignments)
            for key in ["msa_unpaired", "msa_paired"]:
                selected = expected.permutation(600)[:511]
                track = feats[key]["msa"]
                assert track.shape == (512, 2, 2)
                assert track[1:, 1, 0].tolist() == (65 + selected % 20).tolist()
    refreshed = features(target)
    for key in ["msa_unpaired", "msa_paired"]:
        assert letters(refreshed[key]["msa"]) == ["AG"]


def test_modified_residue_and_backbone_compression_preserve_cyclic_endpoints():
    target = Complex([Protein("ACD[MSE]FGH", cyclic=True)])
    with preserve_randomness(torch.device("cpu")):
        random.seed(3)
        feats = features(target, compress_target=1)
    assert feats["n_tokens"] == 12  # A, CD, eight MSE atoms, FG, H
    assert feats["chains"][0].cyclic and len(feats["chains"][0].residues) == 7
    assert feats["single_atom"].tolist() == [False] * 2 + [True] * 8 + [False] * 2
    sites = feats["asu_atoms"][0]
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
    assert (11, 0, 2, 1) in feats["motif_bonds"]
    assert (1, 1, 2, 17) in feats["motif_bonds"]
    assert letters(feats["msa_unpaired"]["seq"]) == ["AC" + "M" * 8 + "FH"]
    assert feats["msa_paired"]["seq"][0, [1, 10], 1].tolist() == [ord("D"), ord("G")]
    assert torch.equal(feats["dense_exists"].bool(), feats["atom_indices"] >= 0)


def test_large_assembly_keeps_only_asymmetric_unit_atoms_in_features():
    target = Complex([RNA("G", copies=80)], sym=60)
    feats = features(target)
    # 110,400 exported atoms require only 80 tokens prior to symmetry expansion.
    assert feats["n_tokens"] == len(feats["asu_atoms"]) == 80
    assert feats["count"].tolist() == [60] * 80
    assert target.sym * sum(map(len, feats["asu_atoms"])) == 110_400
    assert feats["bonds"].shape == (80, 80)


def test_unpaired_attention_separates_more_than_255_entities():
    # Global symmetry gives each input copy its own entity and one MSA column here.
    feats = features(Complex([Protein("A", copies=256)], sym=2))
    assert feats["entity_id"].tolist() == list(range(256))
    assert torch.equal(feats["unpaired_mask"], torch.eye(256, dtype=torch.bool))


def test_ligand_copies_share_atom_order_but_have_distinct_entity_ids():
    pytest.importorskip("rdkit")
    feats = features(Complex([Ligand(smiles="CCO", copies=2)]))
    assert feats["entity_id"].tolist() == [0, 0, 0, 1, 1, 1]
    for chain in feats["asu_atoms"]:
        assert [site.atom_name for site in chain] == ["C", "C1", "O"]
    assert feats["bonds"][0, 1] == feats["bonds"][1, 0] == 1
