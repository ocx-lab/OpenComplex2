"""Input boundaries, existing alignments and the local hit cache."""

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from opencomplex2.chemistry import _smiles_template, parse_smiles
from opencomplex2.inputs import DNA, RNA, Complex, Ligand, Protein, freeze_target
from opencomplex2.msa import MSASearch, load_alignments, sample_alignments


def test_residue_names_follow_one_exported_copy():
    protein = Protein(" ac[mse] ", copies=2, cyclic=True)
    assert protein.residue_names == ("ALA", "CYS", "MSE")
    assert RNA(" acgu ", copies=2).residue_names == ("A", "C", "G", "U")
    assert DNA("acgt").residue_names == ("DA", "DC", "DG", "DT")


def test_ordered_immutable_inputs_and_paths(tmp_path, monkeypatch):
    chains = [Protein(" ac[mse] ", a3m="a.a3m", copies=2), RNA("cg")]
    target = Complex(chains, paired_a3m="pair.a3m", sym=2)
    chains.clear()
    assert target.chains == (Protein("AC[MSE]", a3m="a.a3m", copies=2), RNA("CG"))
    with pytest.raises(FrozenInstanceError):
        target.chains[0].copies = 1
    monkeypatch.chdir(tmp_path)
    request = freeze_target(target)
    assert request.chains[0].a3m == Path.cwd() / "a.a3m"
    assert request.paired_a3m == Path.cwd() / "pair.a3m"
    with pytest.raises(FileNotFoundError, match="a.a3m"):
        load_alignments(request)


@pytest.mark.parametrize(
    "constructor, error, message",
    [
        (lambda: Protein("A", copies=True), TypeError, "copies"),
        (lambda: Protein("A", copies=-1), ValueError, "copies"),
        (lambda: RNA("A", copies=0), ValueError, "copies"),
        (lambda: Protein("A[NLE]", cyclic=True), ValueError, "3 residues"),
        (lambda: Protein("AAAA", cyclic=1), TypeError, "boolean"),
        (lambda: Protein("A[UNK]"), ValueError, "residue"),
        (lambda: Protein("Aß"), ValueError, "ASCII"),
        (lambda: RNA("AGT"), ValueError, "residue"),
        (lambda: Ligand(smiles=" "), ValueError, "smiles"),
        (lambda: Protein("A", a3m=7), TypeError, "a3m"),
        (lambda: Complex([RNA("A")], sym=61), ValueError, "sym"),
        (lambda: Complex([Protein("A")], sym=0), ValueError, "sym"),
        (lambda: Complex([]), ValueError, "chain"),
        (lambda: Complex([Protein("C"), "A"]), TypeError, "chain"),
        (lambda: freeze_target([RNA("A")]), TypeError, "Complex"),
        (lambda: freeze_target("ACGT"), TypeError, "Complex"),
    ],
)
def test_invalid_inputs(constructor, error, message):
    with pytest.raises(error, match=message):
        constructor()


@pytest.mark.parametrize("text", ["CCO label", "CC\tO", "CC\nO", "C\x00N", "C\u200bN"])
def test_smiles_must_be_one_token(text):
    with pytest.raises(ValueError, match="SMILES"):
        Ligand(smiles=text)
    with pytest.raises(ValueError, match="SMILES"):
        parse_smiles(text, seed=1)
    assert Ligand(smiles=" CCO\n").smiles == "CCO"


@pytest.mark.parametrize("legacy", [True, False])
def test_double_bond_stereo_comes_only_from_input(legacy):
    chem = pytest.importorskip("rdkit.Chem")
    previous = chem.GetUseLegacyStereoPerception()
    _smiles_template.cache_clear()
    try:
        chem.SetUseLegacyStereoPerception(legacy)
        for smiles, order in [
            ("CC=CC", 2),
            ("C/C=C/C", 12),
            (r"C/C=C\C", 22),
            # The higher-priority substituent on the right is Cl, not F.
            ("C/C=C(/F)Cl", 22),
            (r"C/C=C(\F)Cl", 12),
        ]:
            graph = parse_smiles(smiles, seed=1)
            assert (1, 2, order) in graph.bonds
            assert parse_smiles(smiles, seed=2) == graph
    finally:
        chem.SetUseLegacyStereoPerception(previous)
        _smiles_template.cache_clear()


@pytest.mark.parametrize("legacy", [True, False])
def test_atom_maps_preserve_ligand_order_and_stereochemistry(legacy):
    chem = pytest.importorskip("rdkit.Chem")
    previous = chem.GetUseLegacyStereoPerception()
    _smiles_template.cache_clear()
    try:
        chem.SetUseLegacyStereoPerception(legacy)
        mapped = "[CH3:5][C@H:4]([OH:2])[CH2:1][CH3:3]"
        assert Ligand(smiles=mapped).heavy_atom_names == ("C", "C1", "O", "C2", "C3")
        graph = parse_smiles(mapped, seed=42)
        assert graph == parse_smiles("C[C@H](O)CC", seed=42)
        assert graph != parse_smiles("C[C@@H](O)CC", seed=42)
        # Two equivalent methyl groups cannot define a stereocentre.
        plain = parse_smiles("CC(O)C", seed=42)
        for label in ("CH", "C@H", "C@@H"):
            symmetric = f"[CH3:1][{label}:2]([OH:3])[CH3:4]"
            assert parse_smiles(symmetric, seed=42) == plain
        assert parse_smiles("[F:1]/[CH:2]=[C:3](/[Cl:5])[Br:4]", seed=42) == parse_smiles(
            "F/C=C(/Cl)Br", seed=42
        )
    finally:
        chem.SetUseLegacyStereoPerception(previous)
        _smiles_template.cache_clear()


def test_only_unspecified_tetrahedral_stereo_is_resampled():
    pytest.importorskip("rdkit")
    smiles = "C/C=C/[C@H](F)C(Cl)Br"
    graphs = [parse_smiles(smiles, seed) for seed in range(1, 17)]
    assert all((1, 2, 12) in graph.bonds for graph in graphs)
    fixed = graphs[0].atoms[3]
    assert not fixed.achiral and all(graph.atoms[3] == fixed for graph in graphs)
    opposite = parse_smiles(smiles.replace("@", "@@"), seed=1)
    assert opposite.atoms[3].type_id != fixed.type_id
    assert len({graph.atoms[5].type_id for graph in graphs}) == 2
    assert parse_smiles(smiles, seed=1) == graphs[0]


def test_long_chain_and_many_copies_share_one_query_in_json(tmp_path):
    path = tmp_path / "large.json"
    path.write_text(json.dumps([{"type": "protein", "seq": "A" * 10_000, "copies": 63}]))
    target = Complex.from_json(path)
    # Resolve the shared input without constructing a quadratic pair tensor.
    alignments = load_alignments(target)
    assert alignments.chain_entities == [0] * 63
    assert len(alignments.entities) == 1
    assert len(alignments.entities[0].residues) == 10_000


def test_json_preserves_chain_order_and_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "subdir" / "input.json"
    config.parent.mkdir()
    config.write_text(
        json.dumps(
            [
                {"type": "RNA", "seq": "CU", "copies": 2, "a3m": "rna.a3m"},
                {"type": "cyclic-protein", "seq": "A[NLE]G"},
                {"type": "smiles", "seq": "CCO"},
                {"type": "dna", "seq": "CT"},
            ]
        )
    )
    target = Complex.from_json(config, sym=2)
    assert target.chains == (
        RNA("CU", a3m="rna.a3m", copies=2),
        Protein("A[NLE]G", cyclic=True),
        Ligand(smiles="CCO"),
        DNA("CT"),
    )
    assert freeze_target(target).chains[0].a3m == Path.cwd() / "rna.a3m"


@pytest.mark.parametrize(
    "entry, error, message",
    [
        ({"type": "protein", "copies": False}, TypeError, "copies"),
        ({"type": "protein", "cyclic": 0}, TypeError, "boolean"),
        ({"type": "rna", "cyclic": True}, ValueError, "cyclization"),
        ({"type": "dna", "a3m": "dna.a3m"}, ValueError, "A3M"),
        ({"type": "other"}, ValueError, "type"),
        ({}, ValueError, "type and seq"),
    ],
)
def test_json_identifies_the_invalid_chain(tmp_path, entry, error, message):
    path = tmp_path / "input.json"
    path.write_text(json.dumps([{"type": "dna", "seq": "A"}, {"seq": "ACG", **entry}]))
    with pytest.raises(error, match=f"chain 2.*{message}"):
        Complex.from_json(path)


def test_complete_reuses_explicit_and_cache_hits_and_keeps_the_input(tmp_path):
    cache = tmp_path / "cache"
    explicit = tmp_path / "protein.a3m"
    explicit.write_text(">query\nACG\n")
    pair = tmp_path / "pair.a3m"
    pair.write_text(">query\nACGAMACG\n")

    def hit(kind, query):
        path = cache / kind / (hashlib.sha256(query.encode()).hexdigest() + ".a3m")
        path.parent.mkdir(parents=True)
        path.write_text(f">query\n{query}\n")
        return path

    modified = hit("protein", "AM")
    rna = hit("rna", "ACG")
    target = Complex(
        [Protein("ACG"), Protein("ACG", a3m=explicit), Protein("a[mse]"), RNA("acg"), DNA("G")],
        paired_a3m=pair,
    )
    search = MSASearch(cache_dir=cache)
    complete = search.complete(target)
    assert target.chains[0].a3m is None
    assert complete.chains == (
        Protein("ACG", a3m=explicit),
        Protein("ACG", a3m=explicit),
        Protein("A[MSE]", a3m=modified),
        RNA("ACG", a3m=rna),
        DNA("G"),
    )
    assert complete.paired_a3m == pair
    assert search.complete(RNA("ACG")) == RNA("ACG", a3m=rna)
    rna.write_text(">query\nGGG\n")
    with pytest.raises(ValueError, match="query sequence"):
        search.complete(target)


def test_supplied_only_never_creates_the_cache(tmp_path):
    supplied = tmp_path / "supplied.a3m"
    supplied.write_text(">query\nG\n")
    cache = tmp_path / "no-cache"
    target = Complex([RNA("G", a3m=supplied), DNA("T"), Ligand(smiles="CCO")])
    assert MSASearch(cache_dir=cache).complete(target) == target
    assert not cache.exists()


def test_same_entity_allows_file_aliases_but_rejects_conflicts(tmp_path):
    path = tmp_path / "a.a3m"
    path.write_text(">query\nAG\n")
    alias = tmp_path / "alias.a3m"
    alias.symlink_to(path)
    chains = [Protein("ag", a3m=path), Protein("AG", a3m=alias)]
    assert load_alignments(Complex(chains)).chain_entities == [0, 0]
    other = tmp_path / "other.a3m"
    other.write_bytes(path.read_bytes())
    chains.append(Protein("AG", a3m=other))
    with pytest.raises(ValueError, match="Conflicting A3M"):
        load_alignments(Complex(chains))
    assert load_alignments(Complex(chains, sym=2)).chain_entities == [0, 1, 2]


@pytest.mark.parametrize(
    "content, message",
    [
        ("", "Empty A3M"),
        ("AC\n>q\nAC", "header"),
        (">q\nAC\n>hit\nA", "row 1 length"),
        (">q\nAA", "query sequence"),
        (">q\nAxC", "query sequence.*uppercase"),
        (">q\nACeeee", "query sequence.*uppercase"),
        (">q\nA?C", "row 0.*invalid sequence character"),
        (">q\nAC\n>hit\nA1C", "row 1.*invalid sequence character"),
        (">q\nAC\n>hit\nA C", "row 1.*invalid sequence character"),
        (">q\nAC\n>hit\nAéC", "row 1.*invalid sequence character"),
    ],
)
def test_invalid_a3m(content, message, tmp_path):
    path = tmp_path / "bad.a3m"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_alignments(Complex([Protein("AC", a3m=path)]))


def test_paired_a3m_rejects_lowercase_query_insertions(tmp_path):
    path = tmp_path / "pair.a3m"
    path.write_text(">q\nACg\nGU\n>hit\nACgGU\n")
    with pytest.raises(ValueError, match="query sequence.*uppercase"):
        load_alignments(Complex([Protein("AC"), RNA("GU")], paired_a3m=path))


def test_compact_a3m_handles_padding_wrapping_and_long_insertions(tmp_path):
    path = tmp_path / "wrapped.a3m"
    path.write_bytes(
        ("# header\r\n>查询\r\nA.C\r\nD\x00>séquence\n.aAb.c-\nD" + "d" * 256).encode()
    )
    alignments = load_alignments(Complex([Protein("ACD", a3m=path)], paired_a3m=path))
    rows = alignments.paired
    assert rows is not None and rows is alignments.entities[0].rows
    assert all(array.dtype == np.uint8 and not array.flags.writeable for array in rows)
    assert rows.letters.tobytes() == b"ACDA-D"
    assert rows.insertions.tolist() == [[0, 0, 0], [3, 2, 32]]
    paired, unpaired, groups = sample_alignments(alignments)
    for track in (paired, unpaired):
        assert all(array.dtype == np.uint8 for array in track)
        assert np.array_equal(track.letters, rows.letters)
        assert np.array_equal(track.insertions, rows.insertions)
    assert groups.dtype == np.int64


def test_symmetric_entities_resolve_missing_alignment_independently(tmp_path):
    first, second = tmp_path / "first.a3m", tmp_path / "second.a3m"
    for path in (first, second):
        path.write_text(">query\nAC\n")
    chains = [Protein("AC", a3m=first), Protein("AC", a3m=second), Protein("AC")]
    target = Complex(chains, sym=2)
    search = MSASearch(cache_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        search.complete(target)
    cached = tmp_path / "protein" / (hashlib.sha256(b"AC").hexdigest() + ".a3m")
    cached.parent.mkdir()
    cached.write_text(">query\nAC\n>hit\nA-\n")
    completed = search.complete(target)
    assert completed.chains == (*chains[:2], Protein("AC", a3m=cached))


def test_msa_search_requires_path_and_validates_databases(tmp_path):
    with pytest.raises(ValueError, match="msa_path"):
        MSASearch()
    with pytest.raises(FileNotFoundError, match="protein sequence databases"):
        MSASearch(msa_path=tmp_path).complete(Protein("ACDEFGHIK"))
    assert not (tmp_path / "a3m").exists()
