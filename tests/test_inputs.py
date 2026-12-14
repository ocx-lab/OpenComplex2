"""Input boundaries, existing alignments and the local hit cache."""

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from opencomplex2.inputs import DNA, RNA, Complex, Ligand, Protein, freeze_target
from opencomplex2.msa import MSASearch, load_alignments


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
    [("", "Empty A3M"), (">q\nAC\n>hit\nA", "row 1 length"), (">q\nAA", "query sequence")],
)
def test_invalid_a3m(content, message, tmp_path):
    path = tmp_path / "bad.a3m"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_alignments(Complex([Protein("AC", a3m=path)]))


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
