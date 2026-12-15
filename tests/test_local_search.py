"""Local searches and species pairing with small, synthetic databases."""

import hashlib
import random
from pathlib import Path

import numpy as np
import pytest

from opencomplex2.inputs import RNA, Complex, Protein
from opencomplex2.msa import MSASearch, load_alignments


def _synthetic_sequence(seed, alphabet="ACDEFGHIKLMNPQRSTVWY", length=60):
    return "".join(random.Random(seed).choices(alphabet, k=length))


def test_hmmer_search_protein_writes_default_a3m_subdir_and_reuses_cache(tmp_path, monkeypatch):
    pytest.importorskip("hmmer")
    import opencomplex2.msa as msa_mod

    seq = _synthetic_sequence(42)
    msa_path = tmp_path / "msa_db"
    msa_path.mkdir()
    (msa_path / "sbfd_hits.fasta").write_text(
        f">UniRef90_HIT1 desc\n{seq[:10]}AA{seq[10:30]}{seq[32:]}\n"
        f">UniRef90_HIT2 partial\n{seq[5:55]}\n"
    )

    search = MSASearch(msa_path=msa_path)
    assert search.cache_dir == msa_path / "a3m"
    completed = search.complete(Protein(seq))
    digest = hashlib.sha256(seq.encode("ascii")).hexdigest()
    expected_path = msa_path / "a3m" / "protein" / f"{digest}.a3m"
    assert completed.a3m == expected_path
    assert expected_path.is_file()

    alignments = load_alignments(Complex([completed]))
    rows = alignments.entities[0].rows
    assert rows is not None and len(rows.letters) == 3
    text = expected_path.read_text()
    assert ">UniRef90_HIT1" in text and "aa" in text

    # Subsequent calls must reuse the cached A3M file without invoking HMMER again.
    def _fail(*args, **kwargs):
        raise AssertionError("HMMER should not be called on cache hit")

    monkeypatch.setattr(msa_mod, "_run_hmmer_search", _fail)
    reused = MSASearch(msa_path=msa_path).complete(Protein(seq))
    assert reused.a3m == expected_path


def test_hmmer_search_rna_pads_subregion_and_caches_zero_hits(tmp_path):
    pytest.importorskip("hmmer")
    rna_seq = _synthetic_sequence(15, "ACGU", 100)
    sub = rna_seq[10:91].replace("U", "T")
    msa_path = tmp_path / "msa_db"
    cache_dir = tmp_path / "custom_cache"
    msa_path.mkdir()
    (msa_path / "rf95.fasta").write_text(
        f">URS000001 desc\n{sub[:15]}CCC{sub[15:50]}{sub[52:]}\n>URS000002 exact\n{sub}\n"
    )

    completed = MSASearch(msa_path=msa_path, cache_dir=cache_dir).complete(RNA(rna_seq))
    assert completed.a3m is not None
    assert Path(completed.a3m).parent == cache_dir / "rna"
    alignments = load_alignments(Complex([completed]))
    rows = alignments.entities[0].rows
    assert rows is not None
    assert rows.letters.shape == (3, len(rna_seq))
    assert "ccc" in Path(completed.a3m).read_text()

    # Zero-hit search writes a valid query-only A3M file.
    no_hit_seq = "ACGU" * 15
    with pytest.warns(UserWarning, match="query-only"):
        zero_done = MSASearch(msa_path=msa_path, cache_dir=cache_dir).complete(RNA(no_hit_seq))
    assert zero_done.a3m is not None
    zero_rows = load_alignments(Complex([zero_done])).entities[0].rows
    assert zero_rows is not None and zero_rows.letters.shape == (1, len(no_hit_seq))


@pytest.fixture
def taxonomy(tmp_path):
    lmdb = pytest.importorskip("lmdb")
    lineages = np.zeros((4, 8), dtype=np.int32)
    lineages[1:, 7] = [100, 100, 200]
    np.savez(tmp_path / "taxonomy_all.npz", results=lineages)
    with (
        lmdb.open(str(tmp_path / "taxonomy.mdb"), subdir=False, map_size=1024 * 1024) as env,
        env.begin(write=True) as txn,
    ):
        txn.put(b"UniRef100_A1", b"1")
        txn.put(b"UniRef100_A2", b"1")
        txn.put(b"UniRef100_B1", b"2")
        txn.put(b"UniRef100_ONLY_A", b"3")
        txn.put(b"unknown", b"0")
    return tmp_path


def test_search_and_pairing_share_cached_results(taxonomy):
    pytest.importorskip("hmmer")
    seq_a = _synthetic_sequence(42)
    seq_b = _synthetic_sequence(43)
    (taxonomy / "uniref90_hits.fasta").write_text(f">UniRef90_A1\n{seq_a}\n>UniRef90_B1\n{seq_b}\n")
    target = Complex([Protein(seq_a), Protein(seq_b)])
    assert MSASearch(msa_path=taxonomy).complete(target).paired_a3m is None
    search = MSASearch(msa_path=taxonomy, pair=True)
    completed = search.complete(target)
    assert completed.paired_a3m.parent == search.cache_dir / "paired"
    assert load_alignments(completed).paired.letters.shape == (2, len(seq_a) + len(seq_b))
    cache = MSASearch(cache_dir=search.cache_dir, pair=True)
    assert cache.complete(target) == completed
    assert search.complete(completed) == completed


@pytest.fixture
def supplied(tmp_path):
    first = tmp_path / "first.a3m"
    first.write_text(">query\nACD\n>UniRef90_A2\nA--\n>UniRef90_A1\nAC-\n>UniRef90_ONLY_A\nACD\n")
    second = tmp_path / "second.a3m"
    second.write_text(">query\nGHT\n>UniRef90_B1\nG-T\n")
    return Complex([Protein("ACD", a3m=first), Protein("GHT", a3m=second)])


def test_pairing_maps_distinct_ids_to_one_species_and_selects_the_best_hits(taxonomy, supplied):
    search = MSASearch(msa_path=taxonomy, pair=True)
    completed = search.complete(supplied)
    # A2 comes first, A1 matches better, and ONLY_A lacks a partner.
    assert completed.paired_a3m.read_text().splitlines() == [
        ">query",
        "ACDGHT",
        ">taxid_100",
        "AC-G-T",
    ]


def test_paired_cache_tracks_content_and_can_replay_without_taxonomy(taxonomy, supplied):
    search = MSASearch(msa_path=taxonomy, pair=True)
    cached = MSASearch(cache_dir=search.cache_dir, pair=True)
    initial = search.complete(supplied)
    first = supplied.chains[0].a3m
    first.write_text(">query\nACD\n>1|UniRef90_A1/1-3\nAC-\n")
    renumbered = search.complete(supplied)
    assert renumbered.paired_a3m != initial.paired_a3m
    assert renumbered.paired_a3m.read_bytes() == initial.paired_a3m.read_bytes()

    first.write_text(">query\nACD\n>unknown\nAC-\n>missing\nA--\n")
    with pytest.raises(FileNotFoundError):
        cached.complete(supplied)
    updated = search.complete(supplied)
    assert updated.paired_a3m.read_text().splitlines() == [">query", "ACDGHT"]

    (taxonomy / "taxonomy_all.npz").write_bytes(b"")
    assert search.complete(supplied) == updated
    fresh = MSASearch(msa_path=taxonomy, cache_dir=taxonomy / "new", pair=True)
    with pytest.raises(ValueError, match="taxonomy"):
        fresh.complete(supplied)
    assert not list(fresh.cache_dir.rglob("*.a3m"))


@pytest.mark.parametrize("value", [b"broken", b"4", b"1,broken", b""])
def test_invalid_taxonomy_record_does_not_publish_a_cache(taxonomy, supplied, value):
    import lmdb

    with (
        lmdb.open(str(taxonomy / "taxonomy.mdb"), subdir=False) as env,
        env.begin(write=True) as txn,
    ):
        txn.put(b"UniRef100_B1", value)
    search = MSASearch(msa_path=taxonomy, pair=True)
    with pytest.raises(ValueError, match="taxonomy"):
        search.complete(supplied)
    assert not list(search.cache_dir.rglob("*.a3m"))
