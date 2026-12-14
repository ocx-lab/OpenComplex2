"""End-to-end searches against small local FASTA fixtures."""

import hashlib
import random
from pathlib import Path

import pytest

from opencomplex2.inputs import RNA, Complex, Protein
from opencomplex2.msa import MSASearch, load_alignments

pytest.importorskip("hmmer")


def _synthetic_sequence(seed, alphabet="ACDEFGHIKLMNPQRSTVWY", length=60):
    return "".join(random.Random(seed).choices(alphabet, k=length))


def test_hmmer_search_protein_writes_default_a3m_subdir_and_reuses_cache(tmp_path, monkeypatch):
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


def test_hmmer_search_builds_paired_a3m_from_taxonomy(tmp_path):
    lmdb = pytest.importorskip("lmdb")
    import numpy as np

    seq_a = _synthetic_sequence(42)
    seq_b = _synthetic_sequence(43)
    msa_path = tmp_path / "msa_db"
    msa_path.mkdir()
    (msa_path / "uniref90_hits.fasta").write_text(
        f">UniRef90_A1\n{seq_a}\n"
        f">UniRef90_A2\nA{seq_a[1:]}\n"
        f">UniRef90_B1\n{seq_b}\n"
        f">UniRef90_ONLY_A\n{seq_a[:50]}AAAAAAAAAA\n"
    )
    lineages = np.zeros((1000, 8), dtype=np.int32)
    lineages[100] = [2, 2, 2, 2, 2, 2, 10, 100]
    lineages[200] = [2, 2, 2, 2, 2, 2, 20, 200]
    np.savez_compressed(msa_path / "taxonomy_all.npz", results=lineages)

    env = lmdb.open(str(msa_path / "taxonomy.mdb"), subdir=False, map_size=1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(b"UniRef100_A1", b"100")
        txn.put(b"UniRef100_A2", b"100")
        txn.put(b"UniRef100_B1", b"100")
        txn.put(b"UniRef100_ONLY_A", b"200")
    env.close()

    target = Complex([Protein(seq_a), Protein(seq_b)])
    assert MSASearch(msa_path=msa_path).complete(target).paired_a3m is None
    search = MSASearch(msa_path=msa_path, pair=True)
    completed = search.complete(target)
    assert completed.paired_a3m is not None
    assert Path(completed.paired_a3m).parent == msa_path / "a3m" / "paired"
    alignments = load_alignments(completed)
    assert alignments.paired is not None
    assert alignments.paired.letters.shape == (2, len(seq_a) + len(seq_b))
    # Higher-identity hit A1 (not A2) should be chosen for species 100.
    paired_lines = Path(completed.paired_a3m).read_text().splitlines()
    assert paired_lines[2] == ">taxid_100"
    assert paired_lines[3] == seq_a + seq_b

    cache = MSASearch(cache_dir=search.cache_dir, pair=True)
    assert cache.complete(target) == completed
    assert search.complete(completed) == completed

    # Updating a cached unpaired hit must invalidate the corresponding paired file.
    first = Path(completed.chains[0].a3m)
    first.write_text(f">query\n{seq_a}\n>1|UniRef90_A1/1-60\n{seq_a}\n")
    renumbered = search.complete(target)
    assert renumbered.paired_a3m != completed.paired_a3m
    assert Path(renumbered.paired_a3m).read_text().splitlines() == paired_lines

    first.write_text(f">query\n{seq_a}\n")
    with pytest.raises(FileNotFoundError):
        cache.complete(target)
    updated = search.complete(target)
    assert updated.paired_a3m != completed.paired_a3m
    assert len(Path(updated.paired_a3m).read_text().splitlines()) == 2

    tax = msa_path / "taxonomy_all.npz"
    tax.write_bytes(b"")
    # A cache hit works with the taxonomy offline, while a fresh pairing needs a valid table.
    assert search.complete(target) == updated
    broken = MSASearch(msa_path=msa_path, cache_dir=tmp_path / "new", pair=True)
    with pytest.raises(ValueError, match="taxonomy"):
        broken.complete(Complex(completed.chains))
    assert not list((broken.cache_dir / "paired").glob("*.a3m"))
