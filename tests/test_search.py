"""Exercise search, validation and cache publication without external tools."""

import hashlib
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import create_autospec

import pytest

from opencomplex2 import DNA, RNA, Complex, Ligand, MSASearch, Protein, msa


@pytest.fixture
def hmmer(monkeypatch):
    run = create_autospec(msa._run_hmmer_search)
    monkeypatch.setattr(msa, "_run_hmmer_search", run)
    return run


def test_concurrent_misses_share_one_search(tmp_path, hmmer):
    (tmp_path / "sbfd_hits.fasta").touch()
    hmmer.return_value = [("hit", "A-G")]
    start = Barrier(4, timeout=10)

    def resolve():
        search = MSASearch(msa_path=tmp_path)
        start.wait()
        return search.complete(Protein("ACG"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(resolve) for _ in range(4)]
        results = [task.result() for task in tasks]
    hmmer.assert_called_once()
    assert results == [results[0]] * 4
    assert results[0].a3m.read_text() == ">query\nACG\n>hit\nA-G\n"


def test_repeated_chains_share_search_per_kind_and_keep_database_order(tmp_path, hmmer):
    databases = ["sbfd_hits", "uniref90_hits", "mgnify_hits", "rf95", "rc95"]
    for name in reversed(databases):
        (tmp_path / f"{name}.fasta").touch()

    def hits(query, name, path, *, is_rna, **kwargs):
        assert query == "ACG" and path == tmp_path / f"{name}.fasta"
        assert is_rna == (name in ("rf95", "rc95"))
        return [(name, query)]

    hmmer.side_effect = hits
    target = Complex(
        [Protein("ACG", copies=2), Protein("ACG"), Protein("ACG", cyclic=True), RNA("ACG")]
    )
    a, b, cyclic, rna = MSASearch(msa_path=tmp_path).complete(target).chains
    assert hmmer.call_count == len(databases)
    assert a.a3m == b.a3m == cyclic.a3m != rna.a3m
    assert a.a3m.read_text().splitlines()[2::2] == [">sbfd_hits", ">uniref90_hits", ">mgnify_hits"]
    assert rna.a3m.read_text().splitlines()[2::2] == [">rf95", ">rc95"]


def test_only_missing_queries_are_searched_and_can_be_replayed_offline(tmp_path, hmmer):
    (tmp_path / "sbfd_hits.fasta").touch()
    supplied = tmp_path / "rna.a3m"
    supplied.write_text(">query\nGU\n")
    paired = tmp_path / "paired.a3m"
    paired.write_text(">query\nAMGU\n")
    target = Complex([Protein("A[MSE]"), RNA("GU", a3m=supplied)], paired_a3m=paired)
    hmmer.return_value = [("hit", "AbM")]
    search = MSASearch(msa_path=tmp_path)
    result = search.complete(target)
    hmmer.assert_called_once()
    assert hmmer.call_args.args[0] == "AM"
    assert result.paired_a3m == paired and result.chains[1] == target.chains[1]
    assert MSASearch(cache_dir=search.cache_dir).complete(target) == result


@pytest.mark.parametrize("source", ["supplied", "paired", "cache"])
def test_invalid_alignment_blocks_other_missing_searches(tmp_path, hmmer, source):
    (tmp_path / "sbfd_hits.fasta").touch()
    search = MSASearch(msa_path=tmp_path)
    path = tmp_path / "bad.a3m"
    if source == "cache":
        path = search.cache_dir / "rna" / (hashlib.sha256(b"GU").hexdigest() + ".a3m")
        path.parent.mkdir(parents=True)
    bad = ">query\nAAAAA\n" if source == "paired" else ">query\nAA\n"
    path.write_text(bad)
    target = Complex(
        [Protein("ACG"), RNA("GU", a3m=path if source == "supplied" else None)],
        paired_a3m=path if source == "paired" else None,
    )
    with pytest.raises(ValueError, match="query sequence mismatch"):
        search.complete(target)
    hmmer.assert_not_called()
    assert path.read_text() == bad
    assert not (search.cache_dir / "protein").exists()


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_failed_search_does_not_publish_partial_results(tmp_path, hmmer, error):
    (tmp_path / "sbfd_hits.fasta").touch()
    (tmp_path / "uniref90_hits.fasta").touch()

    def hits(query, name, path, **kwargs):
        if name == "sbfd_hits":
            return [("valid", query)]
        if error is RuntimeError:
            raise RuntimeError("search failed")
        return [("truncated", query[:-1])]

    hmmer.side_effect = hits
    search = MSASearch(msa_path=tmp_path)
    with pytest.raises(error, match="search failed|row 2 length"):
        search.complete(Protein("ACG"))
    assert not list(search.cache_dir.rglob("*.a3m"))
    assert not list(search.cache_dir.rglob("*.tmp"))


def test_no_hits_warn_once_and_cache_query_only(tmp_path, hmmer):
    (tmp_path / "rf95.fasta").touch()
    hmmer.return_value = []
    search = MSASearch(msa_path=tmp_path)
    with pytest.warns(UserWarning, match="query-only A3M"):
        result = search.complete(RNA("GU"))
    assert result.a3m.read_text() == ">query\nGU\n"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert search.complete(RNA("GU")) == result
        assert MSASearch(cache_dir=search.cache_dir).complete(RNA("GU")) == result
    hmmer.assert_called_once()


def test_dna_and_ligands_need_no_database_or_cache(tmp_path, hmmer):
    target = Complex([DNA("ACT"), Ligand(smiles="CCO")])
    search = MSASearch(msa_path=tmp_path / "missing")
    assert search.complete(target) == target
    hmmer.assert_not_called()
    assert not search.msa_path.exists()
