import json
from pathlib import Path

import numpy as np
import pytest

from search_engine.bench import deep


def brute(x: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    d = ((q[:, None, :].astype(np.float64) - x[None, :, :].astype(np.float64)) ** 2).sum(-1)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2500, 12)).astype(np.float32)
    q = rng.standard_normal((40, 12)).astype(np.float32)
    return x, q


def test_fbin_prefix_ignores_header_row_count(tmp_path: Path) -> None:
    x = np.arange(60, dtype=np.float32).reshape(10, 6)
    p = tmp_path / "base.fbin"
    # a prefix cut from base.1B.fbin keeps the 1B header
    deep.write_fbin(p, x, header_rows=10**9)
    assert np.array_equal(deep.read_fbin(p), x)
    assert np.array_equal(deep.read_fbin(p, 4), x[:4])
    assert deep.read_fbin(p).dtype == np.float32
    with pytest.raises(ValueError):
        deep.read_fbin(p, 11)


def test_exact_knn_prefixes_match_brute_force(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, q = data
    sizes = [700, 1500, 2500]
    # a chunk that divides none of the sizes and a query block smaller than nq
    got = deep.exact_knn_prefixes(x, q, sizes, k=10, chunk=600, qblock=16)
    assert sorted(got) == sizes
    for n in sizes:
        assert got[n].dtype == np.int32 and got[n].shape == (40, 10)
        assert np.array_equal(got[n], brute(x[:n], q, 10))


def test_exact_knn_chunks_smaller_than_candidate_list(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, q = data
    got = deep.exact_knn_prefixes(x, q, [100], k=10, chunk=20, qblock=7)
    assert np.array_equal(got[100], brute(x[:100], q, 10))


def test_exact_knn_rejects_bad_sizes(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, q = data
    with pytest.raises(ValueError):
        deep.exact_knn_prefixes(x, q, [len(x) + 1])


def test_knn_result_and_truth_hash(tmp_path: Path) -> None:
    ids = np.arange(12, dtype=np.int32).reshape(3, 4)
    dists = np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4)
    p = tmp_path / "gt"
    with open(p, "wb") as f:
        np.array([3, 4], dtype="<u4").tofile(f)
        ids.astype("<i4").tofile(f)
        dists.astype("<f4").tofile(f)
    got_ids, got_d = deep.read_knn_result(p)
    assert np.array_equal(got_ids, ids) and np.array_equal(got_d, dists)
    # the hash is of the int32 ids, whatever dtype they are held in
    assert deep.truth_sha256(ids) == deep.truth_sha256(ids.astype(np.int64))
    assert deep.truth_sha256(ids) != deep.truth_sha256(ids[::-1])


def test_run_library_ours_end_to_end(
    tmp_path: Path, data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAYON_NUM_THREADS", "2")  # restored after the test
    x, q = data
    base, queries = tmp_path / "base.fbin", tmp_path / "q.fbin"
    deep.write_fbin(base, x, header_rows=10**9)
    deep.write_fbin(queries, q)
    truth = brute(x[:2000], q, 10)
    res = deep.run_library(
        "ours",
        base,
        queries,
        2000,
        truth,
        m=8,
        efc=64,
        efs=[10, 128],
        threads=2,
        repeats=1,
        latency_queries=5,
    )
    assert res["library"] == "ours" and res["n"] == 2000 and res["dim"] == 12
    assert res["params"]["threads"] == 2 and res["params"]["efs"] == [10, 128]
    assert res["build"]["peak_rss_bytes"] > 0 and res["build"]["input_array_bytes"] == 2000 * 48
    assert [p["ef"] for p in res["points"]] == [10, 128]
    assert res["points"][-1]["recall@10"] > 0.95
    assert res["points"][-1]["recall@10"] >= res["points"][0]["recall@10"]
    table = deep.markdown([res])
    assert "| ours | 2,000 | 128 |" in table


@pytest.mark.parametrize("lib", ["hnswlib", "faiss"])
def test_run_library_other_libraries(
    lib: str, tmp_path: Path, data: tuple[np.ndarray, np.ndarray]
) -> None:
    pytest.importorskip(lib)
    x, q = data
    base, queries = tmp_path / "base.fbin", tmp_path / "q.fbin"
    deep.write_fbin(base, x)
    deep.write_fbin(queries, q)
    truth = brute(x, q, 10)
    res = deep.run_library(
        lib,
        base,
        queries,
        len(x),
        truth,
        m=8,
        efc=64,
        efs=[128],
        threads=1,
        repeats=1,
        latency_queries=5,
    )
    assert res["points"][0]["recall@10"] > 0.95


def test_timing_note_matches_the_session_each_file_ran_in() -> None:
    root = Path(__file__).resolve().parents[1]
    kernel = (root / "scripts" / "kaggle_deep10m.py").read_text()
    assert "--session {'shared' if PART == 'scaling' else 'own'}" in kernel
    for n, session in [(1, "shared"), (2, "shared"), (5, "shared"), (10, "own")]:
        for lib in ("ours", "hnswlib", "faiss"):
            d = json.loads((root / "results" / f"deep{n}m_{lib}.json").read_text())
            assert d["timing_note"] == deep.TIMING_NOTES[session], (n, lib)
