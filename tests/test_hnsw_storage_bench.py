from pathlib import Path

import numpy as np

from search_engine.bench.build_demo_dense import assemble
from search_engine.bench.hnsw_storage import copy_path, rows_from_shards


def test_rows_from_shards_match_the_assembled_matrix_where_shards_overlap(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    records = []
    # 0:6, then a stopped run 6:9 and the run that finished 7:12 over it.
    for start, end in [(0, 6), (6, 9), (7, 12)]:
        path = tmp_path / f"demo_emb_{start}_{end}.npy"
        np.save(path, rng.standard_normal((end - start, 4)).astype(np.float16))
        records.append({"path": str(path), "rows_done": [start, end], "dim": 4})
    rows = np.array([0, 5, 6, 7, 8, 11])
    want = assemble(records, 12)[rows]
    got = rows_from_shards(records, rows)
    assert got.dtype == np.float32 and np.array_equal(got, want)


def test_copies_sit_next_to_the_float32_index() -> None:
    p = Path("data/demo/dense.hnsw")
    assert copy_path(p, "f32") == p
    assert copy_path(p, "f16") == Path("data/demo/dense_f16.hnsw")


def test_top10_overlap_counts_shared_documents_per_query() -> None:
    from search_engine.bench.beir_dense_storage import top10_overlap

    a = {"q1": [(f"d{i}", 1.0) for i in range(10)], "q2": [("x", 1.0), ("y", 0.5)]}
    b = {"q1": [(f"d{i}", 1.0) for i in range(5, 15)], "q2": [("y", 1.0)]}
    assert top10_overlap(a, b) == (0.5 + 0.5) / 2
    assert top10_overlap(a, a) == 1.0
    assert top10_overlap(a, {}) == 0.0


def test_speed_bench_rotates_the_storage_order_each_round(tmp_path: Path, monkeypatch) -> None:
    import search_engine.bench.util as util
    from search_engine import Hnsw
    from search_engine.bench import hnsw_storage_speed as sp

    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 8)).astype(np.float32)
    q = rng.standard_normal((20, 8)).astype(np.float32)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    truth = np.argsort(-(q @ xn.T), axis=1)[:, :10]
    graph = tmp_path / "g.hnsw"
    Hnsw(x, m=8, ef_construction=64).save(str(graph))
    np.save(tmp_path / "q.npy", q)
    np.save(tmp_path / "t.npy", truth)
    saved = {}
    monkeypatch.setattr(util, "wait_for_quiet", lambda: {"met": True})
    monkeypatch.setattr(util, "save", lambda name, payload: saved.update(payload) or tmp_path)
    sp.main(
        [
            "--graph", str(graph), "--sha256", sp.sha256_file(graph),
            "--queries", str(tmp_path / "q.npy"), "--truth", str(tmp_path / "t.npy"),
            "--ef", "32", "--rounds", "2",
        ]
    )  # fmt: skip
    assert [p["storage"] for p in saved["passes"]] == ["f32", "f16", "i8", "f16", "i8", "f32"]
    assert [p["round"] for p in saved["passes"]] == [0, 0, 0, 1, 1, 1]
    assert all(p["quiet_gate"] == {"met": True} for p in saved["passes"])
    by = {r["storage"]: r for r in saved["summary"]}
    assert by["f32"]["qps_vs_f32"] == 1.0 and by["f16"]["recall@10"] > 0.8
    assert all((tmp_path / f"g_{s}.hnsw").exists() for s in ("f32", "f16", "i8"))


def test_recall_bench_scores_exact_search_per_storage(tmp_path: Path, monkeypatch) -> None:
    import search_engine.bench.util as util
    from search_engine import Hnsw
    from search_engine.bench import hnsw_storage

    rng = np.random.default_rng(1)
    shards = tmp_path / "dense"
    shards.mkdir()
    emb = rng.standard_normal((600, 8)).astype(np.float16)
    np.save(shards / "demo_emb_0_600.npy", emb)
    records = [{"path": str(shards / "demo_emb_0_600.npy"), "rows_done": [0, 600], "dim": 8}]
    monkeypatch.setattr(hnsw_storage, "load_records", lambda _: records)
    monkeypatch.setattr(hnsw_storage, "check_cover", lambda r: 600)
    index = tmp_path / "dense.hnsw"
    Hnsw(emb.astype(np.float32), m=8, ef_construction=64, metric="cosine").save(str(index))
    saved = {}
    monkeypatch.setattr(util, "machine", lambda: {})
    monkeypatch.setattr(util, "save", lambda name, rec: saved.update(rec) or tmp_path / name)

    hnsw_storage.main(
        ["--index", str(index), "--shards", str(shards), "--queries", "40", "--ef", "16", "64"]
    )

    by = {s["storage"]: s for s in saved["storages"]}
    assert list(by) == ["f32", "f16", "i8"]
    # Exact search over float32's own vectors is the truth itself.
    assert by["f32"]["exact_recall@10"] == 1.0
    # Each storage is searched over its own stored values: int8's rounding
    # loses some of the float32 top 10 on this index, float16's loses less.
    # (Searching the float32 index, or scoring the truth against itself,
    # would give 1.0 for every storage.)
    assert 0.0 < by["i8"]["exact_recall@10"] < 1.0
    assert by["i8"]["exact_recall@10"] < by["f16"]["exact_recall@10"]
    for s in by.values():
        assert 0.0 < s["exact_recall@10"] <= 1.0
        assert [p["ef"] for p in s["sweep"]] == [16, 64]
    assert (tmp_path / "dense_f16.hnsw").exists() and (tmp_path / "dense_i8.hnsw").exists()
