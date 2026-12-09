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
