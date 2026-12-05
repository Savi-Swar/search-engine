from pathlib import Path

import numpy as np

from search_engine import Hnsw
from search_engine.bench import hnsw as bench


def test_bench_keeps_the_measured_graph(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1500, 16)).astype(np.float32)
    q = x[:40] + 0.01 * rng.standard_normal((40, 16)).astype(np.float32)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    truth = np.argsort(-(qn @ xn.T), axis=1)[:, : bench.K]
    graph = tmp_path / "graphs" / "g.hnsw"
    res = bench.bench_ours(x, q, truth, 16, 100, [40], 1, graph)
    assert res["graph"]["sha256"] == bench.sha256_file(graph)
    assert res["reachability"]["self_links_removed"] == 0
    # the saved graph is the one measured: same results, nothing to strip on load
    back = Hnsw.load(str(graph))
    assert back.self_links_removed == 0
    idx_ids, _ = back.search_batch(q, k=bench.K, ef=40)
    rec = bench.recall_at_k_ann(bench.rows(idx_ids, bench.K), truth.tolist())
    assert rec == res["points"][0]["recall@10"]


def test_bench_can_skip_saving(tmp_path: Path) -> None:
    x = np.random.default_rng(1).standard_normal((300, 8)).astype(np.float32)
    truth = np.zeros((5, bench.K), dtype=np.int64)
    res = bench.bench_ours(x, x[:5], truth, 8, 50, [10], 1, None)
    assert "graph" not in res
    assert not list(tmp_path.iterdir())
