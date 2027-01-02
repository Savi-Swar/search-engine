"""``beir_bm25 --quality-only`` swaps in the quality columns and keeps the rest."""

import pytest

from search_engine.bench.beir_bm25 import QUALITY_KEYS, update_quality


def row(name: str, v: float) -> dict:
    return {
        "dataset": name,
        "num_docs": 10,
        "num_terms": 7,
        "ndcg@10": v,
        "recall@100": v,
        "ndcg@10_lucene_norms": v,
        "recall@100_lucene_norms": v,
        "build_seconds": {"median": 1.0},
        "latency_ms": {"p50": 1.0, "p99": 2.0},
        "machine": {"cpu": "old"},
    }


def test_only_the_quality_columns_change_and_the_old_ones_are_kept():
    old = [row("a", 0.1), row("b", 0.2)]
    new = [
        {
            "dataset": "b",
            "num_terms": 8,
            "ndcg@10": 0.3,
            "recall@100": 0.4,
            "ndcg@10_lucene_norms": 0.5,
            "recall@100_lucene_norms": 0.6,
            "quality_run": {"commit": "c"},
            "build_seconds": {"median": 99.0},
        }
    ]
    out = update_quality(old, new)
    assert out[0] == old[0]
    assert {k: out[1][k] for k in QUALITY_KEYS} == {k: new[0][k] for k in QUALITY_KEYS}
    assert out[1]["quality_run"] == {"commit": "c"}
    assert out[1]["before_quality_run"] == {k: old[1][k] for k in QUALITY_KEYS}
    added = (*QUALITY_KEYS, "quality_run", "before_quality_run")
    rest = {k: v for k, v in out[1].items() if k not in added}
    assert rest == {k: v for k, v in old[1].items() if k not in QUALITY_KEYS}
    assert [r["dataset"] for r in out] == ["a", "b"]


def test_a_dataset_without_a_row_is_refused():
    with pytest.raises(SystemExit):
        update_quality([row("a", 0.1)], [{"dataset": "z", "quality_run": {}}])
