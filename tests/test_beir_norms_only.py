"""``beir_bm25 --lucene-norms-only`` swaps in the norm columns and nothing else."""

import pytest

from search_engine.bench.beir_bm25 import NORM_KEYS, update_norms


def row(name: str, v: float) -> dict:
    return {
        "dataset": name,
        "ndcg@10": 0.5,
        "recall@100": 0.6,
        "ndcg@10_lucene_norms": v,
        "recall@100_lucene_norms": v,
        "build_seconds": {"median": 1.0},
        "machine": {"cpu": "old"},
    }


def test_only_the_norm_columns_change():
    old = [row("a", 0.1), row("b", 0.2)]
    new = [
        {
            "dataset": "b",
            "ndcg@10_lucene_norms": 0.9,
            "recall@100_lucene_norms": 0.8,
            "lucene_norms_run": {"commit": "c"},
            "ndcg@10": 0.0,
        }
    ]
    out = update_norms(old, new)
    assert out[0] == old[0]
    assert {k: out[1][k] for k in NORM_KEYS} == {
        "ndcg@10_lucene_norms": 0.9,
        "recall@100_lucene_norms": 0.8,
    }
    assert out[1]["lucene_norms_run"] == {"commit": "c"}
    rest = {k: v for k, v in out[1].items() if k not in (*NORM_KEYS, "lucene_norms_run")}
    assert rest == {k: v for k, v in old[1].items() if k not in NORM_KEYS}
    assert [r["dataset"] for r in out] == ["a", "b"]


def test_a_dataset_without_a_row_is_refused():
    with pytest.raises(SystemExit):
        update_norms([row("a", 0.1)], [{"dataset": "z", "lucene_norms_run": {}}])
