import math
from pathlib import Path

import pytest

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus, judged_queries, load_qrels
from search_engine.evaluation import ndcg_at_k, read_trec_run, recall_at_k, write_trec_run


def test_ndcg_hand_computed() -> None:
    qrels = {"q": {"a": 3, "b": 1, "c": 2}}
    run = {"q": [("b", 1.0), ("x", 0.9), ("a", 0.8)]}
    dcg = 1 / math.log2(2) + 3 / math.log2(4)
    idcg = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(run, qrels, 10) == pytest.approx(dcg / idcg)
    assert recall_at_k(run, qrels, 2) == pytest.approx(1 / 3)
    # queries without positive judgements are skipped, not counted as zero
    qrels["z"] = {"a": 0}
    assert ndcg_at_k(run, qrels, 10) == pytest.approx(dcg / idcg)


def test_beir_loader_and_end_to_end(beir_tiny: Path, tmp_path: Path) -> None:
    docs = dict(iter_corpus(beir_tiny))
    assert docs["d3"].startswith("The quick")  # empty title not joined
    assert docs["d1"].startswith("Statins and breast cancer Cholesterol")
    queries, qrels = judged_queries(beir_tiny)
    assert set(queries) == {"q1", "q2"}  # q3 has no judgements
    assert load_qrels(beir_tiny)["q2"] == {"d2": 1, "d1": 1}
    ix = InvertedIndex()
    for d, t in docs.items():
        ix.add(d, t)
    ix.build()
    run = {qid: ix.search(q, k=10) for qid, q in queries.items()}
    assert run["q1"][0][0] == "d1"
    # q1: d1 at rank 1 (perfect). q2: only d2 is retrieved, d1 is a judged miss.
    q2 = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(run, qrels) == pytest.approx((1.0 + q2) / 2)
    path = tmp_path / "run.txt"
    write_trec_run(run, path)
    assert read_trec_run(path)["q1"][0][0] == "d1"


def test_ndcg_by_query_averages_to_ndcg_at_k() -> None:
    from search_engine.evaluation import ndcg_at_k, ndcg_by_query

    qrels = {"q1": {"a": 1, "b": 2}, "q2": {"c": 1}, "q3": {"d": 0}}  # q3 has no positive
    run = {"q1": [("b", 3.0), ("x", 2.0), ("a", 1.0)], "q2": [("y", 1.0)]}
    per = ndcg_by_query(run, qrels)
    assert set(per) == {"q1", "q2"} and per["q2"] == 0.0
    assert sum(per.values()) / len(per) == ndcg_at_k(run, qrels)
