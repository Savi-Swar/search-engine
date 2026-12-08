import numpy as np

from search_engine.bench.reranker_diagnose import _ndcg10, _ranks


def test_ranks_are_positions_in_sorted_order():
    assert _ranks(np.array([0.3, -1.0, 9.0, 0.5])).tolist() == [1, 0, 3, 2]


def test_ndcg10_is_one_for_the_ideal_order_and_falls_when_it_is_reversed():
    rel = {"a": 2, "b": 1}
    assert _ndcg10(rel, ["a", "b", "x"]) == 1.0
    worse = _ndcg10(rel, ["x", "b", "a"])
    assert 0.0 < worse < _ndcg10(rel, ["b", "a", "x"]) < 1.0
    # Only the first ten results count, and a query without positives scores 0.
    assert _ndcg10(rel, ["x"] * 10 + ["a", "b"]) == 0.0
    assert _ndcg10({}, ["a"]) == 0.0
