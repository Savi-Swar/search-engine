"""The pure parts of bench/bp_ab.py: the exactness rule and the summaries."""

from __future__ import annotations

import pytest

from search_engine.bench.bp_ab import (
    mapped,
    paired_ratios,
    ratio_of_sums,
    same_top,
    slowest,
    time_summary,
)


def test_same_top_allows_other_documents_only_at_the_kth_score() -> None:
    a = [(1, 9), (2, 7), (3, 5), (4, 5)]
    assert same_top(a, list(a))
    # a different document tied at the k-th score is the same top k
    assert same_top(a, [(1, 9), (2, 7), (3, 5), (8, 5)])
    # a different document above it is not
    assert not same_top(a, [(1, 9), (6, 7), (3, 5), (4, 5)])
    # nor is any other score
    assert not same_top(a, [(1, 9), (2, 7), (3, 5), (4, 4)])
    assert not same_top(a, a[:3])
    assert same_top([], [])


def test_mapped_reads_the_order_as_new_to_old() -> None:
    assert mapped([(0, 3), (2, 1)], [5, 6, 7]) == [(5, 3), (7, 1)]


def test_slowest_takes_one_percent_and_at_least_one() -> None:
    t = list(range(200))
    assert slowest(t) == [199, 198]
    assert slowest([3.0, 1.0]) == [0]
    assert ratio_of_sums([1, 2, 4], [2, 2, 2], [2]) == 0.5


def test_time_summary_ratios() -> None:
    orig = [1.0] * 99 + [100.0]
    bp = [1.0] * 99 + [50.0]
    s = time_summary(orig, bp)
    assert s["ratio_slowest_1pct"] == 0.5
    assert s["ratio_total"] == pytest.approx(149 / 199)
    assert s["median_query_ratio"] == 1.0


def test_paired_ratios_read_each_side_by_who_led() -> None:
    # query 0: original led (o, b, b, o); query 1: BP led (b, o, o, b)
    ns = [[[10, 5, 5, 10], [5, 10, 10, 5]]]
    r = paired_ratios(ns, [[True, False]])
    assert r["first_touch"] == 0.5
    assert r["all_four"] == 0.5
