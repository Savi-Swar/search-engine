"""bench/tie_orders: Anserini's run-file order of tied scores, and the kept hits."""

from __future__ import annotations

import numpy as np

from search_engine.bench.tie_orders import (
    anserini_order,
    anserini_scores,
    kept_hits,
    short_pid,
    short_score,
)
from search_engine.evaluation import trec_order

K1 = 0.9


def ids(hits: list[tuple[str, float]]) -> list[str]:
    return [p for p, _s in hits]


def test_equal_scores_go_lowest_id_first_where_trec_eval_puts_the_highest() -> None:
    hits = [("b", 1.9), ("a", 1.9), ("c", 3.8)]
    assert ids(anserini_order(hits, K1)) == ["c", "a", "b"]
    assert ids(trec_order(hits)) == ["c", "b", "a"]
    # ids compare as strings in both: "..._10" sorts before "..._9"
    two = [("p_9", 1.0), ("p_10", 1.0)]
    assert ids(anserini_order(two, K1)) == ["p_10", "p_9"]
    assert ids(trec_order(two)) == ["p_9", "p_10"]


def test_scores_go_to_lucenes_scale_rounded_and_nudged_with_six_decimals() -> None:
    # this engine's score is Lucene's times (k1 + 1)
    assert anserini_scores([("a", 3.8)], K1) == [("a", 2.0)]
    assert anserini_scores([("a", 1.9 * 1.23456789)], K1) == [("a", 1.2346)]
    # a tie at four decimals is nudged down a millionth per place
    assert anserini_scores([("a", 1.9), ("b", 1.9)], K1) == [("a", 1.0), ("b", 0.999999)]


def test_scores_that_differ_but_round_alike_stay_in_score_order() -> None:
    hits = [("a", 1.9 * 2.00001), ("z", 1.9 * 2.00004)]
    assert ids(anserini_order(hits, K1)) == ["z", "a"]  # not "a" first by id


def test_nudges_that_collide_in_32_bit_floats_are_left_to_trec_eval() -> None:
    # near 20 a 32-bit float steps by about 1.9e-6: the second and third
    # nudges give the same written score, and trec_eval puts the higher id first
    hits = [("a", 38.0), ("b", 38.0), ("c", 38.0)]
    assert anserini_scores(hits, K1) == [("a", 20.0), ("b", 19.999998), ("c", 19.999998)]
    assert ids(anserini_order(hits, K1)) == ["a", "c", "b"]


def test_kept_hits_hold_the_top_k_and_every_hit_close_to_the_last_of_them() -> None:
    hits = [("d", 5.0), ("a", 9.0), ("b", 7.0), ("c", 7.0), ("e", 6.995)]
    assert kept_hits(hits, 2, 0.01) == [("a", 9.0), ("b", 7.0), ("c", 7.0), ("e", 6.995)]
    assert kept_hits(hits, 2, 0.0) == [("a", 9.0), ("b", 7.0), ("c", 7.0)]
    assert kept_hits(hits[:1], 2, 0.01) == [("d", 5.0)]
    # whichever tie order is used, the top two of the kept hits are the top two of all
    for order in (trec_order, lambda h: anserini_order(h, K1)):
        assert ids(order(kept_hits(hits, 2, 0.01)))[:2] == ids(order(hits))[:2]


def test_short_scores_and_ids_keep_what_a_re_sort_needs() -> None:
    rng = np.random.default_rng(7)
    xs = [float(np.float32(x)) for x in rng.uniform(0.0, 60.0, 2000)]
    xs += [float(np.float32(27.5)), float(np.nextafter(np.float32(27.5), np.float32(30)))]
    short = [short_score(x) for x in xs]
    assert all(np.float32(s) == np.float32(x) for s, x in zip(short, xs, strict=True))
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    assert sorted(range(len(xs)), key=lambda i: short[i]) == order
    assert len({short_score(x) for x in xs}) == len(set(xs))
    assert short_pid("msmarco_passage_23_1234") == "23_1234"
    assert short_pid("other_7") == "other_7"
