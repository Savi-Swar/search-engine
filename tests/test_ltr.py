import random

import numpy as np

from search_engine.bench.ltr_sim import simulate_clicks
from search_engine.ltr import (
    FEATURES,
    LinearRanker,
    candidates,
    fair_pair_votes,
    fair_pairs_order,
    pair_diffs,
    skip_above_pairs,
)


def test_skip_above_pairs() -> None:
    assert skip_above_pairs(["a", "b", "c", "d"], {"c"}) == [("c", "a"), ("c", "b")]
    assert skip_above_pairs(["a", "b", "c"], {"a", "c"}) == [("c", "b")]
    assert skip_above_pairs(["a", "b"], set()) == []


def test_candidates_union_and_features() -> None:
    lists = {
        "bm25": [("d1", 10.0), ("d2", 5.0)],
        "bm25_b0": [("d2", 3.0), ("d3", 1.0)],
        "dense": [("d3", 0.9)],
    }
    cands = candidates("sparse retrieval", lists, {"d3": "Sparse retrieval"}, {"d1": 100})
    by_id = {c.doc_id: c.features for c in cands}
    assert list(by_id) == ["d1", "d2", "d3"]
    f = dict(zip(FEATURES, by_id["d1"], strict=True))
    assert f["bm25"] == 1.0 and f["bm25_rr"] == 1.0 and f["dense"] == 0.0
    f3 = dict(zip(FEATURES, by_id["d3"], strict=True))
    assert f3["dense"] == 0.9 and f3["dense_rr"] == 1.0 and f3["title_overlap"] == 1.0
    assert f3["bm25_b0_rr"] == 0.5


def test_ranker_learns_the_feature_that_predicts_clicks() -> None:
    rng = np.random.default_rng(0)
    feats = {f"d{i}": rng.random(len(FEATURES)) for i in range(200)}
    target = FEATURES.index("dense")
    # users prefer the document with the larger dense feature
    ids = list(feats)
    pairs = []
    for _ in range(2000):
        a, b = rng.choice(ids, 2, replace=False)
        pairs.append((a, b) if feats[a][target] > feats[b][target] else (b, a))
    r = LinearRanker()
    losses = r.fit(pair_diffs(pairs, feats))
    assert losses[-1] < losses[0]
    assert int(np.argmax(r.w)) == target


def test_cascade_clicks_only_relevant_without_noise() -> None:
    rng = random.Random(0)
    shown = ["a", "b", "c"]
    for _ in range(50):
        clicks = simulate_clicks(shown, {"b": 1}, rng, 1.0, 0.0, 1.0)
        assert clicks == [2]


def test_every_skip_above_pair_prefers_the_lower_result() -> None:
    # the flaw of the rule on one ranker's own log: no pair ever agrees with
    # the order shown, whatever was clicked
    rng = random.Random(1)
    shown = [f"d{i}" for i in range(10)]
    for _ in range(200):
        clicked = {d for d in shown if rng.random() < 0.3}
        for preferred, other in skip_above_pairs(shown, clicked):
            assert shown.index(preferred) > shown.index(other)
            assert preferred in clicked and other not in clicked


def test_fair_pairs_order_pairs_neighbours_from_a_random_offset_and_flips_half() -> None:
    rng = random.Random(2)
    ranked = [f"d{i}" for i in range(10)]
    offsets, flips, total = [], 0, 0
    for _ in range(400):
        shown, pairs = fair_pairs_order(ranked, rng)
        assert sorted(shown) == sorted(ranked)
        assert all(abs(shown.index(d) - i) <= 1 for i, d in enumerate(ranked))
        assert all(lo == up + 1 for up, lo in pairs)
        assert [up for up, _ in pairs] == list(range(pairs[0][0], 9, 2))
        assert len(pairs) == (5 if pairs[0][0] == 0 else 4)
        offsets.append(pairs[0][0])
        paired = {i for pair in pairs for i in pair}
        for i, d in enumerate(shown):  # an unpaired result stays where it was
            assert i in paired or d == ranked[i]
        for up, lo in pairs:  # a pair holds two neighbours of the ranking, in either order
            assert {shown[up], shown[lo]} == {ranked[up], ranked[lo]}
            flips += shown[up] == ranked[lo]
            total += 1
    assert set(offsets) == {0, 1} and 150 < sum(offsets) < 250
    assert 0.45 < flips / total < 0.55
    assert fair_pairs_order([], rng) == ([], [])
    assert fair_pairs_order(["only"], rng) == (["only"], [])


def test_fair_pair_votes_are_lower_clicked_upper_not_inside_a_pair() -> None:
    shown = ["a", "b", "c", "d", "e"]
    pairs = [(1, 2), (3, 4)]
    assert fair_pair_votes(shown, pairs, {"c"}) == [("c", "b")]
    assert fair_pair_votes(shown, pairs, {"b"}) == []  # the upper result of its pair
    assert fair_pair_votes(shown, pairs, {"b", "c"}) == []  # both clicked: no vote
    assert fair_pair_votes(shown, pairs, {"d"}) == []  # "c" above it is another pair's
    assert fair_pair_votes(shown, pairs, {"a", "e"}) == [("e", "d")]  # "a" is unpaired
    assert fair_pair_votes(shown, pairs, {"c", "e"}) == [("c", "b"), ("e", "d")]
    assert fair_pair_votes(shown, [], {"c"}) == []


def test_fair_pair_votes_do_not_favour_either_rank_when_relevance_is_equal() -> None:
    # every result equally likely to be clicked: skip-above still votes for the
    # lower-ranked document every time, FairPairs for each side about equally
    rng = random.Random(3)
    ranked = [f"d{i}" for i in range(10)]
    for_higher = for_lower = 0
    for _ in range(6000):
        shown, pairs = fair_pairs_order(ranked, rng)
        clicked = {d for d in shown if rng.random() < 0.3}
        for preferred, other in fair_pair_votes(shown, pairs, clicked):
            if ranked.index(preferred) < ranked.index(other):
                for_higher += 1
            else:
                for_lower += 1
    assert for_higher + for_lower > 4000
    assert 0.47 < for_higher / (for_higher + for_lower) < 0.53


def test_fit_with_no_pairs_keeps_the_weights_and_returns_no_loss() -> None:
    r = LinearRanker()
    assert r.fit(pair_diffs([], {})) == []
    assert not r.w.any() and not np.isnan(r.w).any()
