import random

import numpy as np

from search_engine.bench.ltr_sim import simulate_clicks
from search_engine.ltr import FEATURES, LinearRanker, candidates, pair_diffs, skip_above_pairs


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
