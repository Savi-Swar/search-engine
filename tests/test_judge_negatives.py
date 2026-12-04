import gzip
import json

import pytest

from search_engine.bench import judge_negatives as jn


def test_lower_bound_algebra():
    # a perfect judge (sp = 1) gives p >= a
    assert jn.lower_bound(0.9, 1.0) == pytest.approx(0.9)
    # a = p r + (1 - p)(1 - sp) with r = 1 is the tight case: the bound returns p
    p, sp = 0.8, 0.95
    a = p * 1.0 + (1 - p) * (1 - sp)
    assert jn.lower_bound(a, sp) == pytest.approx(p)
    # a lower recall only raises the true p above the bound
    r = 0.9
    a = p * r + (1 - p) * (1 - sp)
    assert jn.lower_bound(a, sp) <= p
    # floored at 0; a judge that accepts every negative bounds nothing
    assert jn.lower_bound(0.02, 0.95) == 0.0
    assert jn.lower_bound(0.9, 0.0) == 0.0


def test_bound_takes_the_least_favourable_family_and_resamples_questions():
    accepts = {f"q{i}": [True, True, False, True] for i in range(20)}
    negs = {
        f"q{i}": {
            "retrieved": [i % 10 == 0, False, False, False],  # sp 0.975
            "neighbour": [False] * 4,  # sp 1.0
            "random": [False] * 4,
        }
        for i in range(20)
    }
    out = jn.bound(accepts, negs, resamples=500)
    assert out["accept_rate"] == pytest.approx(0.75)
    assert out["specificity"]["retrieved"] == pytest.approx(0.975)
    assert out["bound"] == pytest.approx(out["bound_per_family"]["retrieved"])
    assert out["bound"] == pytest.approx((0.75 - 0.025) / 0.975)
    lo, hi = out["bootstrap95"]
    assert lo <= out["bound"] <= hi
    assert out["questions"] == 20 and out["pairs"] == 80
    assert out["negatives"] == {"retrieved": 80, "neighbour": 80, "random": 80}


def _inputs() -> tuple[dict, list[dict]]:
    words = ["graph", "neural", "query", "index", "proof", "cache", "robot", "vision"]
    qs = []
    for i in range(6):
        ps = [
            {
                "doc_id": f"d{i}{j}",
                "title": f"{words[i]} {words[j]}",
                "text": f"we study {words[i]} and {words[(i + j) % 8]} methods",
            }
            for j in range(5)
        ]
        qs.append({"id": f"q{i}", "passages": ps})
    pairs = [
        {"qid": f"q{i}", "doc_id": f"d{i}0", "sentence": f"{words[i]} is studied [1]."}
        for i in range(6)
    ] + [{"qid": "q0", "doc_id": "d01", "sentence": "second citation [2]."}]
    return {"questions": qs}, pairs


def test_negatives_are_other_papers_outside_what_the_question_retrieved():
    inputs, pairs = _inputs()
    frozen = jn.build(inputs, pairs, seed=3)
    assert len(frozen["items"]) == len(pairs)
    own = {q["id"]: {p["doc_id"] for p in q["passages"]} for q in inputs["questions"]}
    cited = {}
    for p in pairs:
        cited.setdefault(p["qid"], set()).add(p["doc_id"])
    for it in frozen["items"]:
        assert it["positive"]["doc_id"] == it["cited"]
        # retrieved: from the question's own list, never a passage its answer cites
        r = it["retrieved"]["doc_id"]
        assert r in own[it["qid"]] and r not in cited[it["qid"]]
        # neighbour and random: another question's passages only
        for f in ("neighbour", "random"):
            assert it[f]["doc_id"] not in own[it["qid"]]
    # q0's answer cites d00 and d01, so its first uncited retrieved passage is d02
    assert frozen["items"][0]["retrieved"]["doc_id"] == "d02"
    # deterministic given the seed
    assert jn.build(inputs, pairs, seed=3) == frozen


def test_committed_items_match_the_rule():
    """The frozen negatives in eval/ are exactly what build() makes from the
    committed inputs and pairs, so the rule, not a later choice, made them."""
    with gzip.open(jn.INPUTS, "rt") as f:
        inputs = json.load(f)
    pairs = json.loads((jn.RESULTS / f"{jn.PAIRS}.json").read_text())["pairs"]
    with gzip.open(jn.ITEMS, "rt") as f:
        committed = json.load(f)
    assert json.loads(json.dumps(jn.build(inputs, pairs))) == committed
