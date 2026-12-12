"""v2's constructed negatives (DESIGN.md 2.6, 'Running it')."""

from __future__ import annotations

import pytest

from search_engine.bench.answer_v2_bound import bound
from search_engine.bench.answer_v2_negatives import FAMILIES, SEED, bound_input, build

IDS = [f"p{i:02d}" for i in range(30)]
TITLES = {d: f"T{d}" for d in IDS}
TEXTS = {d: f"text {d}" for d in IDS}


def search(q: str, k: int) -> list[str]:
    """The cited abstract finds itself, then the ids after it in order."""
    d = q.split()[0][1:]
    i = IDS.index(d)
    return [IDS[(i + j) % len(IDS)] for j in range(k)]


def rec(qid: str, shown: list[str], *cites: list[str]) -> dict:
    return {
        "id": qid,
        "retrieved": shown,
        "sentences": [{"text": f"{qid} sentence {n}", "citations": c} for n, c in enumerate(cites)],
    }


SHOWN = ["p00", "p01", "p02", "p03", "p04"]
ANSWERS = {
    "single": [rec("q000", SHOWN, ["p01"], ["p00", "p01"], ["p01", "p01"])],
    "single_new": [rec("s000", ["p10", "p11"], ["p10", "p11"])],
    "multihop": [rec("m000", ["p20", "p21", "p22"], ["p21"])],
    "out_of_corpus": [rec("o000", ["p25"], ["p25"])],
}


def test_retrieved_negatives_take_uncited_passages_in_rank_order():
    out = build(ANSWERS, search, TITLES, TEXTS)
    it = {(i["qid"], i["sentence"]): i for i in out["items"]}
    assert it[("q000", 0)]["negatives"]["retrieved"] == ["p00"]
    # One per sentence, whatever it cites: the top uncited passage.
    assert it[("q000", 1)]["negatives"]["retrieved"] == ["p02"]
    # A repeated citation counts once.
    assert it[("q000", 2)]["cited"] == ["p01"]
    assert it[("q000", 2)]["negatives"]["retrieved"] == ["p00"]
    # Cites everything shown: no retrieved negative, recorded as missing.
    assert it[("s000", 0)]["negatives"]["retrieved"] == []
    assert out["missing"]["retrieved"] == 2


def test_neighbour_is_outside_the_shown_passages_and_not_the_abstract_itself():
    out = build(ANSWERS, search, TITLES, TEXTS)
    it = {(i["qid"], i["sentence"]): i for i in out["items"]}
    # p01's hits are p01, p02, ... ; p02 to p04 were shown, so p05.
    assert it[("q000", 0)]["negatives"]["neighbour"] == ["p05"]
    assert it[("m000", 0)]["negatives"]["neighbour"] == ["p23"]
    for i in out["items"]:
        assert len(i["negatives"]["neighbour"]) == len(i["cited"])


def test_random_negatives_come_from_other_questions_shown_passages_without_repeats():
    out = build(ANSWERS, search, TITLES, TEXTS)
    pool = {
        d for k in ("single", "single_new", "multihop") for r in ANSWERS[k] for d in r["retrieved"]
    }
    assert out["pool_abstracts"] == len(pool)
    for i in out["items"]:
        shown = next(r for k in ANSWERS for r in ANSWERS[k] if r["id"] == i["qid"])["retrieved"]
        rnd = i["negatives"]["random"]
        assert len(rnd) == len(i["cited"])
        assert set(rnd) <= pool - set(shown)
    assert build(ANSWERS, search, TITLES, TEXTS) == out
    assert build(ANSWERS, search, TITLES, TEXTS, seed=16)["items"] != out["items"]


def test_out_of_corpus_answers_get_no_negatives():
    out = build(ANSWERS, search, TITLES, TEXTS)
    assert {i["set"] for i in out["items"]} == {"single", "single_new", "multihop"}
    assert out["final_sentences"] == 5 and out["sets"] == ["single", "single_new", "multihop"]
    assert "p25" not in {x for i in out["items"] for f in FAMILIES for x in i["negatives"][f]}


def test_verdicts_feed_the_bound_by_question_and_must_match_the_negatives():
    out = build(ANSWERS, search, TITLES, TEXTS)
    items = out["items"]
    keys = [(i["set"], i["qid"], i["sentence"]) for i in items]
    flagged = {k: k[1] == "m000" for k in keys}
    accepted = {
        (i["set"], i["qid"], i["sentence"]): {f: [False] * len(i["negatives"][f]) for f in FAMILIES}
        for i in items
    }
    by_q = bound_input(items, flagged, accepted)
    assert sorted(by_q) == ["multihop/m000", "single/q000", "single_new/s000"]
    assert len(by_q["single/q000"]) == 3
    r = bound(by_q, resamples=200)
    assert r["final_sentences"] == 5 and r["flagged"] == 1
    # s000's sentence has no retrieved negative, so it is not rejected there.
    assert r["sp_per_family"]["retrieved"] == pytest.approx(4 / 5)
    k = keys[0]
    accepted[k]["random"] = []
    with pytest.raises(ValueError, match="random"):
        bound_input(items, flagged, accepted)


def test_random_negatives_are_independent_draws_one_per_cited_passage():
    answers = {
        "single": [rec("q1", ["p00", "p01"], ["p00", "p01"]), rec("q2", ["p02"], ["p02"])],
    }
    out = build(answers, search, TITLES, TEXTS)
    q1 = next(i for i in out["items"] if i["qid"] == "q1")
    # Only p02 lies outside q1's shown passages; each cited passage draws it.
    assert q1["negatives"]["random"] == ["p02", "p02"]
    q2 = next(i for i in out["items"] if i["qid"] == "q2")
    assert len(q2["negatives"]["random"]) == 1 and q2["negatives"]["random"][0] in {"p00", "p01"}
    assert out["missing"]["random"] == 0


PINNED = [
    *["p09", "p03", "p19", "p01", "p05", "p10", "p00", "p01"],
    *["p04", "p11", "p07", "p03", "p10", "p14", "p11", "p08"],
]
BIG = {"single": [rec(f"q{n}", IDS[3 * n : 3 * n + 3], IDS[3 * n : 3 * n + 2]) for n in range(8)]}


def random_draws(seed: int) -> list[str]:
    out = build(BIG, search, TITLES, TEXTS, seed=seed)
    return [x for i in out["items"] for x in i["negatives"]["random"]]


def test_seed_15_draws_are_pinned():
    assert SEED == 15
    assert random_draws(SEED) == PINNED
    assert random_draws(0) != PINNED
