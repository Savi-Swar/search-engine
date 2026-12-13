"""Session 3's judge step: verdict files of their own, checked against the answers."""

from __future__ import annotations

import subprocess
import sys

import pytest

from search_engine.bench.answer_v2_bound import bound
from search_engine.bench.answer_v2_judge import (
    bound_input,
    check_items_match,
    judge_negatives,
    judge_pairs,
)


def rec(qid: str, *sentences: tuple[str, list[str]], abstained: bool = False) -> dict:
    return {
        "id": qid,
        "abstained": abstained,
        "sentences": [{"text": t, "citations": c} for t, c in sentences],
    }


V2 = {
    "layer": "v2",
    "answers": {
        "single": [rec("q0", ("a", ["d1", "d2"]), ("b", ["d3"])), rec("q1", abstained=True)],
        "out_of_corpus": [rec("o0", ("z", ["d9"]))],
    },
}
NOPLAN = {"layer": "v2", "max_hops": 1, "answers": {"single": [rec("q0", ("x", ["d1"]))]}}
V1 = {"layer": "v1", "answers": {"single": [rec("q0", ("y", ["d4"]))]}}


def negatives(*items) -> dict:
    return {
        "items": [
            {
                "set": k,
                "qid": q,
                "sentence": i,
                "text": t,
                "cited": c,
                "negatives": {"retrieved": ["r"], "neighbour": ["n"], "random": ["m"]},
            }
            for k, q, i, t, c in items
        ]
    }


NEG = negatives(("single", "q0", 0, "a", ["d1", "d2"]), ("single", "q0", 1, "b", ["d3"]))


def test_every_cited_pair_is_judged_once_in_order_and_points_back():
    seen = []

    def judge(text, doc):
        seen.append((text, doc))
        return doc != "d2"

    pairs = judge_pairs(judge, {"v2": V2, "v1": V1})
    assert seen == [("a", "d1"), ("a", "d2"), ("b", "d3"), ("z", "d9"), ("y", "d4")]
    assert pairs[1] == {
        "file": "v2",
        "set": "single",
        "id": "q0",
        "sentence": 0,
        "doc_id": "d2",
        "supported": False,
    }
    assert [p["file"] for p in pairs] == ["v2"] * 4 + ["v1"]


def test_every_negative_is_judged_per_family():
    calls = []
    out = judge_negatives(lambda t, d: calls.append((t, d)) or d == "n", NEG)
    assert calls == [("a", "r"), ("a", "n"), ("a", "m"), ("b", "r"), ("b", "n"), ("b", "m")]
    assert out[0] == {
        "set": "single",
        "qid": "q0",
        "sentence": 0,
        "accepted": {"retrieved": [False], "neighbour": [True], "random": [False]},
    }


def test_negatives_items_must_be_exactly_v2s_in_corpus_finals():
    answers = {"v2": V2, "noplan": NOPLAN, "v1": V1}  # the ablation and v1 get no negatives
    assert check_items_match(NEG, answers) == []
    changed = negatives(("single", "q0", 0, "a!", ["d1", "d2"]), ("single", "q0", 1, "b", ["d3"]))
    assert "not that v2 final sentence" in check_items_match(changed, answers)[0]
    recited = negatives(("single", "q0", 0, "a", ["d1"]), ("single", "q0", 1, "b", ["d3"]))
    assert check_items_match(recited, answers) != []
    missing = negatives(("single", "q0", 0, "a", ["d1", "d2"]))
    assert check_items_match(missing, answers) == [
        "v2 final sentence ('single', 'q0', 1) has no negatives item"
    ]
    extra = negatives(
        *[(i["set"], i["qid"], i["sentence"], i["text"], i["cited"]) for i in NEG["items"]],
        ("single", "q9", 0, "c", ["d5"]),
    )
    assert len(check_items_match(extra, answers)) == 1


def test_bound_input_flags_a_sentence_only_when_no_cited_passage_is_supported():
    def judge(text, doc):
        return doc == "d2"  # a: supported through d2 only; b: flagged

    judged = {
        "pairs": judge_pairs(judge, {"v2": V2, "v1": V1}),
        "negatives": judge_negatives(lambda t, d: d == "m", NEG),
    }
    got = bound_input(judged, {"v2": V2})
    assert list(got) == ["single/q0"]  # out-of-corpus and v1 sentences are not in the bound
    a, b = got["single/q0"]
    assert (a["flagged"], b["flagged"]) == (False, True)
    assert a["negatives"] == {"retrieved": [False], "neighbour": [False], "random": [True]}
    r = bound(got, resamples=50)
    assert r["f"] == pytest.approx(0.5)


def test_bound_input_flags_an_uncited_sentence_and_refuses_missing_verdicts():
    uncited = {"layer": "v2", "answers": {"single": [rec("q0", ("u", []))]}}
    got = bound_input({"pairs": [], "negatives": []}, {"v2": uncited})
    assert got == {"single/q0": [{"flagged": True, "negatives": {}}]}
    with pytest.raises(ValueError, match="0 verdicts"):
        bound_input({"pairs": [], "negatives": []}, {"v2": V2})


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--layer", "v1", "--max-hops", "1"], "v1 has no planner"),
        (["--layer", "v2", "--max-hops", "0"], "at least 1"),
    ],
)
def test_max_hops_is_checked_before_anything_loads(args, message):
    r = subprocess.run(
        [sys.executable, "-m", "search_engine.bench.answer_eval_v2", *args],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2 and message in r.stderr
