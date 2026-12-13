"""The 1,000-question evaluation's scorer: outcome() and score_claims() in
bench/answer_v2_bound.py, with DESIGN.md's addendum "after session 3"."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from search_engine.bench.answer_v2_bound import (
    LIMIT,
    answered,
    bound,
    bound_with_sp,
    build_payload,
    clopper_pearson_upper,
    cohen_kappa,
    condition_2_cause,
    decide,
    design_effect,
    outcome,
    score_claims,
    sentence_flags,
)
from search_engine.bench.answer_v2_judge import bound_input, judge_negatives, judge_pairs

ROOT = Path(__file__).resolve().parents[1]
FAMS = ("retrieved", "neighbour", "random")


def rec(qid, *sentences, abstained=False, retrieved=()):
    return {
        "id": qid,
        "abstained": abstained,
        "retrieved": list(retrieved),
        "sentences": [{"text": t, "citations": c} for t, c in sentences],
    }


V1 = {
    "v1": {
        "layer": "v1",
        "answers": {
            "single": [rec("q0", ("a", ["d1"]))],
            "single_new": [rec("n0", ("b", ["d2"]))],
            "multihop": [rec("m0", ("c", ["s1", "s2"]), retrieved=["s1", "s2", "x"])],
            "out_of_corpus": [rec("o0", abstained=True)],
        },
    }
}
V2 = {
    "v2s": {"layer": "v2", "answers": {"single": [rec("q0", ("a2", ["d1"]))]}},
    "v2r": {
        "layer": "v2",
        "answers": {
            "single_new": [rec("n0", ("b2", ["d2"]))],
            "multihop": [rec("m0", ("c2", ["s1"]), retrieved=["s1", "s2"])],
            "out_of_corpus": [rec("o0", ("z", ["d9"]))],
        },
    },
}
NOPLAN = {"np": {"layer": "v2", "max_hops": 1, "answers": {"single": [rec("q0", ("a3", ["d1"]))]}}}
MULTIHOP_ROWS = [
    {
        "id": "m0",
        "question": "How does Abstract A relate to abstract b?",
        "source_docs": ["s1", "s2"],
    }
]
NEG = {
    "items": [
        {
            "set": k,
            "qid": q,
            "sentence": 0,
            "text": t,
            "cited": c,
            "negatives": {f: ["r"] for f in FAMS},
        }
        for k, q, t, c in (
            ("single", "q0", "a2", ["d1"]),
            ("single_new", "n0", "b2", ["d2"]),
            ("multihop", "m0", "c2", ["s1"]),
        )
    ]
}


def judged(rejects: set[str]) -> dict:
    """A judge that supports every pair except those of the sentences named,
    and rejects every negative."""
    return {
        "pairs": judge_pairs(lambda t, d: t not in rejects, {**V1, **V2, **NOPLAN}),
        "negatives": judge_negatives(lambda t, d: False, NEG),
    }


def run(llama_rejects=frozenset({"c"}), qwen_rejects=frozenset({"z"})):
    return outcome(
        V1,
        V2,
        NOPLAN,
        {"llama": judged(set(llama_rejects)), "qwen": judged(set(qwen_rejects))},
        MULTIHOP_ROWS,
        {"equal": 1, "questions": 1},
        resamples=50,
    )


def test_flags_are_kept_per_layer_where_question_ids_repeat():
    # v1 and v2 both have multihop/m0: v1's sentence is flagged, v2's is not.
    o = run()
    assert o["multihop"]["v1"]["llama"] == {"final_sentences": 1, "flagged": 1, "f": 1.0}
    assert o["multihop"]["v2"]["llama"] == {"final_sentences": 1, "flagged": 0, "f": 0.0}
    assert o["v1_in_corpus"]["llama"] == pytest.approx(1 / 3)
    assert o["ablation_planner_off"]["arms"]["v2_planner_off"]["llama"]["flagged"] == 0


def test_a_7b_flag_on_any_v2_sentence_stops_the_decision_out_of_corpus_included():
    o = run()
    assert o["headline"]["qwen"]["flagged"] == 0  # the in-corpus pool has none
    assert o["decision"]["qwen_flagged"] == 1
    assert o["qwen_flagged_v2_sentences"] == [{"set": "out_of_corpus", "id": "o0", "sentence": 0}]
    assert o["decision"]["decision"].startswith("no result quoted")
    clean = run(qwen_rejects=frozenset())
    # With three sentences the 7B B is large anyway, so only the flag count is checked here.
    assert clean["decision"]["qwen_flagged"] == 0
    assert clean["qwen_flagged_v2_sentences"] == []


def test_shares_precision_and_both_sources_follow_the_addendum():
    o = run(llama_rejects=frozenset({"c", "z"}))
    assert o["answered_in_corpus"]["v1"]["answered_share"] == 1.0
    assert o["out_of_corpus"]["v1"]["abstained_share"] == 1.0
    assert o["out_of_corpus"]["v2"]["abstained_share"] == 0.0
    assert o["multihop"]["v1"]["both_sources_cited"] == 1.0
    assert o["multihop"]["v2"]["both_sources_cited"] == 0.0  # cites s1 only
    assert o["multihop"]["v2"]["both_sources_retrieved"] == 1.0
    # In-corpus pairs only: the rejected out-of-corpus pair is reported apart.
    assert o["citation_precision_v2_in_corpus"]["llama"] == 1.0
    assert o["citation_precision_v2_out_of_corpus"]["llama"] == 0.0
    assert o["v2_by_hop"]["single_hop"]["questions"] == 2


def test_a_record_that_kept_no_sentence_counts_as_abstained_whatever_its_flag():
    # DESIGN "Unit and metric": refuses, or no final sentence is left.
    got = answered([rec("a", ("x", ["d"])), rec("b"), rec("c", abstained=True)])
    assert (got["answered"], got["abstained_share"]) == (1, pytest.approx(2 / 3))
    v1 = copy.deepcopy(V1)
    v1["v1"]["answers"]["single"].append(rec("q1"))  # v1-style: flag false, no sentence
    v1["v1"]["answers"]["multihop"][0]["sentences"] = []
    o = outcome(
        v1,
        V2,
        NOPLAN,
        {"llama": judged({"c"}), "qwen": judged({"z"})},
        MULTIHOP_ROWS,
        {},
        resamples=20,
    )
    assert o["answered_in_corpus"]["v1"]["answered"] == 2  # q0 and n0 of 4
    assert o["multihop"]["v1"]["answered_share"] == 0.0
    assert o["ablation_planner_off"]["arms"]["v1"]["answered"] == 1
    # and the answered claim reads that share: 0.847 is below v1's band
    got = held(fake_outcome(answered_in_corpus__v1__answered_share=0.847))
    assert not got["answered"]


def test_the_label_split_partitions_multihop_by_the_regex():
    split = run()["secondary_multihop_label_split"]
    assert split["names_labels"]["questions"] == 1
    assert split["no_labels"]["questions"] == 0
    assert split["names_labels"]["v1"]["llama"]["f"] == 1.0
    assert split["no_labels"]["v2"]["answered_share"] is None


def test_the_judges_must_have_judged_the_same_pairs():
    a, b = judged({"c"}), judged(set())
    b["pairs"] = b["pairs"][1:]
    with pytest.raises(ValueError, match="pair lists differ"):
        outcome(V1, V2, NOPLAN, {"llama": a, "qwen": b}, MULTIHOP_ROWS, {}, resamples=5)


def test_cohen_kappa_by_hand():
    # po 0.75; pa 0.5, pb 0.25, pe 0.5; kappa 0.5.
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(
        0.5
    )
    assert cohen_kappa([True, True], [True, True]) is None
    with pytest.raises(ValueError):
        cohen_kappa([True], [])


# -- bound_with_sp -------------------------------------------------------------


def sent(flagged: bool, rejected: dict[str, bool]) -> dict:
    return {"flagged": flagged, "negatives": {f: [not rejected[f]] for f in FAMS}}


ALL = {"retrieved": True, "neighbour": True, "random": True}
WEAK = {"retrieved": False, "neighbour": True, "random": True}


def test_bound_with_sp_takes_f_from_one_set_and_sp_from_the_other():
    f_set = {"a": [sent(True, ALL)], "b": [sent(False, ALL), sent(False, ALL)], "c": []}
    sp_set = {"x": [sent(False, WEAK)], "y": [sent(False, ALL)], "z": [sent(False, ALL)]}
    r = bound_with_sp(f_set, sp_set, resamples=200)
    assert (r["questions"], r["final_sentences"], r["flagged"]) == (2, 3, 1)
    assert r["f"] == pytest.approx(1 / 3)
    assert r["sp_from_questions"] == 3
    assert r["lowest_family"] == "retrieved" and r["sp"] == pytest.approx(2 / 3)
    assert r["design_effect"] == design_effect([1, 2])
    assert r["B"] >= r["ratio"]
    assert bound_with_sp(f_set, sp_set, resamples=200) == r  # fixed seed


def test_with_no_flag_bound_with_sp_is_the_clopper_pearson_end():
    f_set = {q: [sent(False, ALL)] for q in "abcdefgh"}
    sp_set = {q: [sent(False, ALL)] for q in "abcd"}
    r = bound_with_sp(f_set, sp_set, resamples=100)
    assert r["bootstrap_upper"] == 0
    assert r["B"] == pytest.approx(clopper_pearson_upper(0, 8, 1.0) / 1.0)


def test_bound_with_sp_on_one_set_has_bounds_points_and_refuses_empty_input():
    groups = {q: [sent(q in "ab", WEAK if q in "cd" else ALL)] for q in "abcdefghij"}
    a, b = bound_with_sp(groups, groups, resamples=100), bound(groups, resamples=100)
    for k in ("f", "sp", "lowest_family", "ratio", "design_effect", "clopper_pearson_f_upper"):
        assert a[k] == b[k]
    with pytest.raises(ValueError):
        bound_with_sp({"a": []}, groups)


# -- score_claims ----------------------------------------------------------------

PREDICTION = json.loads((ROOT / "results" / "answer_v2_1000_prediction.json").read_text())


def fake_outcome(**over) -> dict:
    """An outcome that sits on the edge of every band (bands are inclusive)."""
    o = {
        "headline": {
            "llama": {"f": 0.045, "sp": 0.65, "lowest_family": "retrieved", "B": 0.025},
            "qwen": {"f": 0.0},
        },
        "decision": {
            "decision": "not shown",
            "condition_1_llama_B_below_limit": False,
            "condition_2_qwen_B_below_limit": True,
            "condition_3_answers_enough": True,
            "qwen_flagged": 0,
        },
        "answered_in_corpus": {"v1": {"answered_share": 0.97}, "v2": {"answered_share": 0.76}},
        "v2_by_hop": {
            "multihop": {"llama": {"f": 0.05}, "abstained_share": 0.2},
            "single_hop": {"llama": {"f": 0.02}, "abstained_share": 0.1},
        },
        "multihop": {"v1": {"both_sources_cited": 0.3}, "v2": {"both_sources_cited": 0.4}},
        "out_of_corpus": {"v1": {"abstained_share": 0.5}, "v2": {"abstained_share": 0.98}},
        "v1_in_corpus": {"llama": 0.035, "qwen7b": 0.14, "kappa": 0.3},
        "citation_precision_v2_in_corpus": {"llama": 0.95},
        "fit_gap": {"llama_f_new_minus_existing": -0.02},
    }
    for path, v in over.items():
        node = o
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = v
    return o


def held(o) -> dict[str, bool]:
    return {c["id"]: c["held"] for c in score_claims(PREDICTION, o)}


def test_every_claim_holds_on_the_edges_of_its_band():
    got = score_claims(PREDICTION, fake_outcome())
    assert [c["id"] for c in got] == [c["id"] for c in PREDICTION["claims"]]
    assert all(c["held"] for c in got), [c["id"] for c in got if not c["held"]]


@pytest.mark.parametrize(
    ("override", "missed"),
    [
        ({"headline__llama__f": 0.0451}, {"llama_flag_v2"}),
        ({"headline__llama__lowest_family": "neighbour"}, {"llama_sp"}),
        ({"headline__llama__B": 0.0249}, {"llama_B"}),
        ({"decision__qwen_flagged": 1}, {"qwen_flag_v2"}),
        # Condition 3 is part of both the decision claim and the answered claim.
        ({"decision__condition_3_answers_enough": False}, {"decision", "answered"}),
        ({"decision__decision": "shown"}, {"decision"}),
        ({"v2_by_hop__multihop__abstained_share": 0.1}, {"multihop_harder"}),
        ({"v2_by_hop__multihop__llama": {"f": None}}, {"multihop_harder"}),
        ({"multihop__v2__both_sources_cited": 0.3}, {"multihop_both_cited"}),
        ({"out_of_corpus__v2__abstained_share": 0.99}, {"ooc_refusal"}),
        ({"v1_in_corpus__kappa": None}, {"v1_rates"}),
        ({"citation_precision_v2_in_corpus__llama": 0.9499}, {"llama_precision_v2"}),
        ({"fit_gap__llama_f_new_minus_existing": 0.0201}, {"fit_gap"}),
    ],
)
def test_one_step_outside_a_band_misses_only_those_claims(override, missed):
    got = held(fake_outcome(**override))
    assert {k for k, v in got.items() if not v} == missed


def test_an_unknown_claim_is_refused():
    pred = {**PREDICTION, "claims": [*PREDICTION["claims"], {"id": "new", "held_if": [0, 1]}]}
    with pytest.raises(KeyError):
        score_claims(pred, fake_outcome())


# -- the committed files feed it ---------------------------------------------------


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def test_the_committed_verdicts_have_the_shape_the_scorer_reads():
    """Counts only, all known before scoring: 987 v2 in-corpus final sentences
    over 670 questions, 239 planner-off sentences over 174."""
    v2 = {n: load(n) for n in ("answer_v2_1000_v2_single", "answer_v2_1000_v2_rest")}
    noplan = {"answer_v2_1000_v2_noplan_single": load("answer_v2_1000_v2_noplan_single")}
    for j in ("qwen7b", "llama8b"):
        d = load(f"answer_v2_1000_judged_{j}")
        bi = bound_input(d, v2)
        assert (len(bi), sum(map(len, bi.values()))) == (670, 987)
        bn = bound_input(d, noplan)
        assert (len(bn), sum(map(len, bn.values()))) == (174, 239)
    v1 = load("answer_v2_1000_v1")["answers"]
    in_corpus = [r for k in ("single", "single_new", "multihop") for r in v1[k]]
    # 25 v1 records are flagged answered but kept no sentence; they count as abstained.
    assert sum(not r["abstained"] and not r["sentences"] for r in in_corpus) == 25
    assert answered(in_corpus)["answered"] == 720


# -- condition 2's cause ---------------------------------------------------------

QWEN = "ollama:qwen2.5:7b-instruct"


def v2_files(verifier=QWEN, digest="abc", citations=("d9",)) -> dict:
    return {
        "f": {
            "verifier": verifier,
            "digests": {QWEN: digest},
            "answers": {"multihop": [rec("m0", ("s", list(citations)))]},
        }
    }


FLAG = [{"set": "multihop", "id": "m0", "sentence": 0}]
JUDGE = {"judge": QWEN, "digests": {QWEN: "abc"}}


def test_a_flag_on_a_kept_citation_from_the_same_model_and_digest_is_confirmed():
    c = condition_2_cause(v2_files(), JUDGE, FLAG)
    assert c["same_model_disagreement"] and c["flagged"] == 1


@pytest.mark.parametrize(
    "files",
    [
        v2_files(verifier="ollama:llama3.1:8b"),
        v2_files(digest="other"),
        v2_files(citations=()),
        v2_files(verifier=None),
    ],
)
def test_the_cause_is_not_confirmed_when_any_link_differs(files):
    assert not condition_2_cause(files, JUDGE, FLAG)["same_model_disagreement"]


def test_a_judge_file_without_a_digest_confirms_nothing():
    files = v2_files(digest=None)
    assert not condition_2_cause(files, {"judge": QWEN, "digests": {}}, FLAG)[
        "same_model_disagreement"
    ]


def test_no_flag_confirms_nothing_and_the_reported_verdict_is_decides():
    assert not condition_2_cause(v2_files(), JUDGE, [])["same_model_disagreement"]
    o = run()  # the synthetic files record no verifier, so the cause is not confirmed
    assert o["reported"] == o["decision"]["decision"]


# -- the decision rule's edges and the conventions, pinned one by one --------------


def test_a_7b_flag_fails_condition_2_even_with_its_b_under_the_limit():
    d = decide(0.015, 0.0125, 0.85, 0.79, qwen_flagged=1)
    assert not d["condition_2_qwen_B_below_limit"]
    assert decide(0.015, 0.0125, 0.85, 0.79, qwen_flagged=0)["condition_2_qwen_B_below_limit"]


def test_condition_1_needs_b_strictly_below_the_limit():
    assert not decide(LIMIT, 0.0, 0.9, 0.9, qwen_flagged=0)["condition_1_llama_B_below_limit"]
    assert decide(LIMIT - 1e-6, 0.0, 0.9, 0.9, qwen_flagged=0)["condition_1_llama_B_below_limit"]


def test_condition_3_holds_at_exactly_ten_points_and_fails_just_over():
    assert decide(0.0, 0.0, 0.93, 0.83, qwen_flagged=0)["condition_3_answers_enough"]
    assert not decide(0.0, 0.0, 0.93, 0.8299, qwen_flagged=0)["condition_3_answers_enough"]


def test_design_effect_on_a_known_grouping():
    assert design_effect([1, 3]) == pytest.approx(10 / 4)


def test_a_two_citation_sentence_is_rejected_in_a_family_only_if_both_negatives_are():
    def q(accepted: list[bool]) -> dict:
        neg = {f: [False, False] for f in FAMS}
        neg["retrieved"] = accepted
        return {"q": [{"flagged": False, "negatives": neg}]}

    assert bound(q([False, True]), resamples=5)["sp_per_family"]["retrieved"] == 0.0
    assert bound(q([False, False]), resamples=5)["sp_per_family"]["retrieved"] == 1.0


def test_a_sentence_is_flagged_only_if_none_of_its_citations_is_supported():
    files = {
        "f": {"answers": {"single": [rec("q0", ("one", ["d1", "d2"]), ("none", ["d3", "d4"]))]}}
    }
    pairs = judge_pairs(lambda t, d: d == "d2", files)
    assert sentence_flags({"pairs": pairs}, files) == {("single", "q0"): [False, True]}


def test_the_committed_outcome_is_what_the_scorer_computes_from_the_committed_files():
    """Regenerates results/answer_v2_1000_outcome.json (10,000 resamples) and
    compares every field but generated_at: any drift in the arithmetic fails."""
    committed = json.loads((ROOT / "results" / "answer_v2_1000_outcome.json").read_text())
    committed.pop("generated_at")
    assert json.loads(json.dumps(build_payload())) == committed
