"""The 1,000-question evaluation's decision rule (DESIGN.md 2.6) as code."""

from __future__ import annotations

import math
import random

import pytest

from search_engine.bench.answer_v2_bound import (
    FAMILIES,
    RESAMPLES,
    SEED,
    beta_cdf,
    beta_ppf,
    bound,
    clopper_pearson_upper,
    decide,
    design_effect,
)

# -- the Beta quantile ---------------------------------------------------------


@pytest.mark.parametrize("b", [1.0, 2.5, 162.7, 696.2])
def test_beta_ppf_matches_the_closed_form_for_a_equal_1(b: float):
    # Beta(1, b): cdf 1 - (1 - t)^b, so the q quantile is 1 - (1 - q)^(1 / b).
    for q in (0.025, 0.5, 0.975):
        assert beta_ppf(q, 1.0, b) == pytest.approx(1 - (1 - q) ** (1 / b), abs=1e-9)


@pytest.mark.parametrize("a", [1.0, 3.7, 40.0])
def test_beta_ppf_matches_the_closed_form_for_b_equal_1(a: float):
    for q in (0.025, 0.5, 0.975):
        assert beta_ppf(q, a, 1.0) == pytest.approx(q ** (1 / a), abs=1e-9)


@pytest.mark.parametrize(("a", "b"), [(4.797, 692.4), (2.0, 3.0), (0.5, 0.5), (30.0, 12.0)])
def test_beta_is_symmetric_and_the_quantile_inverts_the_cdf(a: float, b: float):
    for x in (0.001, 0.2, 0.5, 0.9):
        assert beta_cdf(x, a, b) == pytest.approx(1 - beta_cdf(1 - x, b, a), abs=1e-10)
    for q in (0.025, 0.975):
        assert beta_cdf(beta_ppf(q, a, b), a, b) == pytest.approx(q, abs=1e-9)
        assert beta_ppf(q, a, b) == pytest.approx(1 - beta_ppf(1 - q, b, a), abs=1e-9)


def test_beta_ppf_agrees_with_scipy_where_scipy_is_installed():
    stats = pytest.importorskip("scipy.stats")
    for a, b in [(4.797, 692.4), (1.0, 696.2), (14.3, 618.0), (0.7, 2.2)]:
        for q in (0.025, 0.975):
            assert beta_ppf(q, a, b) == pytest.approx(stats.beta.ppf(q, a, b), rel=1e-7)


def test_design_effect_ignores_questions_with_no_sentence():
    assert design_effect([1, 1, 2, 0]) == pytest.approx(6 / 4)
    assert design_effect([1] * 50) == 1.0


def test_clopper_pearson_upper_reduces_to_the_exact_binomial_end():
    # d = 1: x = 0 of n has upper end 1 - 0.025^(1 / n), the exact binomial one.
    assert clopper_pearson_upper(0, 100) == pytest.approx(1 - 0.025 ** (1 / 100), abs=1e-9)
    assert clopper_pearson_upper(5, 5) == 1.0
    # A larger design effect means fewer effective sentences, so a wider interval.
    assert clopper_pearson_upper(3, 1000, d=1.58) > clopper_pearson_upper(3, 1000, d=1.0)


@pytest.mark.parametrize(
    ("n", "x", "clears"),
    [(1100, 0, True), (1100, 6, True), (1100, 7, False), (900, 4, True), (900, 5, False)],
)
def test_the_plans_own_size_figures(n: int, x: int, clears: bool):
    # DESIGN.md 2.6, "Size": with d = 1.58 and sp's lower end 0.73, none of 1,100
    # flagged gives about 0.7%; up to 6 flagged still clears 2%, 7 does not; with
    # 900 sentences the limit is 4.
    b = clopper_pearson_upper(x, n, d=1.58) / 0.73
    assert (b < 0.02) is clears, b
    if x == 0:
        assert b == pytest.approx(0.0072, abs=0.0003)


# -- f, sp and B ---------------------------------------------------------------


def sentence(flagged: bool, **neg: list[bool]) -> dict:
    return {"flagged": flagged, "negatives": {f: neg.get(f, [False]) for f in FAMILIES}}


def test_f_and_sp_by_family_on_a_hand_example():
    qs = {
        "q1": [
            sentence(False),  # every negative rejected
            # two citations: rejected in 'retrieved' only if both negatives are
            sentence(True, retrieved=[False, True]),
        ],
        "q2": [sentence(False, neighbour=[True])],
        "q3": [sentence(False, retrieved=[])],  # no retrieved negative: not rejected
    }
    r = bound(qs, resamples=200)
    assert r["final_sentences"] == 4 and r["flagged"] == 1 and r["f"] == 0.25
    assert r["sp_per_family"] == {"retrieved": 0.5, "neighbour": 0.75, "random": 1.0}
    assert r["lowest_family"] == "retrieved" and r["sp"] == 0.5
    assert r["ratio"] == 0.5
    assert r["design_effect"] == pytest.approx((4 + 1 + 1) / 4)


def test_identical_questions_collapse_the_bootstrap_and_cp_decides():
    # With no sentence flagged, the bootstrap upper end is 0 and B is the
    # Clopper-Pearson end; the plan names this case explicitly.
    qs = {f"q{i}": [sentence(False)] for i in range(300)}
    r = bound(qs, resamples=500)
    assert r["bootstrap_upper"] == 0.0 and r["sp_bootstrap_2_5"] == 1.0
    assert r["B"] == r["clopper_pearson_upper"] == pytest.approx(1 - 0.025 ** (1 / 300))


def test_bound_is_deterministic_under_its_fixed_seed_and_moves_questions_together():
    qs = {f"q{i}": [sentence(i % 7 == 0, retrieved=[i % 5 == 0])] * (1 + i % 3) for i in range(120)}
    a, b = bound(qs, resamples=1000), bound(qs, resamples=1000)
    assert a == b
    assert a["bootstrap_upper"] >= a["ratio"] and a["B"] >= a["bootstrap_upper"]
    assert math.isfinite(a["B"])


def test_lowest_family_is_chosen_inside_each_resample():
    # 'random' rejects everything; 'retrieved' and 'neighbour' trade places by
    # question, so a per-resample minimum is never above either fixed family.
    qs = {}
    for i in range(60):
        if i % 2:
            qs[f"q{i}"] = [sentence(False, retrieved=[True], neighbour=[False])]
        else:
            qs[f"q{i}"] = [sentence(i % 6 == 0, retrieved=[False], neighbour=[True])]
    r = bound(qs, resamples=2000)
    assert r["sp_per_family"]["retrieved"] == r["sp_per_family"]["neighbour"] == 0.5
    # In every resample the two families' rates add to 1, so the lower of them is
    # at most 0.5; a family fixed from the full sample would exceed 0.5 in about
    # half the resamples.
    assert r["sp_bootstrap95"][1] <= 0.5
    assert r["sp_bootstrap95"][0] == r["sp_bootstrap_2_5"] < 0.5


def test_empty_input_is_refused():
    with pytest.raises(ValueError):
        bound({"q1": []})


# -- the decision --------------------------------------------------------------


@pytest.mark.parametrize(
    ("llama", "qwen", "flagged", "v1", "v2", "decision"),
    [
        (0.015, 0.007, 0, 0.93, 0.88, "shown"),
        (0.045, 0.007, 0, 0.93, 0.88, "not shown"),
        (0.015, 0.007, 0, 0.93, 0.80, "not met: reached by refusing"),
        (0.015, 0.030, 0, 0.93, 0.88, "no result quoted"),
        (0.045, 0.030, 0, 0.93, 0.70, "no result quoted"),
        (0.020, 0.007, 0, 0.93, 0.83, "not shown"),  # B must be strictly below 2%
        (0.015, 0.020, 0, 0.93, 0.88, "no result quoted"),  # for the 7B judge too
        (0.015, 0.007, 0, 0.93, 0.83, "shown"),  # exactly 10 points below still answers enough
        # One 7B flag in about 1,000 sentences keeps its B under 2%, but the plan
        # stops every result until the cause is written up.
        (0.015, 0.007, 1, 0.93, 0.88, "no result quoted"),
        (0.045, 0.007, 3, 0.93, 0.70, "no result quoted"),
    ],
)
def test_decide_follows_what_the_plan_says_is_reported(llama, qwen, flagged, v1, v2, decision):
    d = decide(llama, qwen, v1, v2, qwen_flagged=flagged)
    assert d["decision"].startswith(decision)
    assert d["condition_3_answers_enough"] is (round(v1 - v2, 9) <= 0.10)
    assert d["condition_2_qwen_B_below_limit"] is (qwen < 0.02 and flagged == 0)


# -- the conventions, recomputed independently on a fixed input ----------------


def mixed_input() -> dict[str, list[dict]]:
    """Some flags, 1 to 4 sentences per question, families that disagree, two
    citations on some sentences, one empty question."""
    rng = random.Random(99)
    qs: dict[str, list[dict]] = {"q_empty": []}
    for i in range(80):
        sents = []
        for _ in range(1 + i % 4):
            c = 1 + (rng.random() < 0.2)
            sents.append(
                {
                    "flagged": rng.random() < 0.06,
                    "negatives": {
                        "retrieved": [rng.random() < 0.25 for _ in range(c)],
                        "neighbour": [rng.random() < 0.10 for _ in range(c)],
                        "random": [rng.random() < 0.02 for _ in range(c)],
                    },
                }
            )
        qs[f"q{i:02d}"] = sents
    return qs


def test_bound_matches_an_independent_recomputation_of_every_convention():
    qs = mixed_input()
    r = bound(qs)
    groups = [qs[q] for q in sorted(qs) if qs[q]]
    ms = [len(g) for g in groups]
    assert len(set(ms)) == 4 and len(groups) == 80

    def rates(gs):
        ss = [s for g in gs for s in g]
        f = sum(s["flagged"] for s in ss) / len(ss)
        sp = [
            sum(bool(s["negatives"][fam]) and not any(s["negatives"][fam]) for s in ss) / len(ss)
            for fam in FAMILIES
        ]
        return f, min(sp)

    rng = random.Random(SEED)
    ratios, sps = [], []
    for _ in range(RESAMPLES):
        f, sp = rates([groups[rng.randrange(len(groups))] for _ in groups])
        ratios.append(f / sp)
        sps.append(sp)
    ratios.sort()
    sps.sort()
    assert r["bootstrap_upper"] == ratios[9749]  # the 97.5th percentile
    assert r["sp_bootstrap_2_5"] == sps[250]  # the 2.5th percentile
    assert r["sp_bootstrap95"] == [sps[250], sps[9749]]

    d = design_effect(ms)
    assert d != 1.0 and r["design_effect"] == d
    x, n = r["flagged"], r["final_sentences"]
    assert 0 < x < n
    assert r["clopper_pearson_f_upper"] == clopper_pearson_upper(x, n, d)
    assert r["clopper_pearson_upper"] == r["clopper_pearson_f_upper"] / r["sp_bootstrap_2_5"]
    assert r["sp_bootstrap_2_5"] != r["sp"]  # so dividing by the point sp would differ
    assert r["B"] == max(r["bootstrap_upper"], r["clopper_pearson_upper"])
