import math

import pytest

from search_engine.bench.answer_stats import agreement, cluster_bootstrap, stats, wilson


def test_wilson_matches_reference_values():
    # Reference: statsmodels proportion_confint(237, 263, method="wilson").
    lo, hi = wilson(237, 263)
    assert lo == pytest.approx(0.85909, abs=1e-5)
    assert hi == pytest.approx(0.93164, abs=1e-5)
    lo, hi = wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.27 < hi < 0.28


def test_kappa_of_identical_and_independent_judges():
    a = [True, True, False, False]
    assert agreement(a, a)["cohen_kappa"] == pytest.approx(1.0)
    # Agreement exactly at chance gives kappa 0.
    r = agreement([True, True, False, False], [True, False, True, False])
    assert r["agreement"] == pytest.approx(0.5) and r["cohen_kappa"] == pytest.approx(0.0)


def test_high_base_rate_agreement_has_low_kappa():
    # 90% yes for both judges, disagreeing on the few no's: 80% agreement, kappa < 0.
    a = [True] * 9 + [False]
    b = [True] * 8 + [False, True]
    r = agreement(a, b)
    assert r["agreement"] == pytest.approx(0.8)
    assert r["only_first_supported"] == 1 and r["only_second_supported"] == 1
    assert r["cohen_kappa"] < 0


def test_cluster_bootstrap_is_wider_than_pairs_when_questions_cluster():
    # 20 questions, each all-supported or all-unsupported, 5 pairs each.
    groups = [[True] * 5] * 18 + [[False] * 5] * 2
    lo, hi = cluster_bootstrap(groups, resamples=2000, seed=1)
    wlo, whi = wilson(90, 100)
    assert lo <= 0.9 <= hi
    assert hi - lo > whi - wlo
    assert cluster_bootstrap(groups, resamples=2000, seed=1) == (lo, hi)


def test_stats_reads_both_verdicts_per_pair():
    pairs = [
        {"qid": "q0", "model_supported": True, "rejudged_supported": True},
        {"qid": "q0", "model_supported": False, "rejudged_supported": True},
        {"qid": "q1", "model_supported": True, "rejudged_supported": False},
    ]
    s = stats({"pairs": pairs, "judge": "ollama:b"}, {"llm": "ollama:a", "judge": "ollama:a"}, 200)
    src, rj = s["judges"]["source"], s["judges"]["rejudge"]
    assert src["self_judged"] and not rj["self_judged"]
    assert (src["supported"], rj["supported"], src["questions_with_pairs"]) == (2, 2, 2)
    assert s["agreement"]["only_second_supported"] == 1
    assert not math.isnan(s["agreement"]["cohen_kappa"])
