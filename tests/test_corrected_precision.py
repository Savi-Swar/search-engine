import pytest

from search_engine.bench.corrected_precision import corrected, rogan_gladen


def test_perfect_judge_needs_no_correction():
    assert rogan_gladen(0.9, 1.0, 1.0) == pytest.approx(0.9)


def test_lenient_judge_is_corrected_down():
    # A judge that accepts 30% of unsupported pairs and all supported ones:
    # true rate 0.8 is observed as 0.8 + 0.2 * 0.3 = 0.86.
    assert rogan_gladen(0.86, 1.0, 0.7) == pytest.approx(0.8)


def test_chance_level_judge_cannot_correct_and_result_is_clipped():
    assert rogan_gladen(0.5, 0.5, 0.5) is None
    assert rogan_gladen(0.99, 0.9, 0.9) == 1.0
    assert rogan_gladen(0.01, 0.9, 0.9) == 0.0


def test_corrected_interval_contains_the_point_and_widens_with_less_validation():
    groups = [[True, True], [True, False], [True], [True, True, True], [False]] * 10
    big = {
        "a": [(True, True)] * 80
        + [(True, False)] * 20
        + [(False, False)] * 70
        + [(False, True)] * 30
    }
    small = {
        "a": [(True, True)] * 8 + [(True, False)] * 2 + [(False, False)] * 7 + [(False, True)] * 3
    }
    rb = corrected(groups, big, resamples=1000, seed=3)
    rs = corrected(groups, small, resamples=1000, seed=3)
    assert rb["judge_recall"] == pytest.approx(0.8)
    assert rb["judge_specificity"] == pytest.approx(0.7)
    assert rb["bootstrap95"][0] <= rb["corrected_precision"] <= rb["bootstrap95"][1]
    assert (rs["bootstrap95"][1] - rs["bootstrap95"][0]) > (
        rb["bootstrap95"][1] - rb["bootstrap95"][0]
    )


def test_closer_pairs_split_scifact_expertqa_and_science_subset():
    from search_engine.bench.corrected_precision import closer_pairs

    verdicts = [
        {"source": "SciFact", "human_supported": True, "judge_supported": True},
        {"source": "ExpertQA-full", "science": True, "human_supported": False,
         "judge_supported": True},
        {"source": "ExpertQA-full", "science": False, "human_supported": True,
         "judge_supported": False},
    ]  # fmt: skip
    by = closer_pairs({"verdicts": verdicts})
    assert by["SciFact"] == {"SciFact": [(True, True)]}
    assert by["ExpertQA-full"] == {"ExpertQA-full": [(False, True), (True, False)]}
    assert by["ExpertQA-science"] == {"ExpertQA-science": [(False, True)]}


def test_unidentifiable_correction_is_not_reported():
    # the judge accepts 95% of our pairs but its recall is only 0.8
    groups = [[True] * 19 + [False]] * 5
    val = {"a": [(True, True)] * 80 + [(True, False)] * 20 + [(False, False)] * 100}
    r = corrected(groups, val, resamples=500, seed=1)
    assert r["identifiable"] is False
    assert r["corrected_precision"] is None and r["bootstrap95"] is None
    assert r["accept_rate_range_if_rates_transfer"] == pytest.approx([0.0, 0.8])
    assert r["identifiable_in_resamples"] < 0.05
