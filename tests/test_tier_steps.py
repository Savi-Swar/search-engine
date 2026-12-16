from search_engine.bench.tier_steps import KEYS, round_medians, slowest, summarize


def work(steps: list[int], scan: int = 2) -> list[dict]:
    return [{key: 0 for key in KEYS} | {"steps": s, "pivot_scan": scan * s} for s in steps]


def test_slowest_takes_the_top_fraction_and_breaks_ties_by_query_order():
    assert slowest([5.0, 9.0, 9.0, 1.0], 0.5) == [1, 2]
    assert slowest([3.0, 1.0], 0.01) == [0]


def test_round_medians_take_each_querys_median_over_rounds():
    raw = {"qids": ["a", "b"], "ns": {"x k=10": [[1, 10], [3, 30], [2, 20]]}}
    assert round_medians(raw, "x", 10) == [2, 20]


def test_groups_use_the_base_arms_slowest_queries_and_committed_times():
    raw = {
        "qids": list("abcd"),
        "parts": ["tune", "held_out", "held_out", "tune"],
        "ns": {"base k=10": [[1, 1, 8, 2]] * 3, "new k=10": [[1, 2, 10, 1]] * 3},
    }
    out = summarize(
        raw, {"base": work([10, 10, 40, 10]), "new": work([5, 10, 20, 5], 3)}, "base", 10, 0.25
    )
    slow = out["new"]["slowest_1pct"]
    assert slow["queries"] == 1 and slow["per_query"]["steps"] == 20
    assert slow["time_over_base"] == 10 / 8 and slow["pivot_scan_per_step"] == 3
    assert out["base"]["slowest_1pct"]["time_over_base"] == 1
    assert out["new"]["held_out"]["per_query"]["steps"] == 15
    assert out["new"]["all"]["time_over_base"] == 14 / 12


def test_paired_ratios_read_the_four_runs_by_which_arm_led():
    from search_engine.bench.tier_steps import paired_over_base, paired_sums

    # one pass, two queries: base led on the first (base, arm, arm, base), followed on the second
    raw = {
        "qids": ["a", "b"],
        "paired": {
            "fp k=10": {"ns": [[[10, 5, 5, 10], [4, 8, 8, 4]]], "base_first": [[True, False]]},
            "t k=10": {"ns": [[[10, 4, 4, 10], [3, 8, 8, 3]]], "base_first": [[True, False]]},
        },
    }
    assert paired_sums(raw, "fp", 10) == ([20, 16], [10, 8])
    assert paired_sums(raw, "t", 10, lead=True) == ([20, 0], [8, 0])
    assert paired_over_base(raw, "t", "fp", 10, [0], True) == (8 / 20) / (10 / 20)
    assert paired_over_base(raw, "t", "fp", 10, [1], False) == (6 / 16) / (8 / 16)


def test_the_slowest_are_the_bases_by_its_median_round_not_the_mean_or_the_arm():
    # rounds whose mean and median disagree: by the mean q0 is the base's
    # slowest (one 100 ns outlier), by the median q1; the arm's own slowest is q2
    raw = {
        "qids": ["q0", "q1", "q2"],
        "parts": ["tune", "held_out", "tune"],
        "ns": {
            "base k=10": [[1, 5, 2], [1, 5, 2], [100, 6, 2]],
            "new k=10": [[1, 1, 9], [2, 1, 9], [3, 2, 9]],
        },
    }
    assert round_medians(raw, "base", 10) == [1, 5, 2]
    out = summarize(raw, {"base": work([10, 20, 30]), "new": work([7, 11, 13])}, "base", 10, 0.34)
    slow = out["new"]["slowest_1pct"]
    assert slow["queries"] == 1 and slow["per_query"]["steps"] == 11
    assert slow["time_over_base"] == 1 / 5
    assert out["base"]["slowest_1pct"]["per_query"]["steps"] == 20
    assert out["new"]["all"]["time_over_base"] == (2 + 1 + 9) / (1 + 5 + 2)


def test_the_committed_steps_file_follows_from_the_two_raw_files():
    """Every field of results/evaluator_ab_hotpotqa_tiers2_steps.json (the
    README table's slowest-1% columns included) is recomputed from the
    committed run's raw times and the committed per-query counters."""
    import gzip
    import json
    import math
    from pathlib import Path

    results = Path(__file__).resolve().parents[1] / "results"
    run = "evaluator_ab_hotpotqa_tiers2"
    steps = json.loads((results / f"{run}_steps.json").read_text())
    with gzip.open(results / f"{run}_raw.json.gz", "rt") as f:
        raw = json.load(f)
    with gzip.open(results / f"{run}_steps_raw.json.gz", "rt") as f:
        counters = json.load(f)
    n = len(raw["qids"])
    work = {
        arm: [{key: c[key][i] for key in KEYS} for i in range(n)] for arm, c in counters.items()
    }
    again = summarize(raw, work, steps["base"], steps["k"], steps["fraction"])

    def same(a, b, where=""):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), where
            for key in a:
                same(a[key], b[key], f"{where}/{key}")
        elif isinstance(a, float) or isinstance(b, float):
            assert math.isclose(a, b, rel_tol=1e-12), where
        else:
            assert a == b, where

    same(steps["arms"], again)
    assert again[steps["base"]]["slowest_1pct"]["queries"] == n // 100
