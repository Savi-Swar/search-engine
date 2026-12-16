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
