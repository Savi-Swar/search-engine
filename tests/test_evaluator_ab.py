import random

import pytest

from search_engine import InvertedIndex
from search_engine.bench.evaluator_ab import (
    ARMS,
    norm_table_cost,
    parse_arm,
    round_orders,
    set_arm,
    split_queries,
    summarize,
)


def _index(n=3000, seed=5):
    rng = random.Random(seed)
    ix = InvertedIndex()
    for d in range(n):
        words = [f"w{int(rng.random() ** 3 * 200)}x" for _ in range(3 + rng.randrange(40))]
        ix.add(f"d{d}", " ".join(words))
    ix.build()
    return ix, rng


def test_block_maxscore_is_exact_and_skips_ranges():
    ix, rng = _index()
    qs = [
        " ".join(f"w{rng.randrange(80)}x" for _ in range(1 + rng.randrange(8))) for _ in range(40)
    ]
    assert ix.maxscore and not ix.block_maxscore and not ix.block_max  # defaults unchanged
    for k in (1, 10, 100):
        set_arm(ix, "exhaustive")
        want = [r[0] for r in ix.profile_batch(qs, k=k)]
        got = {}
        for arm in ARMS:
            set_arm(ix, arm)
            rows = ix.profile_batch(qs, k=k)
            assert [r[0] for r in rows] == want, (arm, k)  # same docs, same score bits
            got[arm] = rows
        ms = sum(r[2]["steps"] for r in got["maxscore"])
        bmm = sum(r[2]["steps"] for r in got["block_maxscore"])
        assert sum(r[2]["range_skips"] for r in got["maxscore"]) == 0
        if k == 10:
            assert sum(r[2]["range_skips"] for r in got["block_maxscore"]) > 0
            assert bmm < ms
    set_arm(ix, "block_maxscore")
    assert ix.maxscore and ix.block_maxscore and not ix.block_max


def test_orders_cover_every_permutation_and_split_is_stable():
    orders = round_orders(6)
    assert len(set(orders)) == 6
    for pos in range(3):
        assert {o[pos] for o in orders} == set(ARMS)
    assert round_orders(7)[6] == orders[0]
    five = ("maxscore", "maxscore+pf4", "maxscore+pf8", "maxscore+nt", "maxscore+nt+pf8")
    o5 = round_orders(10, five)
    assert len(set(o5)) == 10 and all(sorted(o) == sorted(five) for o in o5)
    for pos in range(5):
        assert [o[pos] for o in o5].count("maxscore") == 2
    qids = [f"q{i}" for i in range(100)]
    a = split_queries(qids, 1, 0.3)
    assert a == split_queries(list(reversed(qids)), 1, 0.3)
    assert sum(v == "tune" for v in a.values()) == 30


def test_summarize_ratios_per_round_and_part():
    ix, rng = _index(n=800)
    qs = [
        " ".join(f"w{rng.randrange(60)}x" for _ in range(1 + rng.randrange(5))) for _ in range(20)
    ]
    labels = ["tune"] * 6 + ["held_out"] * 14
    set_arm(ix, "exhaustive")
    ref = [r[2] for r in ix.profile_batch(qs, k=10)]
    runs = {}
    for i, arm in enumerate(ARMS):
        set_arm(ix, arm)
        rows = ix.profile_batch(qs, k=10)
        # fixed fake times: arm i takes (i + 1) ns per query in every round
        runs[(arm, 10)] = {
            "ns": [[i + 1] * len(qs)] * 2,
            "work": [r[2] for r in rows],
            "mismatch": [0] * len(qs),
        }
    rows = summarize(runs, {10: ref}, labels, round_orders(2), [10])
    by = {(r["arm"], r["part"]): r for r in rows}
    assert by[("maxscore", "held_out")]["ratio_to_maxscore_median"] == 1.0
    assert by[("block_maxscore", "held_out")]["ratio_to_maxscore_per_round"] == [2.0, 2.0]
    assert by[("block_max", "tune")]["queries"] == 6
    # two rounds: the arms in order, then rotated by one
    assert by[("block_max", "all")]["ratio_to_maxscore_by_first_arm"] == {
        "maxscore": pytest.approx(3.0),
        "block_maxscore": pytest.approx(3.0),
    }
    assert by[("block_maxscore", "held_out")]["per_query"]["range_skips"] >= 0
    assert by[("block_maxscore", "held_out")]["ratio_of_query_minimums"] == 2.0


def test_round_dependence_tells_a_steady_gain_from_a_disturbed_baseline():
    from search_engine.bench.evaluator_ab import round_dependence

    raw = {
        "parts": ["tune", "held_out", "held_out"],
        "ns": {
            # plain MaxScore: rounds of 20, 40, 20 and 28 ns on the held-out queries
            "maxscore k=10": [[9, 10, 10], [9, 20, 20], [9, 10, 10], [9, 14, 14]],
            "maxscore+nt+pf8 k=10": [[9, 9, 9]] * 4,  # the arm: 18 ns every round
        },
    }
    d = round_dependence(raw, "maxscore+nt+pf8", 10)
    assert d["plain_seconds_per_round"] == [pytest.approx(x / 1e9) for x in (20, 40, 20, 28)]
    assert (d["plain_spread"], d["arm_spread"]) == (2.0, 1.0)
    assert d["ratio_per_round"] == [pytest.approx(x) for x in (0.9, 0.45, 0.9, 18 / 28)]
    assert (d["ratio_min"], d["ratio_max"]) == (pytest.approx(0.45), pytest.approx(0.9))
    assert d["ratio_in_plains_three_fastest_rounds"] == [
        pytest.approx(x) for x in (0.9, 0.9, 18 / 28)
    ]
    # the median ratio (0.77) flatters the arm; the quietest rounds say 0.9
    assert d["ratio_of_query_minimums"] == pytest.approx(0.9)
    assert d["correlation_of_plain_seconds_and_ratio"] < -0.9
    tune = round_dependence(raw, "maxscore+nt+pf8", 10, part="tune")
    assert tune["ratio_per_round"] == [1.0] * 4 and tune["ratio_of_query_minimums"] == 1.0
    assert tune["correlation_of_plain_seconds_and_ratio"] is None  # nothing varies


def test_outcome_round_dependence_follows_from_the_raw_times() -> None:
    import gzip
    import json
    from pathlib import Path

    from search_engine.bench.evaluator_ab import round_dependence

    res = Path(__file__).parent.parent / "results"
    out = json.loads((res / "evaluator_ab_outcome.json").read_text())["round_dependence"]
    for ds in ("nq", "hotpotqa"):
        with gzip.open(res / f"evaluator_ab_{ds}_raw.json.gz") as f:
            raw = json.load(f)
        for k in (10, 100):
            assert out[ds][f"k{k}"] == round_dependence(raw, "maxscore+nt+pf8", k)
            for arm in ("block_maxscore", "block_max"):
                want = round_dependence(raw, arm, k)["arm_spread"]
                assert out["other_arms_spread"][ds][f"k{k}"][arm] == want
    # NQ's ratio followed plain MaxScore's round time; HotpotQA's runner was steady
    assert out["nq"]["k10"]["correlation_of_plain_seconds_and_ratio"] < -0.9
    assert out["nq"]["k10"]["plain_spread"] > 1.3 > 1.1 > out["nq"]["k10"]["arm_spread"]
    assert out["hotpotqa"]["k10"]["plain_spread"] < 1.1


def test_total_mismatches_counts_the_rounds_and_the_interleaved_passes():
    from search_engine.bench.evaluator_ab import total_mismatches

    runs = {("maxscore", 10): {"mismatch": [0, 1, 0]}, ("block_max", 10): {"mismatch": [2, 0, 0]}}
    paired = [{"mismatches": 4}, {"mismatches": 0}]
    assert total_mismatches(runs, paired) == 7
    assert total_mismatches({}, paired) == 4  # a run with no rounds still counts its pairs
    assert total_mismatches(runs, []) == 3


def test_run_summary_reports_each_design_the_run_used():
    from search_engine.bench.evaluator_ab import run_summary

    raw = {
        "parts": ["tune", "held_out", "held_out"],
        "ns": {
            # held-out rounds: plain MaxScore 2 ms then 4 ms, the arm 1.8 ms twice
            "maxscore k=10": [[9, 1_000_000, 1_000_000], [9, 2_000_000, 2_000_000]],
            "maxscore+nt+pf8 k=10": [[9, 900_000, 900_000]] * 2,
        },
    }
    held = {
        "ratio_first_touch": 0.5,
        "ratio_repeat": 0.8,
        "ratio_total": 0.6,
        "ratio_first_touch_by_block": [0.4, 0.6, 0.5],
        "ratio_by_first_arm": {"base_first": 0.45, "arm_first": 0.55},
        "base_first_touch_ms_per_query": 4.0,
        "base_repeat_ms_per_query": 2.0,
        "by_query_terms": {"1-2": {"ratio_first_touch": 0.3}},
    }
    result = {
        "machine": {"cpu": "test cpu", "lscpu": {"L3 cache": "32 MiB (1 instance)"}},
        "mismatches": 0,
        "ks": [10, 100],
        "paired": [
            {"arm": "maxscore+nt+pf8", "k": 100, "held_out": held},
            {"arm": "some other arm", "k": 10, "held_out": held},
        ],
    }
    s = run_summary(result, raw, "maxscore+nt+pf8")
    assert (s["cpu"], s["l3_cache"], s["l2_cache"]) == ("test cpu", "32 MiB (1 instance)", None)
    # k=10 was timed in rounds only (the paired row there is another arm's)
    assert set(s["k10"]) == {"rounds"}
    r = s["k10"]["rounds"]
    assert r["ratio_median"] == pytest.approx((0.9 + 0.45) / 2)
    assert (r["ratio_min"], r["ratio_max"]) == (pytest.approx(0.45), pytest.approx(0.9))
    assert (r["plain_spread"], r["arm_spread"]) == (2.0, 1.0)
    # means over both rounds and both held-out queries, in ms
    assert r["plain_ms_per_query"] == pytest.approx(1.5)
    assert r["arm_ms_per_query"] == pytest.approx(0.9)
    # k=100 was timed only inside each query
    assert set(s["k100"]) == {"paired"}
    p = s["k100"]["paired"]
    assert (p["ratio_first_touch"], p["ratio_repeat"], p["ratio_all_four"]) == (0.5, 0.8, 0.6)
    assert (p["ratio_first_touch_by_block_min"], p["ratio_first_touch_by_block_max"]) == (0.4, 0.6)
    assert (p["arm_first_touch_ms_per_query"], p["arm_repeat_ms_per_query"]) == (2.0, 1.6)
    assert p["ratio_first_touch_by_query_terms"] == {"1-2": 0.3}


def test_outcome_unscored_runs_follow_from_the_committed_files() -> None:
    import gzip
    import json
    from pathlib import Path

    from search_engine.bench.evaluator_ab import run_summary

    res = Path(__file__).parent.parent / "results"
    block = json.loads((res / "evaluator_ab_outcome.json").read_text())["unscored_runs"]
    assert set(block["summary"]) == set(block["runs"]) and len(block["summary"]) == 6
    for name, want in block["summary"].items():
        result = json.loads((res / f"evaluator_ab_{name}.json").read_text())
        with gzip.open(res / f"evaluator_ab_{name}_raw.json.gz") as f:
            raw = json.load(f)
        assert result["phase"] == "done" and result["machine"]["extension_build"] == "release"
        assert want == run_summary(result, raw, "maxscore+nt+pf8"), name
        assert want["mismatches"] == 0
        # the interleaved rows carry their own count, whatever the total says
        assert all(row["mismatches"] == 0 for row in result.get("paired", []))
        assert result["mismatches"] == sum(c["mismatches"] for c in result["configs"]) + sum(
            row["mismatches"] for row in result.get("paired", [])
        )
    s = block["summary"]
    # the one steady round-by-round run, and what it gives
    steady = [
        n
        for n, r in s.items()
        if "rounds" in r["k10"] and r["k10"]["rounds"]["plain_spread"] < 1.10
    ]
    assert steady == ["nq_both2"]
    # at k=100 a second run meets the bar, on the same CPU model
    steady100 = [
        n
        for n, r in s.items()
        if "rounds" in r["k100"] and r["k100"]["rounds"]["plain_spread"] < 1.10
    ]
    assert steady100 == ["nq_repeat1", "nq_both2"]
    assert s["nq_repeat1"]["cpu"] == s["nq_both2"]["cpu"]
    assert 0.92 < s["nq_both2"]["k10"]["rounds"]["ratio_median"] < 0.94
    # the two designs part on the small-cache runner only, and through plain MaxScore's time
    small, large = s["nq_both1"]["k10"], s["nq_both2"]["k10"]
    assert small["rounds"]["ratio_median"] - small["paired"]["ratio_first_touch"] > 0.2
    assert large["rounds"]["ratio_median"] - large["paired"]["ratio_first_touch"] < 0.04
    assert (
        small["paired"]["plain_first_touch_ms_per_query"]
        > 1.2 * small["rounds"]["plain_ms_per_query"]
    )
    assert (
        small["paired"]["arm_first_touch_ms_per_query"] < 1.05 * small["rounds"]["arm_ms_per_query"]
    )


def test_readme_run_table_reads_each_design_from_its_own_numbers() -> None:
    from search_engine.readme import AB_NEW, AB_RUNS, J, ab_design, ab_row, evaluator_ab_runs

    # round by round: the scored row's own median and its extreme rounds
    r = ab_design("nq", "rounds", 10)
    row = ab_row("nq", AB_NEW, 10)
    assert r["ratio"] == row["ratio_to_maxscore_median"]
    assert (r["low"], r["high"]) == (
        min(row["ratio_to_maxscore_per_round"]),
        max(row["ratio_to_maxscore_per_round"]),
    )
    assert r["arm_ms"] / r["plain_ms"] == pytest.approx(
        sum(row["seconds_per_round"]) / sum(ab_row("nq", "maxscore", 10)["seconds_per_round"])
    )
    # inside each query: first touch, and the arm's time is the base's times the ratio
    held = J("evaluator_ab_nq_paired")["paired"][0]["held_out"]
    p = ab_design("nq_paired", "paired", 10)
    assert (p["ratio"], p["repeat"]) == (held["ratio_first_touch"], held["ratio_repeat"])
    assert p["low"] <= p["ratio"] <= p["high"]
    assert p["arm_ms"] == pytest.approx(p["plain_ms"] * p["ratio"])
    # a design a run did not use has no row
    assert ab_design("nq_paired", "rounds", 10) is None
    assert ab_design("nq_repeat1", "paired", 10) is None
    table = evaluator_ab_runs().split("\n")
    both = [name for name, _ in AB_RUNS if "both" in name]
    assert len(table) == 2 + len(AB_RUNS) + len(both)
    assert sum("arms alternate inside each query" in line for line in table) == 4


def test_paired_summary_splits_first_touch_from_repeats():
    from search_engine.bench.evaluator_ab import paired_summary

    # two queries, two passes; who leads swaps per query and per pass.
    # base: 100 on first touch, 60 on the repeat; arm: 80 and 60.
    base_led, arm_led = [100, 80, 60, 60], [80, 100, 60, 60]
    pt = {
        "ns": [[base_led, arm_led], [arm_led, base_led]],
        "base_first": [[True, False], [False, True]],
        "mismatches": 0,
    }
    s = paired_summary(pt, ["tune", "held_out"], [3, 6], blocks=2)
    h = s["held_out"]
    assert (h["queries"], h["passes"]) == (1, 2)
    assert h["ratio_first_touch"] == pytest.approx(0.8)  # the cold-cache gain
    assert h["ratio_repeat"] == pytest.approx(1.0)  # nothing left once warm
    assert h["ratio_total"] == pytest.approx(140 / 160)
    assert h["ratio_by_first_arm"] == {
        "base_first": pytest.approx(140 / 160),
        "arm_first": pytest.approx(140 / 160),
    }
    assert h["base_first_touch_ms_per_query"] == pytest.approx(100 / 1e6)
    assert h["base_repeat_ms_per_query"] == pytest.approx(60 / 1e6)
    assert s["all"]["ratio_by_block"] == [pytest.approx(140 / 160)] * 2
    assert s["all"]["ratio_first_touch_by_block"] == [pytest.approx(0.8)] * 2
    # blocks that differ: the second query's first touch gains more than the first's
    two = {
        "ns": [[[100, 80, 60, 60], [50, 100, 60, 60]]],  # base led; then the arm led
        "base_first": [[True, False]],
        "mismatches": 0,
    }
    b = paired_summary(two, ["held_out", "held_out"], [3, 3], blocks=2)["held_out"]
    assert b["ratio_first_touch_by_block"] == [pytest.approx(0.8), pytest.approx(0.5)]
    assert b["ratio_by_block"] == [pytest.approx(140 / 160), pytest.approx(110 / 160)]
    assert s["all"]["by_query_terms"]["3-4"]["ratio_first_touch"] == pytest.approx(0.8)
    assert s["tune"]["queries_faster_than_maxscore"] == 1
    # an arm that only looks faster when it runs second shows up by first arm
    pt["ns"] = [[[100, 50, 50, 100], [100, 100, 100, 100]]]
    pt["base_first"] = [[True, False]]
    skew = paired_summary(pt, ["held_out", "held_out"], [3, 3])["held_out"]
    assert skew["ratio_by_first_arm"] == {"base_first": 0.5, "arm_first": 1.0}


def test_paired_times_interleaves_inside_each_query_and_stays_exact():
    from search_engine.bench.evaluator_ab import paired_times

    ix, rng = _index(n=600)
    qs = [" ".join(f"w{rng.randrange(60)}x" for _ in range(1 + rng.randrange(4))) for _ in range(9)]
    set_arm(ix, "exhaustive")
    ref = [r[0] for r in ix.profile_batch(qs, k=10)]
    seen: list[tuple[str, bool, int]] = []
    real = type(ix).profile_batch

    class Spy:
        def __getattr__(self, name):
            return getattr(ix, name)

        def __setattr__(self, name, value):
            setattr(ix, name, value)

        def profile_batch(self, texts, k):
            seen.append((texts[0], ix.norm_table, ix.prefetch))
            return real(ix, texts, k=k)

    pt = paired_times(Spy(), qs, 10, "maxscore+nt+pf8", 2, ref)
    assert pt["mismatches"] == 0
    assert len(pt["ns"]) == 2 and all(len(four) == 4 for p in pt["ns"] for four in p)
    assert pt["base_first"][0][:3] == [True, False, True]
    assert pt["base_first"][1][:3] == [False, True, False]
    # the first query of pass 0: base, arm, arm, base, all on the same query
    assert seen[:4] == [(qs[0], False, 0), (qs[0], True, 8), (qs[0], True, 8), (qs[0], False, 0)]
    # the second query: arm, base, base, arm
    assert [(t, pf) for _, t, pf in seen[4:8]] == [(True, 8), (False, 0), (False, 0), (True, 8)]
    assert (ix.norm_table, ix.prefetch, ix.maxscore) == (False, 0, True)  # left on plain MaxScore
    # a wrong reference is counted, once per run of the first pass
    bad = paired_times(ix, qs[:1], 10, "maxscore+nt+pf8", 1, [[]])
    assert bad["mismatches"] == 4


def test_hotspots_busy_loop_counts_queries_and_work():
    import time

    from search_engine.bench.eval_hotspots import busy

    ix, rng = _index(n=500)
    qs = [f"w{rng.randrange(40)}x w{rng.randrange(40)}x" for _ in range(70)]
    r = busy(ix, qs, 10, time.monotonic() + 0.2)
    assert r["queries"] >= 50 and r["queries"] % 50 == 0
    assert r["work"]["terms"] > 0 and r["seconds"] >= 0.2


def test_arm_modifiers_are_exact_and_do_the_same_work():
    assert parse_arm("maxscore+nt+pf8") == {
        "base": "maxscore",
        "prefetch": 8,
        "norm_table": True,
        "fused_pivot": False,
        "tiers": 0,
        "ranges": 0,
        "range_mass": False,
        "range_min": 0.0,
    }
    assert parse_arm("maxscore+fp")["fused_pivot"]
    r = parse_arm("maxscore+nt+pf8+fp+r4p+l0.25")
    assert (r["ranges"], r["range_mass"], r["range_min"]) == (4, True, 0.25)
    assert parse_arm("maxscore+r2")["range_mass"] is False
    assert parse_arm("maxscore+nt+pf8+fp+t16")["tiers"] == 16
    for bad in (
        "maxscore+pf0",
        "maxscore+pf256",
        "block_max+nt",
        "wand",
        "maxscore+x",
        "block_maxscore+fp",
        "exhaustive+fp",
        "block_maxscore+t8",
        "exhaustive+t8",
        "maxscore+t1",
        "maxscore+t0",
        "maxscore+t",
        "maxscore+r1",
        "maxscore+r256",
        "maxscore+r2+t8",
        "block_maxscore+r2",
        "maxscore+l0.5",
        "maxscore+r2+lx",
    ):
        with pytest.raises(ValueError):
            parse_arm(bad)
    ix, rng = _index()
    qs = [
        " ".join(f"w{rng.randrange(80)}x" for _ in range(1 + rng.randrange(8))) for _ in range(30)
    ]
    set_arm(ix, "exhaustive")
    want = [r[0] for r in ix.profile_batch(qs, k=10)]
    set_arm(ix, "maxscore")
    plain = ix.profile_batch(qs, k=10)
    for arm in ("maxscore+pf4", "maxscore+nt", "maxscore+nt+pf16", "block_maxscore+nt+pf8"):
        set_arm(ix, arm)
        rows = ix.profile_batch(qs, k=10)
        assert [r[0] for r in rows] == want, arm  # same docs, same score bits
        if arm.startswith("maxscore"):
            assert [r[2] for r in rows] == [r[2] for r in plain], arm  # same steps
    # the fused pivot: same results and steps; pivot_scan also counts the
    # passes dropped when the essential set shrinks
    for arm in ("maxscore+fp", "maxscore+nt+pf8+fp"):
        set_arm(ix, arm)
        assert ix.fused_pivot
        rows = ix.profile_batch(qs, k=10)
        assert [r[0] for r in rows] == want, arm
        for r, p in zip(rows, plain, strict=True):
            assert {**r[2], "pivot_scan": 0} == {**p[2], "pivot_scan": 0}, arm
            assert (
                p[2]["pivot_scan"] <= r[2]["pivot_scan"] <= p[2]["pivot_scan"] + p[2]["terms"] ** 2
            )
    set_arm(ix, "maxscore")
    assert ix.prefetch == 0 and not ix.norm_table and ix.maxscore and not ix.fused_pivot
    assert ix.tiers == 0


def test_tier_arms_are_exact_and_take_candidates_out():
    # lists of 4,096 postings and more are split, so a larger index
    ix, rng = _index(n=12000)
    qs = [
        " ".join(f"w{rng.randrange(40)}x" for _ in range(1 + rng.randrange(8))) for _ in range(40)
    ]
    set_arm(ix, "exhaustive")
    want = [r[0] for r in ix.profile_batch(qs, k=10)]
    set_arm(ix, "maxscore")
    plain = ix.profile_batch(qs, k=10)
    assert ix.tier_table_bytes == 0 and ix.tier_table_stats == (0, 0)
    for arm in ("maxscore+t8", "maxscore+nt+pf8+fp+t8", "maxscore+t64"):
        set_arm(ix, arm)
        assert ix.tiers == int(arm.rsplit("+t", 1)[1])
        rows = ix.profile_batch(qs, k=10)
        assert [r[0] for r in rows] == want, arm  # same docs, same score bits
        for r, p in zip(rows, plain, strict=True):
            for c in ("terms", "postings_total"):
                assert r[2][c] == p[2][c], (arm, c)
        assert sum(r[2]["steps"] for r in rows) < sum(p[2]["steps"] for p in plain), arm
        split, held = ix.tier_table_stats
        assert split > 0 and held > 0 and ix.tier_table_bytes == 8 * held


def test_tier_cost_reports_size_and_build_time_and_leaves_the_tiers_built():
    from search_engine.bench.evaluator_ab import tier_cost

    ix, _ = _index(n=12000)
    with pytest.raises(ValueError):
        tier_cost(ix, "maxscore+nt", "w1x w2x", 10)
    t = tier_cost(ix, "maxscore+nt+pf8+fp+t16", "w1x w2x", 10)
    assert t["bytes_before_first_use"] == 0 and t["arm"] == "maxscore+nt+pf8+fp+t16"
    assert t["bytes"] == 8 * t["postings_held"] == ix.tier_table_bytes > 0
    assert (t["terms_split"], t["postings_held"]) == ix.tier_table_stats
    assert t["postings_held_share"] == t["postings_held"] / ix.num_postings
    assert t["first_query_ms"] > 0 and t["build_ms"] == pytest.approx(
        t["first_query_ms"] - t["same_query_again_ms"]
    )
    assert ix.tiers == 0  # back on plain MaxScore, the tiers still cached
    assert ix.tier_table_bytes == t["bytes"]


def test_norm_table_cost_reports_size_and_build_time():
    ix, _ = _index(n=2000)
    assert norm_table_cost(ix, ARMS, "w1x w2x", 10) is None and ix.norm_table_bytes == 0
    t = norm_table_cost(ix, ("maxscore", "maxscore+nt+pf8"), "w1x w2x", 10)
    assert t["bytes_before_first_use"] == 0
    assert t["bytes"] == 4 * ix.num_docs == ix.norm_table_bytes and t["bytes_per_doc"] == 4
    assert t["first_query_ms"] > 0 and t["build_ms"] == pytest.approx(
        t["first_query_ms"] - t["same_query_again_ms"]
    )
    assert not ix.norm_table and ix.prefetch == 0  # back on plain MaxScore


def test_outcome_claims_follow_from_the_committed_runs() -> None:
    """Every claim's value and verdict in the outcome is recomputed here from
    the two committed result files and the prediction's thresholds."""
    import json
    from pathlib import Path

    res = Path(__file__).parent.parent / "results"
    runs = {
        ds: json.loads((res / f"evaluator_ab_{ds}.json").read_text()) for ds in ("nq", "hotpotqa")
    }
    out = json.loads((res / "evaluator_ab_outcome.json").read_text())
    pred = json.loads((res / "evaluator_ab_prediction.json").read_text())
    new = "maxscore+nt+pf8"

    def row(ds: str, arm: str, k: int) -> dict:
        return next(
            r
            for r in runs[ds]["configs"]
            if r["part"] == "held_out" and r["arm"] == arm and r["k"] == k
        )

    def ratio(ds: str, arm: str, k: int) -> float:
        return row(ds, arm, k)["ratio_to_maxscore_median"]

    cells = [(ds, k) for ds in ("nq", "hotpotqa") for k in (10, 100)]
    expected = {
        "exact": all(r["mismatches"] == 0 for r in runs.values()),
        "nq_k10": ratio("nq", new, 10) <= 0.92,
        "nq_k100": ratio("nq", new, 100) <= 0.95,
        "hotpotqa_k10": ratio("hotpotqa", new, 10) <= 0.93,
        "hotpotqa_k100": ratio("hotpotqa", new, 100) <= 0.96,
        "every_round_faster": all(
            row(ds, new, k)["ratio_to_maxscore_max"] < 1.0 for ds, k in cells
        ),
        "floor_k10": all(ratio(ds, new, 10) <= 0.90 for ds in runs),
        "block_max_wand_slower": all(ratio(ds, "block_max", k) > 1.0 for ds, k in cells),
        "block_maxscore_slower": all(ratio(ds, "block_maxscore", k) >= 1.2 for ds, k in cells),
        "table_size": all(r["norm_table"]["bytes"] == 4 * r["docs"] for r in runs.values()),
        "table_build": all(r["norm_table"]["build_ms"] <= 60 for r in runs.values()),
    }
    assert [c["id"] for c in pred["claims"]] == list(expected)
    assert {c["id"]: c["held"] for c in out["claims"]} == expected
    assert (out["held"], out["of"]) == (sum(expected.values()), len(expected))
    by_id = {c["id"]: c["value"] for c in out["claims"]}
    assert by_id["nq_k10"] == ratio("nq", new, 10)
    assert by_id["hotpotqa_k10"] == ratio("hotpotqa", new, 10)
    assert by_id["every_round_faster"]["nq_k10"] == row("nq", new, 10)["ratio_to_maxscore_max"]
    # the runs are the pushed prediction's: same arms, rounds and both cutoffs
    for r in runs.values():
        assert r["arms"] == ["maxscore", new, "block_maxscore", "block_max"]
        assert (r["rounds"], r["ks"], r["machine"]["extension_build"]) == (8, [10, 100], "release")


def test_run_times_the_packed_format_and_rebuilds_tiers_untimed(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from search_engine.bench import evaluator_ab

    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr(evaluator_ab, "RESULTS_DIR", results)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.delenv("OUT", raising=False)
    rng = random.Random(3)
    corpus = [
        (
            f"d{d}",
            " ".join(f"w{int(rng.random() ** 3 * 60)}x" for _ in range(3 + rng.randrange(30))),
        )
        for d in range(9000)
    ]
    queries = {f"q{i}": f"w{i % 7}x w{(3 * i) % 11}x w{i % 5}x" for i in range(40)}
    monkeypatch.setattr(evaluator_ab, "download", lambda name: tmp_path)
    monkeypatch.setattr(evaluator_ab, "split_for", lambda name: "test")
    monkeypatch.setattr(evaluator_ab, "judged_queries", lambda d, split: (queries, {}))
    monkeypatch.setattr(evaluator_ab, "iter_corpus", lambda d: iter(corpus))
    args = argparse.Namespace(
        dataset="toy",
        k=[10],
        arms=["maxscore", "maxscore+nt+pf8+fp", "maxscore+nt+pf8+fp+t8", "maxscore+nt+pf8+fp+t16"],
        rounds=2,
        max_queries=4000,
        seed=0,
        tune_fraction=0.3,
        paired_arms=[],
        paired_passes=1,
        packed=True,
        out="toy_ab",
    )
    timed: list[tuple[int, int]] = []  # (tiers, tier table bytes) at each timed batch
    real = evaluator_ab.InvertedIndex

    class Spy:
        def __init__(self, *a, **kw):
            self.ix = real(*a, **kw)

        def __getattr__(self, name):
            return getattr(self.ix, name)

        def __setattr__(self, name, value):
            if name == "ix":
                object.__setattr__(self, name, value)
            else:
                setattr(self.ix, name, value)

        def profile_batch(self, texts, k, **kw):
            if len(texts) > 1:
                timed.append((self.ix.tiers, self.ix.tier_table_bytes))
            return self.ix.profile_batch(texts, k=k, **kw)

    monkeypatch.setattr(evaluator_ab, "InvertedIndex", Spy)
    assert evaluator_ab.run(args) == 0
    out = __import__("json").loads((results / "toy_ab.json").read_text())
    assert out["is_packed"] is True and out["mismatches"] == 0
    tier_rounds = [(t, b) for t, b in timed if t]
    assert sorted({t for t, _ in tier_rounds}) == [8, 16] and len(tier_rounds) == 4
    # every timed tier batch found its own tiers already built
    assert all(b > 0 for _, b in tier_rounds)
    sizes = {t: {b for u, b in tier_rounds if u == t} for t in (8, 16)}
    assert all(len(v) == 1 for v in sizes.values()) and sizes[8] != sizes[16]


def _toy_ab(tmp_path, monkeypatch, arms, paired_arms=(), wrap=None) -> tuple[int, dict, dict]:
    """evaluator_ab.run on a small synthetic dataset; returns (rc, summary, raw)."""
    import argparse
    import gzip
    import json

    from search_engine.bench import evaluator_ab

    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr(evaluator_ab, "RESULTS_DIR", results)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.delenv("OUT", raising=False)
    rng = random.Random(5)
    corpus = [
        (
            f"d{d}",
            " ".join(f"w{int(rng.random() ** 3 * 60)}x" for _ in range(3 + rng.randrange(30))),
        )
        for d in range(6000)
    ]
    queries = {f"q{i}": f"w{i % 7}x w{(3 * i) % 11}x w{i % 5}x w{i % 13}x" for i in range(40)}
    monkeypatch.setattr(evaluator_ab, "download", lambda name: tmp_path)
    monkeypatch.setattr(evaluator_ab, "split_for", lambda name: "test")
    monkeypatch.setattr(evaluator_ab, "judged_queries", lambda d, split: (queries, {}))
    monkeypatch.setattr(evaluator_ab, "iter_corpus", lambda d: iter(corpus))
    if wrap is not None:
        monkeypatch.setattr(evaluator_ab, "InvertedIndex", wrap(evaluator_ab.InvertedIndex))
    args = argparse.Namespace(
        dataset="toy",
        k=[10],
        arms=list(arms),
        rounds=3,
        max_queries=4000,
        seed=0,
        tune_fraction=0.3,
        paired_arms=list(paired_arms),
        paired_passes=2,
        packed=False,
        out="toy_ranges",
    )
    rc = evaluator_ab.run(args)
    summary = json.loads((results / "toy_ranges.json").read_text())
    with gzip.open(results / "toy_ranges_raw.json.gz", "rt") as f:
        raw = json.load(f)
    return rc, summary, raw


def test_range_arms_are_exact_every_round_and_report_cpu(tmp_path, monkeypatch):
    arms = ("maxscore", "maxscore+nt+pf8+fp", "maxscore+nt+pf8+fp+r2+l0", "maxscore+nt+pf8+r3p")
    rc, out, raw = _toy_ab(tmp_path, monkeypatch, arms, paired_arms=[arms[2]])
    assert rc == 0 and out["mismatches"] == 0
    rows = {c["arm"]: c for c in out["configs"] if c["part"] == "all"}
    for arm in arms:
        assert rows[arm]["cpu_ms_per_query"] > 0
        assert len(rows[arm]["cpu_ratio_to_maxscore_per_round"]) == 3
    # l0: every query splits; without +lX the default 0.0 splits them all too
    assert rows[arms[2]]["per_query"]["ranges"] == 2
    assert rows[arms[3]]["per_query"]["ranges"] == 3
    assert rows[arms[1]]["per_query"]["ranges"] == 0
    assert len(raw["cpu"][f"{arms[2]} k=10"]) == 3


def test_a_wrong_result_in_a_later_round_is_counted(tmp_path, monkeypatch):
    # a range arm's pruning depends on timing, so every round is checked, not
    # only the first: corrupt one top-k in the second timed round of the arm
    calls = {"n": 0}

    def wrap(real):
        class Spy:
            def __init__(self, *a, **kw):
                object.__setattr__(self, "ix", real(*a, **kw))

            def __getattr__(self, name):
                return getattr(self.ix, name)

            def __setattr__(self, name, value):
                setattr(self.ix, name, value)

            def profile_batch(self, texts, k, **kw):
                rows = self.ix.profile_batch(texts, k=k, **kw)
                if len(texts) > 1 and self.ix.ranges:
                    calls["n"] += 1
                    if calls["n"] == 2:
                        top, ns, w = rows[0]
                        rows[0] = (top[::-1], ns, w)
                return rows

        return Spy

    arms = ("maxscore", "maxscore+r2")
    rc, out, _ = _toy_ab(tmp_path, monkeypatch, arms, wrap=wrap)
    assert calls["n"] == 3
    assert rc == 1 and out["mismatches"] == 1
