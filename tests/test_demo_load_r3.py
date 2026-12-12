"""The r3 outcome's swap flags and idle rate follow from the committed raw numbers."""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_each_windows_swap_flag_follows_the_stated_rule_from_the_run_files():
    flag = load("demo_load_r3_outcome")["swap_flag"]
    limit = flag["limit_swapins"]
    recorded = {(w["run"], w["concurrency"]): w for w in flag["windows"]}
    seen = set()
    for run in ("interleave", "hybrid", "bm25"):
        for r in load(f"demo_load_r3_{run}")["runs"]:
            key = (run, r["concurrency"])
            seen.add(key)
            p, w = r["paging"], recorded[key]
            assert (w["swapins"], w["swapouts"], w["pageins"]) == (
                p["swapins"],
                p["swapouts"],
                p["pageins"],
            )
            assert w["flagged"] == (p["swapouts"] > 0 or p["swapins"] > limit), key
    assert seen == set(recorded)


# The windows each scored claim reads (the cold claim reads none: not measured).
CLAIM_WINDOWS = {
    "hybrid_target": [("hybrid", 1)],
    "hybrid_c1": [("hybrid", 1)],
    "interleave_target": [("interleave", 1)],
    "bm25_c1": [("bm25", 1)],
    "hybrid_c8_qps": [("hybrid", 8), ("bm25", 8)],
    "swap": [(run, c) for run in ("interleave", "hybrid", "bm25") for c in (1, 8, 32)],
    "cold": [],
}


def test_a_claim_is_flagged_exactly_when_a_window_it_reads_is_flagged():
    o = load("demo_load_r3_outcome")
    windows = o["swap_flag"]["windows"]
    flagged_windows = {(w["run"], w["concurrency"]) for w in windows if w["flagged"]}
    assert {c["id"] for c in o["outcomes"]} == set(CLAIM_WINDOWS)
    for c in o["outcomes"]:
        if c["id"] == "cold":
            assert c["held"] is None and c["status"] == "not measured"
            continue
        reads = CLAIM_WINDOWS[c["id"]]
        # The swap claim is about growth over the whole run, not any one window,
        # so a swap-in window does not flag it; every other claim follows its windows.
        expected = False if c["id"] == "swap" else any(w in flagged_windows for w in reads)
        assert c["flagged"] == expected, c["id"]
    assert o["flagged"] == sum(bool(c.get("flagged")) for c in o["outcomes"])


def test_the_idle_rate_behind_the_threshold_comes_from_its_raw_readings():
    rate = load("demo_load_r3_outcome")["swap_flag"]["idle_rate"]
    raw = rate["raw"]
    assert raw["swapins"][1] - raw["swapins"][0] == rate["swapins"]
    assert raw["seconds_apart"] == rate["seconds"]
    assert round(rate["swapins"] * 30 / rate["seconds"]) == rate["per_30s_window"]
