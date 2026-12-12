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


def test_the_flagged_claims_are_the_ones_on_a_flagged_window():
    o = load("demo_load_r3_outcome")
    windows = o["swap_flag"]["windows"]
    flagged_windows = {(w["run"], w["concurrency"]) for w in windows if w["flagged"]}
    on_hybrid_c1 = {"hybrid_target", "hybrid_c1"}
    for c in o["outcomes"]:
        if c["id"] in on_hybrid_c1:
            assert c["flagged"] == (("hybrid", 1) in flagged_windows)
    assert o["flagged"] == sum(bool(c.get("flagged")) for c in o["outcomes"])


def test_the_idle_rate_behind_the_threshold_comes_from_its_raw_readings():
    rate = load("demo_load_r3_outcome")["swap_flag"]["idle_rate"]
    raw = rate["raw"]
    assert raw["swapins"][1] - raw["swapins"][0] == rate["swapins"]
    assert raw["seconds_apart"] == rate["seconds"]
    assert round(rate["swapins"] * 30 / rate["seconds"]) == rate["per_30s_window"]
