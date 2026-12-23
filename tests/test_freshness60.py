"""bench/freshness60.py: every claim and the row decision can fail on
hand-made blocks, and the outcome command keeps its prose keys."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from search_engine.bench import freshness60 as f60

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["current", "tiered", "tiered", "current"]


def draft() -> dict:
    return json.loads((ROOT / "results" / "freshness60_prediction_draft.json").read_text())


def block(n: int, arm: str, *, p99: float, mx: float, search: float, seen: int = 1200) -> dict:
    return {
        "block": n,
        "arm": arm,
        "docs": 1200,
        "docs_seen": seen,
        "visible_s": {"scheduled_to_seen": {"p50": p99 / 2, "p99": p99, "max": mx, "n": seen}},
        "search_ms": {
            "n_scheduled": 6000,
            "n_ok": 6000,
            "n_failed": 0,
            "service": {"p50": 3.0, "p99": search, "max": search * 2, "n": 6000},
        },
        "events": {"segments_max": 9},
        "upkeep": {"refreshes": 120, "merges": 5, "merge_errors": 0},
        "errors": {},
    }


def good_run() -> dict:
    """A run in which every claim holds: current shows the stall, tiered not."""
    cfg = f60.command_args(draft())
    return {
        "phase": "done",
        "order": ORDER,
        "config": {k: cfg[k] for k in f60.COMPARED},
        "blocks": [
            block(0, "current", p99=12.0, mx=13.0, search=700.0),
            block(1, "tiered", p99=1.2, mx=1.5, search=20.0),
            block(2, "tiered", p99=1.1, mx=1.4, search=25.0),
            block(3, "current", p99=11.0, mx=12.5, search=650.0),
        ],
    }


def held(run: dict) -> dict[str, bool]:
    return {k: c["held"] for k, c in f60.score(run, draft())["claims"].items()}


def test_the_good_run_holds_every_claim_and_meets_the_row() -> None:
    s = f60.score(good_run(), draft())
    assert all(held(good_run()).values()) and s["held"] == s["of"] == 7
    assert s["row_decision"] == {"met_if_all_hold": f60.ROW, "met": True}
    assert s["config_check"] == []
    c = s["claims"]
    # lt claims take the worst tiered block, gt the mildest current block
    assert c["tiered_max_60"]["value"] == 1.5 and c["tiered_p99_2"]["value"] == 1.2
    assert c["tiered_search_p99_100"]["value"] == 25.0
    assert c["current_control"]["value"] == 11.0
    assert c["seen_all"]["value"] == 0 and c["tiered_search_failed"]["value"] == 0
    assert [b["arm"] for b in s["blocks"]] == ORDER


# (claim, how to break it in a copy of the good run, decides the row)
BREAKS = [
    ("seen_all", lambda r: r["blocks"][0].update(docs_seen=1199), True),
    (
        "tiered_max_60",
        lambda r: r["blocks"][2]["visible_s"]["scheduled_to_seen"].update(max=60.0),
        True,
    ),
    (
        "tiered_p99_2",
        lambda r: r["blocks"][1]["visible_s"]["scheduled_to_seen"].update(p99=2.0),
        False,
    ),
    (
        "tiered_search_p99_100",
        lambda r: r["blocks"][2]["search_ms"]["service"].update(p99=100.0),
        True,
    ),
    ("tiered_search_p99", lambda r: r["blocks"][1]["search_ms"]["service"].update(p99=50.0), False),
    (
        "current_control",
        lambda r: r["blocks"][3]["visible_s"]["scheduled_to_seen"].update(p99=8.0),
        False,
    ),
    (
        "tiered_search_failed",
        lambda r: r["blocks"][2]["search_ms"].update(n_failed=1),
        True,
    ),
]


@pytest.mark.parametrize(("claim", "brk", "decides"), BREAKS, ids=[b[0] for b in BREAKS])
def test_each_claim_fails_alone_at_its_bound(claim, brk, decides) -> None:
    r = good_run()
    brk(r)
    h = held(r)
    assert not h[claim]
    # what else may fall with it: the 50 ms claim under a 100 ms p99, and a
    # current block's due-to-seen once one of its documents is unseen
    also = {"tiered_search_p99_100": {"tiered_search_p99"}, "seen_all": {"current_control"}}
    assert {k for k, v in h.items() if not v} - {claim} == also.get(claim, set())
    assert f60.score(r, draft())["row_decision"]["met"] is (not decides)


def test_just_inside_each_bound_holds() -> None:
    r = good_run()
    r["blocks"][1]["visible_s"]["scheduled_to_seen"].update(p99=1.999, max=59.99)
    r["blocks"][2]["search_ms"]["service"].update(p99=49.99)
    r["blocks"][0]["visible_s"]["scheduled_to_seen"].update(p99=8.001)
    assert all(held(r).values())


def test_one_bad_block_of_an_arm_is_enough() -> None:
    r = good_run()
    r["blocks"][2]["visible_s"]["scheduled_to_seen"].update(p99=3.0)  # the other tiered is fine
    assert not held(r)["tiered_p99_2"]
    r = good_run()
    r["blocks"][0]["visible_s"]["scheduled_to_seen"].update(p99=5.0)  # the other current is 11
    assert not held(r)["current_control"]


def test_a_missing_or_misplaced_block_is_not_held() -> None:
    r = good_run()
    del r["blocks"][3]  # a killed runner: the last current block never finished
    h = held(r)
    assert not h["current_control"] and not h["seen_all"]
    assert h["tiered_max_60"] and h["tiered_search_p99_100"]
    r = good_run()
    del r["blocks"][1]
    h = held(r)
    assert not any(h[c] for c in ("tiered_max_60", "tiered_p99_2", "tiered_search_p99", "seen_all"))
    assert f60.score(r, draft())["blocks"][1] == {"block": 1, "arm": "tiered", "missing": True}
    r = good_run()
    r["blocks"][1]["arm"] = "current"  # the right number of blocks, a wrong arm in a place
    assert not held(r)["tiered_max_60"]
    r = good_run()
    r["blocks"] = []
    assert not any(held(r).values())


def test_a_block_with_an_unseen_document_has_no_due_to_seen() -> None:
    r = good_run()
    r["blocks"][1]["docs_seen"] = 1199  # its seen documents were all quick
    h = held(r)
    assert not h["seen_all"] and not h["tiered_max_60"] and not h["tiered_p99_2"]
    assert h["tiered_search_p99_100"]
    s = f60.score(r, draft())
    assert s["claims"]["tiered_max_60"]["value"] is None
    assert s["claims"]["seen_all"]["value"] == 1


def test_seen_all_sums_over_blocks() -> None:
    r = good_run()
    r["blocks"][1]["docs_seen"] = 1199
    r["blocks"][2]["docs_seen"] = 1197
    assert f60.score(r, draft())["claims"]["seen_all"]["value"] == 4


def test_failed_searches_count_in_the_worst_tiered_block_only() -> None:
    r = good_run()
    r["blocks"][0]["search_ms"]["n_failed"] = 5  # a current block: reported, not claimed
    assert all(held(r).values())
    r["blocks"][1]["search_ms"]["n_failed"] = 3
    s = f60.score(r, draft())
    assert s["claims"]["tiered_search_failed"]["value"] == 3 and not s["row_decision"]["met"]
    # a file without the count (the harness before it) has no value: not held
    r = good_run()
    del r["blocks"][2]["search_ms"]["n_failed"]
    s = f60.score(r, draft())
    assert s["claims"]["tiered_search_failed"]["value"] is None
    assert not s["claims"]["tiered_search_failed"]["held"] and not s["row_decision"]["met"]
    assert sum(not c["held"] for c in s["claims"].values()) == 1


def test_missing_values_are_not_held() -> None:
    r = good_run()
    r["blocks"][2]["search_ms"]["service"] = None  # no search answered
    assert not held(r)["tiered_search_p99_100"]
    r = good_run()
    r["blocks"][0]["visible_s"]["scheduled_to_seen"] = None
    assert not held(r)["current_control"]


def test_the_scorer_refuses_a_prediction_it_does_not_match() -> None:
    f60.check_claims(draft())
    for change in (
        lambda d: d["claims"][1].update(bound=61),
        lambda d: d["claims"][5].update(op="lt"),
        lambda d: d["claims"][0].update(id="seen_most"),
        lambda d: d["claims"].pop(),
        lambda d: d["row_decision"]["met_if_all_hold"].append("tiered_p99_2"),
    ):
        d = copy.deepcopy(draft())
        change(d)
        with pytest.raises(ValueError):
            f60.score(good_run(), d)


def test_config_check_lists_setup_differences() -> None:
    r = good_run()
    r["config"]["preload"] = 5000
    r["config"]["seconds"] = 30.0
    r["order"] = ["current", "tiered"]
    r["phase"] = "block 2 (tiered) running"
    got = f60.config_check(r, draft())
    assert [x.split(":")[0] for x in got] == ["preload", "seconds", "order", "phase"]
    assert "run 5000, predicted 200000" in got[0]


def test_outcome_keeps_prose_and_runs_as_a_command(tmp_path: Path) -> None:
    (tmp_path / "fx60.json").write_text(json.dumps(good_run()))
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps(draft()))
    out = tmp_path / "fx60_outcome.json"
    out.write_text(json.dumps({"reading": "kept", "disclosures": ["kept"], "held": -1}))
    cmd = [sys.executable, "-B", "-m", "search_engine.bench.freshness60", "outcome", "fx60"]
    cmd += ["--prediction", str(pred), "--results-dir", str(tmp_path)]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    o = json.loads(out.read_text())
    assert o["reading"] == "kept" and o["disclosures"] == ["kept"]
    assert o["held"] == 7 and o["row_decision"]["met"] and o["prediction"] == "pred.json"
    # with no frozen prediction in the directory it refuses rather than guess
    with pytest.raises(FileNotFoundError):
        f60.outcome("fx60", results=tmp_path)
