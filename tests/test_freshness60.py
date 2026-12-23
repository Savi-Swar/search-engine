"""bench/freshness60.py: every claim and the row decision can fail on
hand-made blocks, and the outcome command keeps its prose keys."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from search_engine.bench import freshness60 as f60

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["current", "tiered", "tiered", "current"]
HEAD = "0123456789abcdef0123456789abcdef01234567"


def draft() -> dict:
    return json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())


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
        "commit": HEAD,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": False,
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
    s = f60.score(r, draft())
    assert s["row_decision"]["met"] is (not decides)
    # held counts the claims that held: all but this one and what fell with it
    assert s["held"] == s["of"] - 1 - len(also.get(claim, set())) and s["of"] == 7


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
        lambda d: d["claims"].reverse(),  # the same claims in another order
        lambda d: d["row_decision"]["met_if_all_hold"].reverse(),  # the same row, reordered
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
    cmd += ["--prediction", str(pred), "--results-dir", str(tmp_path), "--cleared-head", HEAD]
    subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
    o = json.loads(out.read_text())
    assert o["reading"] == "kept" and o["disclosures"] == ["kept"]
    assert o["held"] == 7 and o["row_decision"]["met"] and o["prediction"] == "pred.json"
    assert o["commit"] == HEAD and o["validity"]["valid"] and o["validity"]["cleared_head"] == HEAD
    # with no frozen prediction in the directory it refuses rather than guess
    with pytest.raises(FileNotFoundError):
        f60.outcome("fx60", results=tmp_path)


def test_config_check_covers_arms_and_load_settings() -> None:
    for key, changed in (
        ("arms", "current:interval:merge8,tiered:server:none"),
        ("writer_threads", 4),
        ("search_threads", 8),
        ("queries", 500),
        ("warm", 0),
    ):
        r = good_run()
        r["config"][key] = changed
        got = f60.config_check(r, draft())
        assert [x.split(":")[0] for x in got] == [key], got
        assert not f60.score(r, draft(), HEAD)["validity"]["valid"]


def test_validity_needs_a_clean_config_every_block_and_the_cleared_head() -> None:
    v = f60.score(good_run(), draft(), HEAD)["validity"]
    assert v == {
        "valid": True,
        "rule": f60.VALIDITY,
        "commit": HEAD,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": False,
        "cleared_head": HEAD,
        "reasons": [],
    }
    assert f60.score(good_run(), draft(), HEAD)["commit"] == HEAD
    # no cleared head given: not valid, whatever else holds
    v = f60.score(good_run(), draft())["validity"]
    assert not v["valid"] and v["reasons"] == ["no cleared head given (--cleared-head)"]
    # another commit
    r = good_run()
    r["commit"] = "f" * 40
    v = f60.score(r, draft(), HEAD)["validity"]
    assert not v["valid"] and len(v["reasons"]) == 1 and "not the cleared head" in v["reasons"][0]
    r = good_run()
    del r["commit"]  # a file without one (the harness before it)
    assert not f60.score(r, draft(), HEAD)["validity"]["valid"]
    # an unfinished run, a missing block, a changed setting
    r = good_run()
    r["phase"] = "block 3 (current) running"
    del r["blocks"][3]
    v = f60.score(r, draft(), HEAD)["validity"]
    assert not v["valid"] and v["reasons"] == [
        "phase: 'block 3 (current) running', not 'done'",
        "blocks missing or misplaced: [3]",
    ]
    # the claims are scored the same whatever the validity
    assert (
        f60.score(good_run(), draft())["claims"] == f60.score(good_run(), draft(), HEAD)["claims"]
    )


def test_repeated_or_extra_block_numbers_are_refused() -> None:
    r = good_run()
    r["blocks"][2]["block"] = 1  # two blocks numbered 1
    with pytest.raises(ValueError, match="repeats"):
        f60.score(r, draft())
    r = good_run()
    r["blocks"].append(block(4, "tiered", p99=1.0, mx=1.0, search=10.0))  # a fifth block
    with pytest.raises(ValueError, match="outside"):
        f60.score(r, draft())
    r = good_run()
    r["blocks"][0]["block"] = -1
    with pytest.raises(ValueError, match="outside"):
        f60.score(r, draft())


@pytest.mark.parametrize("bad", ["0", -1, 1.0, True])
def test_a_failed_count_that_is_not_a_count_is_refused(bad) -> None:
    r = good_run()
    r["blocks"][1]["search_ms"]["n_failed"] = bad
    with pytest.raises(ValueError, match="not a count"):
        f60.score(r, draft())


def test_block_line_reports_each_block() -> None:
    b = block(1, "tiered", p99=1.2, mx=1.5, search=20.0)
    b["search_ms"]["failed"] = {"non_200": 0, "timeout": 2}
    b["errors"] = {"search": 2}
    assert f60.block_line(1, "tiered", b) == {
        "block": 1,
        "arm": "tiered",
        "docs": 1200,
        "docs_seen": 1200,
        "due_to_seen_s": {"p50": 0.6, "p99": 1.2, "max": 1.5},
        "search_service_ms": {"p50": 3.0, "p99": 20.0, "max": 40.0},
        "searches": {"scheduled": 6000, "ok": 6000, "failed": {"non_200": 0, "timeout": 2}},
        "refreshes": 120,
        "merges": 5,
        "merge_errors": 0,
        "segments_max": 9,
        "errors": {"search": 2},
    }
    assert f60.block_line(2, "tiered", None) == {"block": 2, "arm": "tiered", "missing": True}
    s = f60.score(good_run(), draft())
    assert s["blocks"] == [
        f60.block_line(i, b["arm"], b) for i, b in enumerate(good_run()["blocks"])
    ]


@pytest.mark.parametrize("dirty", [True, None, "missing", 0, "false"])
def test_a_dirty_or_unknown_checkout_does_not_count(dirty) -> None:
    r = good_run()
    if dirty == "missing":
        del r["commit_dirty"]
    else:
        r["commit_dirty"] = dirty
    sc = f60.score(r, draft(), HEAD)
    assert not sc["validity"]["valid"] and sc["counts"] is False
    (reason,) = sc["validity"]["reasons"]
    assert ("dirty" in reason) if dirty is True else ("not false" in reason)
    # the claims do not change
    assert sc["claims"] == f60.score(good_run(), draft(), HEAD)["claims"]
    clean = f60.score(good_run(), draft(), HEAD)
    assert clean["counts"] is True and clean["validity"]["commit_dirty"] is False


@pytest.mark.parametrize(
    "head",
    [HEAD[:7], HEAD[:12], HEAD.upper(), HEAD + "0", HEAD + "\n", "g" * 40, "refs/heads/claude/x"],
)
def test_the_cleared_head_must_be_a_full_sha(head) -> None:
    r = good_run()
    r["commit"] = head  # even when the run's own commit is written the same way
    v = f60.score(r, draft(), head)["validity"]
    assert not v["valid"] and v["reasons"] == [
        f"cleared head {head!r} is not a full 40-character SHA"
    ]


def test_counts_follows_validity_and_the_notes_say_it_came_after_the_freeze() -> None:
    for head in (HEAD, None):
        sc = f60.score(good_run(), draft(), head)
        assert sc["counts"] is sc["validity"]["valid"] is (head is not None)
    notes = f60.score(good_run(), draft())["notes"]
    assert notes == f60.NOTES and len(notes) == 3
    assert "after the prediction was frozen" in notes[0] and "226544b" in notes[0]
    assert "change no claim" in notes[0]
    assert "--cleared-head" in notes[1] and "full SHA" in notes[1]
    assert "prober and the client refresher stop first" in notes[2]
    # the frozen outcome command indeed has no --cleared-head
    assert "--cleared-head" not in draft()["run"]["outcome"]
    assert "--cleared-head" not in draft()["run"]["command"]


def test_a_block_with_an_unseen_document_reports_it() -> None:
    r = good_run()
    r["blocks"][1]["docs_seen"] = 1199  # one tiered document never seen
    sc = f60.score(r, draft(), HEAD)
    line = sc["blocks"][1]
    assert (line["docs"], line["docs_seen"]) == (1200, 1199)
    assert sc["claims"]["seen_all"]["value"] == 1 and not sc["claims"]["seen_all"]["held"]
    # no due-to-seen value for that block, so the tiered bounds are not held
    assert sc["claims"]["tiered_max_60"]["value"] is None
    assert not sc["row_decision"]["met"] and sc["counts"] is True


SCORED_HEAD = "29ac52c69dce18f655affabde914e98059c7ced1"
RUN_FILES_SHA256 = {
    "freshness60.json": "11197de613bb347575cf28d6b8095e79b5f67581e4ebc092314cf2d2b72bcc2f",
    "freshness60_raw.json.gz": "72ff261e0f23875f21465ebbd337cbde3af9ec0d0690d58564c66f7339d4a404",
}


def test_the_committed_outcome_is_the_scored_run_rescored(tmp_path: Path) -> None:
    """results/freshness60_outcome.json is what the scorer gives for the committed
    run file against the frozen prediction at the head Verifier 2 cleared, and it counts."""
    results = ROOT / "results"
    for name in ("freshness60.json", "freshness60_prediction.json"):
        (tmp_path / name).write_bytes((results / name).read_bytes())
    committed = json.loads((results / "freshness60_outcome.json").read_text())
    f60.outcome("freshness60", results=tmp_path, cleared_head=SCORED_HEAD)
    rescored = json.loads((tmp_path / "freshness60_outcome.json").read_text())
    assert rescored == committed
    assert committed["counts"] is True and committed["validity"]["valid"] is True
    assert committed["commit"] == SCORED_HEAD and committed["validity"]["commit_dirty"] is False
    assert committed["held"] == 7 and committed["row_decision"]["met"] is True
    assert committed["config_check"] == []
    # the committed run files are the offload 51338693677 artifacts, byte for byte
    sha = {n: hashlib.sha256((results / n).read_bytes()).hexdigest() for n in RUN_FILES_SHA256}
    assert sha == RUN_FILES_SHA256
