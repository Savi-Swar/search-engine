"""results/marco_v2_arms_outcome.json: recomputed from the run; its prose built from the files."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from search_engine.bench import marco_v2_arms as ma

RESULTS = Path(__file__).resolve().parents[1] / "results"


def committed(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def raw() -> dict[str, Any]:
    with gzip.open(RESULTS / "marco_v2_arms_raw.json.gz") as f:
        return json.loads(f.read())


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = (
        committed("marco_v2_arms"),
        committed("marco_v2_arms_prediction"),
        committed("marco_v2_arms_outcome"),
    )
    for key, value in ma.arms_outcome(pred, run, raw()).items():
        assert out[key] == value, key
    assert (out["held"], out["of"]) == (8, 10)
    assert out["missed"] == ["nt_not_huge", "bmm_tail_relatively_better"]
    assert out["baseline_for_next"] == "maxscore+nt+pf8"
    # the run is the predicted one, whole, on a release build on a runner
    assert run["phase"] == "done"
    assert run["machine"]["extension_build"] == "release"
    assert run["arms"]["order"] == list(pred["arms"])
    assert "--arms maxscore maxscore+nt+pf8 block_maxscore" in pred["run"]
    assert run["argv"][run["argv"].index("--arms") + 1 :] == list(pred["arms"])
    assert run["argv"][run["argv"].index("--rounds") + 1] == "1"
    # 3 passes per arm and thread count, one in each rotation position
    for kind in ("one_thread", "all_cores"):
        for arm in pred["arms"]:
            passes = run["arms"][kind][arm]["passes"]
            assert sorted(p["position"] for p in passes) == [0, 1, 2]
            assert sorted(p["round"] for p in passes) == [0, 1, 2]


def test_the_index_has_the_cost_runs_recorded_sizes() -> None:
    arms, cost = committed("marco_v2_arms"), committed("marco_v2_cost")
    assert arms["file_bytes"] == cost["file_bytes"]
    assert arms["index"] == cost["index"]


def test_every_claim_threshold_is_in_its_text() -> None:
    pred = committed("marco_v2_arms_prediction")
    text = {c["id"]: c["text"] for c in pred["claims"]}
    assert set(ma.CLAIMS) | {
        "same_results",
        "nt_same_work",
        "nt_loaded",
        "no_switch_meets_p99",
    } == set(text)
    words = {"le": "at most", "ge": "at least", "gt": "above", "lt": "below"}
    for cid, (_, _, op, threshold) in ma.CLAIMS.items():
        assert words[op] in text[cid], cid
        if isinstance(threshold, tuple):
            _, offset = threshold
            assert f"ratio over all queries{f' minus {-offset}' if offset else ''}" in text[cid]
        else:
            assert f"{threshold}" in text[cid], cid
    assert f"under {ma.P99_LINE_MS:.0f} ms" in text["no_switch_meets_p99"]


def test_the_paired_ratio_reads_each_queries_order() -> None:
    # base led: base, arm, arm, base; else arm, base, base, arm
    ns = [[10, 1, 1, 10], [2, 20, 20, 2]]
    assert ma.paired_ratio(ns, [True, False]) == pytest.approx(6 / 60)
    assert ma.paired_ratio(ns, [False, True]) == pytest.approx(60 / 6)


def shifted(run: dict[str, Any], rw: dict[str, Any], arm: str, factor: float, tail: bool):
    """A copy of the run where ``arm``'s one-thread times are scaled, on the
    slowest 1% only or everywhere else only."""
    r2 = copy.deepcopy(rw)
    vals = ma.arm_values(run, rw)
    slow = set(vals["_slowest_ix"])
    for p in r2["arms"]["one_thread"][arm]:
        for i in range(len(p)):
            if (i in slow) == tail:
                p[i] = int(p[i] * factor)
    return r2


def held(run: dict[str, Any], rw: dict[str, Any], cid: str) -> bool:
    pred = committed("marco_v2_arms_prediction")
    out = ma.arms_outcome(pred, run, rw)
    return {c["id"]: c["held"] for c in out["claims"]}[cid]


def test_each_scored_claim_can_go_either_way() -> None:
    run, rw = committed("marco_v2_arms"), raw()
    assert not held(run, rw, "nt_not_huge")
    assert held(run, shifted(run, rw, "maxscore+nt+pf8", 1.4, tail=False), "nt_not_huge")
    assert not held(run, shifted(run, rw, "maxscore+nt+pf8", 1.6, tail=False), "nt_faster")
    assert not held(run, rw, "bmm_tail_relatively_better")
    assert held(
        run, shifted(run, rw, "block_maxscore", 0.5, tail=True), "bmm_tail_relatively_better"
    )
    assert held(run, rw, "nt_tail_no_better")
    assert not held(run, shifted(run, rw, "maxscore+nt+pf8", 0.5, tail=True), "nt_tail_no_better")
    assert not held(run, shifted(run, rw, "block_maxscore", 0.8, tail=False), "bmm_slower")


def test_a_mismatch_or_different_work_fails_its_claim() -> None:
    run, rw = committed("marco_v2_arms"), raw()
    bad = copy.deepcopy(run)
    bad["arms"]["paired"]["block_maxscore"]["mismatches"] = 1
    assert not held(bad, rw, "same_results")
    out = ma.arms_outcome(committed("marco_v2_arms_prediction"), bad, rw)
    assert out["baseline_for_next"] == "maxscore+nt+pf8"
    base_changed = copy.deepcopy(run)
    base_changed["same_top_k_every_phase"] = False
    assert not held(base_changed, rw, "same_results")
    rw2 = copy.deepcopy(rw)
    rw2["arms"]["work"]["maxscore+nt+pf8"]["steps"][5] += 1
    assert not held(run, rw2, "nt_same_work")
    fast = copy.deepcopy(run)
    for p in fast["arms"]["all_cores"]["block_maxscore"]["passes"]:
        p["summary"]["p99_ms"] = 99.0
    assert not held(fast, rw, "no_switch_meets_p99")
    slow = copy.deepcopy(run)
    for p in slow["arms"]["all_cores"]["maxscore+nt+pf8"]["passes"]:
        p["qps"] = 100.0
    assert not held(slow, rw, "nt_loaded")


def test_main_keeps_the_prose_and_refuses_arguments(tmp_path, monkeypatch) -> None:
    for name in ("marco_v2_arms", "marco_v2_arms_prediction", "marco_v2_arms_outcome"):
        (tmp_path / f"{name}.json").write_text((RESULTS / f"{name}.json").read_text())
    (tmp_path / "marco_v2_arms_raw.json.gz").write_bytes(
        (RESULTS / "marco_v2_arms_raw.json.gz").read_bytes()
    )
    monkeypatch.setattr(ma, "RESULTS", tmp_path)
    ma.main([])
    assert (tmp_path / "marco_v2_arms_outcome.json").read_text() == (
        RESULTS / "marco_v2_arms_outcome.json"
    ).read_text()
    with pytest.raises(SystemExit):
        ma.main(["extra"])


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number."""
    run, cost, out = (
        committed("marco_v2_arms"),
        committed("marco_v2_cost"),
        committed("marco_v2_arms_outcome"),
    )
    rw = raw()
    a = out["values"]["arms"]
    p, nt, bmm = a["maxscore"], a["maxscore+nt+pf8"], a["block_maxscore"]
    d = out["deciles"]["maxscore+nt+pf8"]
    step = out["ns_per_plain_step"]
    tw = out["tail_work"]
    ix = run["index"]
    first = [ps[0] for ps in rw["arms"]["one_thread"]["maxscore+nt+pf8"]]
    later = sorted(first[1:])

    earlier = {}
    for name in ("nq_paired", "hotpotqa_paired"):
        ab = committed(f"evaluator_ab_{name}")
        assert ab["machine"]["cpu"] == run["machine"]["cpu"]  # the same CPU model
        (row,) = [p for p in ab["paired"] if p["arm"] == "maxscore+nt+pf8" and p["k"] == 10]
        earlier[name] = row["all"]["ratio_total"]  # all four runs, as paired_ratio here
    nq_docs = committed("evaluator_ab_nq_paired")["docs"]

    def m(x: float) -> str:
        return f"{x / 1e6:.2f}M"

    return {
        "order_of_events": [
            f"returned rc 0 after {5528:,} s",  # the offload log's '--- rc=0 seconds=5528'
            f"({run['file_bytes']:,} bytes; {ix['docs']:,} documents, {ix['terms']:,} terms,"
            f" {ix['postings']:,} postings)",
        ],
        "reading": [
            f"on all {out['values']['queries']:,} queries in every pass",
            f"took {nt['ratio']:.2f} of plain MaxScore's time over all queries, and"
            f" {nt['paired_ratio']:.2f} paired",
            f"rose from {p['one_thread_qps']:.0f} to {nt['one_thread_qps']:.0f} q/s",
            f"from {p['loaded_qps']:.0f} to {nt['loaded_qps']:.0f} q/s",
            f"{min(d[1:9]):.2f} to {max(d[1:9]):.2f} of plain's time in the second to ninth tenths",
            f"{d[9]:.2f} in the slowest tenth and {nt['tail_ratio']:.2f} on the slowest 1%",
            f"from {p['loaded_p99_ms']:.0f} to {nt['loaded_p99_ms']:.0f} ms",
            f"one plain MaxScore step costs {step['maxscore']['slowest']:.0f} ns, and"
            f" {step['maxscore+nt+pf8']['slowest']:.0f} ns with the norm table",
            f"({m(tw['maxscore']['steps']['slowest_mean'])} a query)",
            f"With {ix['docs']:,} documents and plain MaxScore's mean steps",
            f"about {out['docs_per_plain_step']['slowest']:.0f} documents apart on the slowest 1%",
            f"against about {out['docs_per_plain_step']['rest']:.0f} apart on the other queries",
            f"took {bmm['ratio']:.2f} times plain's time overall and {bmm['tail_ratio']:.2f}"
            " times on the slowest 1%",
            f"from {m(tw['maxscore']['block_skips']['slowest_mean'])} to"
            f" {m(tw['block_maxscore']['block_skips']['slowest_mean'])} a query",
            f"added {tw['block_maxscore']['block_checks']['slowest_mean']:,.0f} block checks and"
            f" {m(tw['block_maxscore']['doc_skips']['slowest_mean'])} per-document skips",
            f"its step cost rose to {step['block_maxscore']['slowest']:.0f} ns",
            f"the lowest loaded p99 is {min(v['loaded_p99_ms'] for v in a.values()):.0f} ms",
        ],
        "against_my_expectations": [
            f"this run's CPU model, the {run['machine']['cpu'].removesuffix(' 80-Core Processor')}",
            f"they gave {earlier['nq_paired']:.2f} on NQ and {earlier['hotpotqa_paired']:.2f}"
            f" on HotpotQA, against {nt['paired_ratio']:.2f} here",
            f"a length array {ix['docs'] / nq_docs:.0f} times NQ's ({ix['docs']:,} documents"
            f" against {nq_docs:,})",
        ],
        "decisions": [f"on the slowest 1% ({nt['tail_ratio']:.2f})"],
        "limits": [
            f"({run['machine']['cpu'].removesuffix(' 80-Core Processor')}, 4 vCPUs on 2 cores)",
            f"on an {cost['machine']['cpu'].replace('(R)', '')}",
            f"({p['one_thread_qps']:.0f} q/s on one thread, {p['loaded_qps']:.0f} on 4)",
            "with PR 109's 51 and 154",
            f"The slowest 1% is {out['values']['slowest']} queries.",
            f"took {first[0] / 1e6:.1f} ms in the first pass and {later[0] / 1e6:.1f} ms in the"
            " other two",
        ],
    }


def test_the_prose_numbers_come_from_the_files() -> None:
    out = committed("marco_v2_arms_outcome")
    cost = committed("marco_v2_cost")
    summary = committed("marco_v2_cost_summary")
    for key, frags in outcome_fragments().items():
        text = " ".join(out[key])
        for f in frags:
            assert f in text, (key, f)
    # PR 109's numbers quoted in the limits
    assert round(summary["one_thread_qps"]) == 51 and round(summary["all_cores_qps"]) == 154
    assert cost["machine"]["cpu"] == "Intel(R) Xeon(R) 6975P-C"
    # the first nt query's two later passes agree, so either reads the same
    later = sorted(p[0] for p in raw()["arms"]["one_thread"]["maxscore+nt+pf8"][1:])
    assert f"{later[0] / 1e6:.1f}" == f"{later[1] / 1e6:.1f}"
