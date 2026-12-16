"""results/marco_v2_fp_outcome.json: recomputed from the run; its prose built from the files."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from search_engine.bench import marco_v2_arms as ma
from search_engine.bench import marco_v2_fp as mf

RESULTS = Path(__file__).resolve().parents[1] / "results"


def committed(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def raw() -> dict[str, Any]:
    with gzip.open(RESULTS / "marco_v2_fp_raw.json.gz") as f:
        return json.loads(f.read())


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = (
        committed("marco_v2_fp"),
        committed("marco_v2_fp_prediction"),
        committed("marco_v2_fp_outcome"),
    )
    for key, value in mf.fp_outcome(pred, run, raw()).items():
        assert out[key] == value, key
    assert (out["held"], out["of"]) == (7, 10)
    assert out["missed"] == ["fp_alone_faster", "fp_alone_paired", "fp_on_nt_tail"]
    assert out["baseline_for_next"] == "maxscore+nt+pf8"
    # the run is the predicted one, whole, on a release build on a runner
    assert run["phase"] == "done"
    assert run["machine"]["extension_build"] == "release"
    assert run["arms"]["order"] == list(pred["arms"])
    assert (
        "--rounds 1 --arms maxscore maxscore+nt+pf8 maxscore+nt+pf8+fp maxscore+fp" in (pred["run"])
    )
    assert run["argv"][run["argv"].index("--arms") + 1 :] == list(pred["arms"])
    assert run["argv"][run["argv"].index("--rounds") + 1] == "1"
    # 4 passes per arm and thread count, one in each rotation position, as defined
    assert "median over its 4" in pred["definitions"]["loaded_qps"]
    for kind in ("one_thread", "all_cores"):
        for arm in pred["arms"]:
            passes = run["arms"][kind][arm]["passes"]
            assert sorted(p["position"] for p in passes) == [0, 1, 2, 3]
            assert sorted(p["round"] for p in passes) == [0, 1, 2, 3]
    assert sorted(run["arms"]["paired"]) == sorted(a for a in pred["arms"] if a != "maxscore")


def test_the_index_has_the_arms_runs_recorded_sizes() -> None:
    fp, arms = committed("marco_v2_fp"), committed("marco_v2_arms")
    assert fp["file_bytes"] == arms["file_bytes"]
    assert fp["index"] == arms["index"]


def test_the_median_of_an_even_count_is_the_mean_of_the_middle_two() -> None:
    assert ma.median([4, 1, 3, 2]) == 2.5
    assert ma.median([3, 1, 2]) == 2


def test_every_claim_threshold_is_in_its_text() -> None:
    pred = committed("marco_v2_fp_prediction")
    text = {c["id"]: c["text"] for c in pred["claims"]}
    assert set(mf.CLAIMS) | {"same_results", "fp_same_work", "no_arm_meets_p99"} == set(text)
    words = {"le": "at most", "ge": "at least", "gt": "above", "lt": "below"}
    for cid, (arm, _, op, threshold) in mf.CLAIMS.items():
        assert text[cid].startswith(f"{arm}'s"), cid
        assert words[op] in text[cid], cid
        if isinstance(threshold, tuple):
            other, _, factor, offset = threshold
            if other == arm:
                assert f"its ratio over all queries plus {offset}" in text[cid], cid
            else:
                times = f"{factor} times " if factor != 1.0 else ""
                assert f"{words[op]} {times}{other}'s" in text[cid], cid
        else:
            assert f"{words[op]} {threshold}" in text[cid], cid
    assert f"under {mf.P99_LINE_MS:.0f} ms" in text["no_arm_meets_p99"]
    assert "plain MaxScore's plus the query's terms squared" in text["fp_same_work"]


def scaled(run: dict[str, Any], rw: dict[str, Any], arm: str, factor: float, tail: bool | None):
    """A copy of the raw run where ``arm``'s one-thread times are scaled: on the
    slowest 1% only (tail=True), everywhere else only (False), or on every query (None)."""
    r2 = copy.deepcopy(rw)
    slow = set(ma.arm_values(run, rw)["_slowest_ix"])
    for p in r2["arms"]["one_thread"][arm]:
        for i in range(len(p)):
            if tail is None or (i in slow) == tail:
                p[i] = int(p[i] * factor)
    return r2


def held(run: dict[str, Any], rw: dict[str, Any], cid: str) -> bool:
    out = mf.fp_outcome(committed("marco_v2_fp_prediction"), run, rw)
    return {c["id"]: c["held"] for c in out["claims"]}[cid]


def test_each_scored_claim_can_go_either_way() -> None:
    run, rw = committed("marco_v2_fp"), raw()
    assert not held(run, rw, "fp_alone_faster")
    assert held(run, scaled(run, rw, mf.FP, 0.95, None), "fp_alone_faster")
    assert held(run, rw, "fp_tail_no_worse")
    assert not held(run, scaled(run, rw, mf.FP, 1.1, tail=True), "fp_tail_no_worse")
    assert not held(run, rw, "fp_on_nt_tail")
    faster = scaled(run, rw, mf.NTFP, 0.95, tail=True)
    assert held(run, faster, "fp_on_nt_tail")
    out = mf.fp_outcome(committed("marco_v2_fp_prediction"), run, faster)
    assert out["baseline_for_next"] == mf.NTFP
    assert held(run, rw, "fp_on_nt_tail_not_huge")
    assert not held(run, scaled(run, rw, mf.NTFP, 0.75, tail=True), "fp_on_nt_tail_not_huge")
    assert not held(run, rw, "fp_alone_paired")
    rw2 = copy.deepcopy(rw)
    pr = rw2["arms"]["paired"][mf.FP]
    for four, led in zip(pr["ns"], pr["base_first"], strict=True):
        arm_runs = (1, 2) if led else (0, 3)
        for j in arm_runs:
            four[j] = int(four[j] * 0.9)
    assert held(run, rw2, "fp_alone_paired")


def test_loaded_claims_and_a_mismatch_or_different_work_fail() -> None:
    run, rw = committed("marco_v2_fp"), raw()
    for cid in ("same_results", "fp_same_work", "fp_on_nt_loaded", "fp_on_nt_p99"):
        assert held(run, rw, cid), cid
    bad = copy.deepcopy(run)
    bad["arms"]["paired"][mf.NTFP]["mismatches"] = 1
    assert not held(bad, rw, "same_results")
    base_changed = copy.deepcopy(run)
    base_changed["same_top_k_every_phase"] = False
    assert not held(base_changed, rw, "same_results")
    for arm in mf.FUSED:
        steps = copy.deepcopy(rw)
        steps["arms"]["work"][arm]["steps"][5] += 1
        assert not held(run, steps, "fp_same_work"), arm
        w = rw["arms"]["work"]
        i = max(range(len(w["maxscore"]["terms"])), key=lambda q: w["maxscore"]["terms"][q])
        bound = w["maxscore"]["pivot_scan"][i] + w["maxscore"]["terms"][i] ** 2
        at = copy.deepcopy(rw)
        at["arms"]["work"][arm]["pivot_scan"][i] = bound
        assert held(run, at, "fp_same_work"), arm
        at["arms"]["work"][arm]["pivot_scan"][i] = bound + 1
        assert not held(run, at, "fp_same_work"), arm
        below = copy.deepcopy(rw)
        below["arms"]["work"][arm]["pivot_scan"][i] = w["maxscore"]["pivot_scan"][i] - 1
        assert not held(run, below, "fp_same_work"), arm
    unsound = copy.deepcopy(rw)
    unsound["arms"]["work"][mf.NTFP]["scored"][0] += 1
    out = mf.fp_outcome(
        committed("marco_v2_fp_prediction"), run, scaled(run, unsound, mf.NTFP, 0.9, tail=True)
    )
    assert out["baseline_for_next"] == mf.NT  # fp_on_nt_tail held but the arm is unsound
    fast = copy.deepcopy(run)
    for p in fast["arms"]["all_cores"][mf.FP]["passes"]:
        p["summary"]["p99_ms"] = 99.0
    assert not held(fast, rw, "no_arm_meets_p99")
    slow = copy.deepcopy(run)
    for p in slow["arms"]["all_cores"][mf.NTFP]["passes"]:
        p["qps"] = 180.0
        p["summary"]["p99_ms"] = 150.0
    assert not held(slow, rw, "fp_on_nt_loaded")
    assert not held(slow, rw, "fp_on_nt_p99")


def test_main_keeps_the_prose_and_refuses_arguments(tmp_path, monkeypatch) -> None:
    for name in ("marco_v2_fp", "marco_v2_fp_prediction", "marco_v2_fp_outcome"):
        (tmp_path / f"{name}.json").write_text((RESULTS / f"{name}.json").read_text())
    (tmp_path / "marco_v2_fp_raw.json.gz").write_bytes(
        (RESULTS / "marco_v2_fp_raw.json.gz").read_bytes()
    )
    monkeypatch.setattr(mf, "RESULTS", tmp_path)
    mf.main([])
    assert (tmp_path / "marco_v2_fp_outcome.json").read_text() == (
        RESULTS / "marco_v2_fp_outcome.json"
    ).read_text()
    with pytest.raises(SystemExit):
        mf.main(["extra"])


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number."""
    run, out = committed("marco_v2_fp"), committed("marco_v2_fp_outcome")
    rw = raw()
    a = out["values"]["arms"]
    fp, nt, nf = a[mf.FP], a[mf.NT], a[mf.NTFP]
    work = {c["id"]: c for c in out["claims"]}["fp_same_work"]["value"]
    pp, on, step = out["pivot_per_step"], out["fp_on_nt"], out["ns_per_plain_step"]
    dec = out["deciles"][mf.FP]
    ix = run["index"]
    cpu = run["machine"]["cpu"].removesuffix(" 80-Core Processor")
    p99 = {
        arm: [p["summary"]["p99_ms"] for p in run["arms"]["all_cores"][arm]["passes"]]
        for arm in (mf.NT, mf.NTFP)
    }
    o = rw["arms"]["one_thread"]
    per_pass = [sum(x) / sum(y) for x, y in zip(o[mf.FP], o["maxscore"], strict=True)]
    extra = max(v["pivot_scan_extra_max"] for v in work.values())
    total = {f"{v['pivot_scan_over_plain']:.5f}" for v in work.values()}
    hotpot_cpu = committed("evaluator_ab_hotpotqa_fp")["machine"]["cpu"]
    assert len(total) == 1
    return {
        "order_of_events": [
            f"returned rc 0 after {7073:,} s on an {cpu}",  # offload log '--- rc=0 seconds=7073'
            f"({run['file_bytes']:,} bytes; {ix['docs']:,} documents, {ix['terms']:,} terms,"
            f" {ix['postings']:,} postings)",
        ],
        "reading": [
            f"on all {out['values']['queries']:,} queries in every pass",
            f"at most {extra} more on any query and {total.pop()} of plain's in total",
            f"took {fp['ratio']:.3f} of plain MaxScore's time over all queries,"
            f" {fp['paired_ratio']:.3f} paired inside each query, and {fp['tail_ratio']:.3f}"
            " on the slowest 1%",
            f"({min(dec):.3f} to {max(dec):.3f})",
            f"took {on['ratio']:.3f} of their time over all queries and {on['tail_ratio']:.3f}"
            f" on the slowest 1% ({nf['tail_ratio']:.3f} of plain's time there, against"
            f" {nt['tail_ratio']:.3f})",
            f"rose from {nt['loaded_qps']:.0f} to {nf['loaded_qps']:.0f} q/s",
            f"fell from {nt['loaded_p99_ms']:.0f} to {nf['loaded_p99_ms']:.0f} ms",
            f"({max(p99[mf.NTFP]):.1f} ms) is under the norm table arm's lowest"
            f" ({min(p99[mf.NT]):.1f} ms)",
            f"scanned {pp['all']:.2f} a step over these queries and {pp['slowest']:.2f} on the"
            " slowest 1%",
            f"the lowest loaded p99 is {min(v['loaded_p99_ms'] for v in a.values()):.0f} ms",
        ],
        "against_my_expectations": [
            f"({pp['terms_slowest']:.2f} a query on the slowest 1% here)",
            f"{pp['all']:.2f} over all queries, where the queries have {pp['terms_all']:.2f} terms",
            f"took {on['tail_ratio']:.3f} of the norm table arm's time on the slowest 1%",
            f"A step there scans {pp['slowest']:.2f} essential lists",
            f"costs {step[mf.NT]['slowest']:.1f} ns with the norm table and"
            f" {step[mf.NTFP]['slowest']:.1f} ns with both",
        ],
        "decisions": [],
        "limits": [
            f"({cpu}, 4 vCPUs on 2 cores)",
            f"took {min(per_pass):.3f} to {max(per_pass):.3f} of plain MaxScore's time"
            " pass by pass",
            f"The slowest 1% is {out['values']['slowest']} queries.",
            f"({hotpot_cpu.replace('(R)', '').title()})",
        ],
    }


def test_the_prose_numbers_come_from_the_files() -> None:
    out = committed("marco_v2_fp_outcome")
    for key, frags in outcome_fragments().items():
        text = " ".join(out[key])
        for f in frags:
            assert f in text, (key, f)
    # the HotpotQA figures quoted in the reading are the prediction's basis
    basis = " ".join(committed("marco_v2_fp_prediction")["basis"])
    reading = " ".join(out["reading"])
    for f in ("8.4 a step over HotpotQA's queries", "the fused pivot alone 0.870"):
        assert f in basis, f
    assert "counted 8.4 a step over HotpotQA's queries, where the fused pivot alone took 0.870" in (
        reading
    )
    # the arms run did not count pivot_scan, as the prose says
    with gzip.open(RESULTS / "marco_v2_arms_raw.json.gz") as f:
        arms_raw = json.loads(f.read())
    assert "pivot_scan" not in arms_raw["arms"]["work"]["maxscore"]
    assert "pivot_scan was not in the arms run's counters" in " ".join(
        out["against_my_expectations"]
    )


def test_the_readme_says_every_fused_pass_beat_every_norm_table_pass() -> None:
    run = committed("marco_v2_fp")
    p99 = {
        arm: [p["summary"]["p99_ms"] for p in run["arms"]["all_cores"][arm]["passes"]]
        for arm in (mf.NT, mf.NTFP)
    }
    assert len(p99[mf.NTFP]) == len(p99[mf.NT]) == 4
    assert max(p99[mf.NTFP]) < min(p99[mf.NT])
    readme = (RESULTS.parent / "README.md").read_text()
    assert "with all four passes of the fused arm under all four of the other" in readme
