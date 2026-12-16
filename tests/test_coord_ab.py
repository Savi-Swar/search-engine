"""The one-trip A/B harness: each arm's coordinator takes only its own path,
agrees with one process, and the summary takes medians over an arm's blocks."""

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from test_xproc_scale import DOCS

from search_engine.bench.coord_ab import (
    ARMS,
    CLAIMS,
    ORDER,
    PROSE,
    block,
    outcome,
    score,
    summary,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy


def test_order_is_abba_over_both_arms() -> None:
    assert ORDER == ("one_trip", "two_phase", "two_phase", "one_trip")
    assert ARMS == {"one_trip": "1", "two_phase": "0"}


def test_each_arm_takes_its_own_path_and_agrees_with_one_process(tmp_path: Path) -> None:
    build_indexes(DOCS, [2], tmp_path)
    queries = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]
    args = argparse.Namespace(
        k=5,
        check=5,
        concurrency=[1, 2],
        seconds=0.5,
        warmup=0.2,
        generator="python",
        gen_threads=1,
        server_cpus=None,
        client_cpus=None,
    )
    with Procs() as ref_procs:
        ref = ref_procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / "whole.idx")}
        )
        wait_healthy(ref, timeout=120)
        with Procs() as procs:
            shards = [
                procs.start(
                    "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / f"s2_{j}.idx")}
                )
                for j in range(2)
            ]
            for u in shards:
                wait_healthy(u, timeout=120)
            blocks = [
                block(arm, i, shards, ref, queries, args, procs) for i, arm in enumerate(ORDER)
            ]
    for b in blocks:
        assert b["warm"] == {**b["warm"], "queries": 5, "not_200": 0}
        assert b["check"]["same_up_to_ties"] == 5
        other = "two_phase" if b["arm"] == "one_trip" else "one_trip"
        for r in b["rows"]:
            assert r["errors"] == 0 and r["requests"] > 0
            # every query of the row, its warm-up included, took the arm's path
            assert r["paths"][b["arm"]] >= r["requests"] and r["paths"][other] == 0
            assert r["paths"]["stale"] == 0
    assert [b["arm"] for b in blocks] == list(ORDER)


def fake_block(arm: str, qps: float, p99: float, cpu_s: float) -> dict:
    return {
        "arm": arm,
        "rows": [
            {
                "concurrency": 8,
                "qps": qps,
                "requests": 1000,
                "coordinator_cpu_s": cpu_s,
                "external_latency_ms": {"p50": p99 / 2, "p99": p99},
            }
        ],
    }


def test_summary_is_the_median_of_each_arm_and_their_ratio() -> None:
    payload = {
        "closed_loop": {"clients": [8]},
        "layouts": [
            {
                "shards": 2,
                "blocks": [
                    fake_block("one_trip", 300, 30, 2.0),
                    fake_block("two_phase", 200, 40, 3.0),
                    fake_block("two_phase", 220, 44, 3.2),
                    fake_block("one_trip", 320, 34, 2.2),
                ],
            }
        ],
    }
    (row,) = summary(payload)
    assert row["shards"] == 2 and row["clients"] == 8
    assert row["one_trip"]["qps"] == 310 and row["two_phase"]["qps"] == 210
    assert row["one_trip"]["p99"] == 32 and row["two_phase"]["p50"] == 21
    assert row["one_trip"]["coordinator_cpu_ms_per_query"] == pytest.approx(2.1)
    assert row["one_over_two"]["qps"] == pytest.approx(310 / 210)
    assert row["one_over_two"]["p99"] == pytest.approx(32 / 42)
    # a row without CPU readings (off Linux) has no CPU figure, not a wrong one
    for b in payload["layouts"][0]["blocks"]:
        b["rows"][0]["coordinator_cpu_s"] = None
    (row,) = summary(payload)
    assert row["one_trip"]["coordinator_cpu_ms_per_query"] is None
    assert row["one_over_two"]["coordinator_cpu_ms_per_query"] is None


def fake_run(gains: dict[int, float], p50: float = 0.8, cpu: float = 0.7) -> dict:
    """A run whose one-trip arm has ``gains[S]`` times the two-phase q/s at
    every client count, ``p50`` times its p50 and ``cpu`` times its
    coordinator CPU."""

    def blk(arm: str, s: int) -> dict:
        one = arm == "one_trip"
        rows = []
        for c in (1, 8, 32):
            rows.append(
                {
                    "concurrency": c,
                    "qps": 100 * (gains[s] if one else 1),
                    "requests": 1000,
                    "coordinator_cpu_s": 2.0 * (cpu if one else 1),
                    "external_latency_ms": {"p50": 10 * (p50 if one else 1), "p99": 20},
                    "paths": {arm: 1100, ("two_phase" if one else "one_trip"): 0, "stale": 0},
                }
            )
        return {
            "arm": arm,
            "warm": {"queries": 50, "not_200": 0},
            "check": {"queries": 50, "same_up_to_ties": 50, "not_answered_200": 0},
            "rows": rows,
        }

    run = {
        "closed_loop": {"clients": [1, 8, 32]},
        "layouts": [{"shards": s, "blocks": [blk(a, s) for a in ORDER]} for s in sorted(gains)],
        "machine": {"cpu": "test", "extension_build": "release"},
    }
    run["summary"] = summary(run)
    return run


def test_the_scorer_holds_a_run_that_meets_every_bound() -> None:
    claims = score(fake_run({1: 1.35, 2: 1.4, 4: 1.5}))
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]


def test_the_scorer_misses_what_falls_short() -> None:
    by = {c["id"]: c for c in score(fake_run({1: 1.2, 2: 1.1, 4: 1.3}, p50=0.95, cpu=0.9))}
    assert by["qps_up_1"]["held"] and not by["qps_much_up_1"]["held"]
    assert not by["qps_up_2"]["held"] and by["qps_up_4"]["held"]
    assert not by["gain_grows"]["held"] and by["gain_grows"]["value"] == 1
    assert not by["p50_down_1_client"]["held"] and not by["coord_cpu_down"]["held"]
    assert by["not_worse_32"]["held"]
    assert not score(fake_run({1: 0.99, 2: 1.2, 4: 1.3}))[-1]["held"]


def test_a_disagreeing_or_impure_block_fails_its_claim() -> None:
    run = fake_run({1: 1.35, 2: 1.4, 4: 1.5})
    run["layouts"][1]["blocks"][2]["check"]["same_up_to_ties"] = 49
    run["layouts"][2]["blocks"][0]["rows"][1]["paths"]["two_phase"] = 3
    run["layouts"][0]["blocks"][1]["rows"][0]["paths"]["one_trip"] = 2
    by = {c["id"]: c for c in score(run)}
    assert by["exact"]["value"] == 1 and not by["exact"]["held"]
    assert by["paths_pure"]["value"] == 5 and not by["paths_pure"]["held"]
    run = fake_run({1: 1.35, 2: 1.4, 4: 1.5})
    run["layouts"][0]["blocks"][3]["rows"][2]["paths"]["stale"] = 1
    run["layouts"][0]["blocks"][0]["warm"]["not_200"] = 1
    by = {c["id"]: c for c in score(run)}
    assert by["paths_pure"]["value"] == 1 and by["exact"]["value"] == 1


def test_the_predictions_claims_are_the_ones_the_scorer_checks() -> None:
    import json
    import re

    root = Path(__file__).resolve().parents[1]
    pred = json.loads((root / "results" / "coord_ab_nq_prediction.json").read_text())
    assert [c["id"] for c in pred["claims"]] == [c[0] for c in CLAIMS]
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        if op in ("ge", "le"):
            # the claim's text names the scorer's bound and its direction
            word = "at least" if op == "ge" else "at most"
            assert f"{word} {bound:.2f}" in c["claim"] or f"{word} two_phase" in c["claim"], cid
            if f"{word} two_phase" in c["claim"]:
                assert bound == 1.0
        assert 0 < c["p"] < 1
    assert "--out coord_ab_nq" in pred["command"] and "--shards 1 2 4" in pred["command"]
    assert re.search(r"--concurrency 1 8 32\b", pred["command"])


RESULTS = Path(__file__).resolve().parents[1] / "results"


def outcome_fragments(o: dict, run: dict) -> list[str]:
    """Every number in the outcome's prose, rebuilt from its computed keys
    and the run file."""
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}
    c = {(r["shards"], r["clients"]): r for r in o["cores"]}

    def ratio(n: int, clients: int, key: str) -> str:
        return f"{s[(n, clients)]['one_over_two'][key]:.2f}"

    def core(n: int, arm: str, key: str) -> str:
        return f"{c[(n, 8)][arm][key]:.2f}"

    ident = sorted({b["check"]["identical_top_k"] for lay in run["layouts"] for b in lay["blocks"]})
    frags = [
        f"{o['held']} of {o['of']} claims held",
        f"({ident[0]} or {ident[-1]} in the identical order)",
        f"all {run['queries']:,} queries",
        "1.45, 1.65 and 1.75 times two-phase's queries a second",
        "its p50 was 0.82, 0.71 and 0.66 of two-phase's",
        "its q/s 1.52, 1.65 and 1.60 times",
        "was 0.58, 0.55 and 0.55 of two-phase's",
        f"kept {core(4, 'one_trip', 'coordinator')} vCPUs busy under one-trip and "
        f"{core(4, 'two_phase', 'coordinator')} under two-phase, and the shards "
        f"{core(4, 'one_trip', 'shards')} and {core(4, 'two_phase', 'shards')}",
        f"{c[(4, 8)]['one_trip']['coordinator'] + c[(4, 8)]['one_trip']['shards']:.2f} and "
        f"{c[(4, 8)]['two_phase']['coordinator'] + c[(4, 8)]['two_phase']['shards']:.2f} "
        "of the 3 server vCPUs",
        f"{core(2, 'one_trip', 'coordinator')} to {core(4, 'two_phase', 'coordinator')} vCPUs busy",
        f"the shards used {core(4, 'two_phase', 'shards')} to {core(2, 'one_trip', 'shards')}",
        f"({core(1, 'one_trip', 'coordinator')} and "
        f"{core(1, 'two_phase', 'coordinator')} at 8 clients)",
        f"the gain was still {ratio(1, 8, 'qps')}",
        "1.20, 1.34 and 1.49",
        o["cpu"],
    ]
    for n, (a, b, d) in zip(
        (1, 2, 4), ((1.45, 0.82, 1.52), (1.65, 0.71, 1.65), (1.75, 0.66, 1.60)), strict=True
    ):
        assert (ratio(n, 8, "qps"), ratio(n, 1, "p50"), ratio(n, 32, "qps")) == (
            f"{a:.2f}",
            f"{b:.2f}",
            f"{d:.2f}",
        )
        one, two = s[(n, 8)]["one_trip"]["qps"], s[(n, 8)]["two_phase"]["qps"]
        frags.append(f"{one:.1f} against {two:.1f}")
    assert [ratio(n, 8, "coordinator_cpu_ms_per_query") for n in (1, 2, 4)] == [
        "0.58",
        "0.55",
        "0.55",
    ]
    return frags


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "coord_ab_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "coord_ab_nq.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for frag in outcome_fragments(o, run):
        assert frag in prose, frag
    # the model's ratios are the prediction's, not invented afterwards
    pred = json.loads((RESULTS / "coord_ab_nq_prediction.json").read_text())
    assert "about 1.20, 1.34 and 1.49" in " ".join(pred["basis"])
    # the server side never filled its three cores at 8 clients
    assert all(
        r[a]["coordinator"] + r[a]["shards"] < 3
        for r in o["cores"]
        if r["clients"] == 8
        for a in ARMS
    )
    assert "without having measured it" in prose
    # coordinator CPU per query counts the warm-up's queries' CPU: how high it reads
    share: dict[tuple, dict[str, list[float]]] = {}
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for r in b["rows"]:
                seen = sum(r["paths"].get(k, 0) for k in ARMS)
                cell = share.setdefault((lay["shards"], r["concurrency"]), {a: [] for a in ARMS})
                cell[b["arm"]].append(seen / r["requests"])
    every = [v for cell in share.values() for vs in cell.values() for v in vs]
    assert f"{min(every) - 1:.0%} to {max(every) - 1:.0%} high" in prose
    assert "14% to 17% high" in prose
    for cell in share.values():
        a, b = (statistics.median(cell[arm]) for arm in ARMS)
        assert abs(a - b) <= 0.02


def test_in_every_cell_the_arms_blocks_are_apart() -> None:
    run = json.loads((RESULTS / "coord_ab_nq.json").read_text())
    for lay in run["layouts"]:
        for clients in run["closed_loop"]["clients"]:
            got: dict[str, list[dict]] = {a: [] for a in ARMS}
            for b in lay["blocks"]:
                got[b["arm"]].append(next(r for r in b["rows"] if r["concurrency"] == clients))
            one, two = got["one_trip"], got["two_phase"]
            assert min(r["qps"] for r in one) > max(r["qps"] for r in two)
            for q in ("p50", "p99"):
                worst = max(r["external_latency_ms"][q] for r in one)
                assert worst < min(r["external_latency_ms"][q] for r in two)
    o = json.loads((RESULTS / "coord_ab_nq_outcome.json").read_text())
    assert "the arms' blocks were apart" in " ".join(o["reading"])
    readme = (RESULTS.parent / "README.md").read_text()
    assert "In every cell the slower one-trip block beat the faster two-phase block" in readme


def rescore(tmp_path: Path) -> dict:
    """Run ``coord_ab outcome`` as a script over the files in ``tmp_path``
    (code below the main guard would fail here) and read what it wrote."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.coord_ab",
            "outcome",
            "coord_ab_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "10 of 10 held" in done.stdout
    return json.loads((tmp_path / "coord_ab_nq_outcome.json").read_text())


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "coord_ab_nq_outcome.json").read_text())
    shutil.copy(RESULTS / "coord_ab_nq.json", tmp_path)
    # with no outcome file yet: the computed keys, no prose
    assert rescore(tmp_path) == {k: v for k, v in committed.items() if k not in PROSE}
    # over the committed outcome: the same file, its prose kept
    shutil.copy(RESULTS / "coord_ab_nq_outcome.json", tmp_path)
    assert rescore(tmp_path) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "coord_ab_nq_outcome.json").read_text()
    assert written == (RESULTS / "coord_ab_nq_outcome.json").read_text()


def run_on_the_bounds(q1: dict[int, float], q8: dict[int, float]) -> dict:
    """A run whose one-trip q/s is ``q1[S]`` at 1 client and ``q8[S]`` at 8
    against two-phase's 100, exactly 100 at 32, with p50 and coordinator CPU
    exactly on their bounds."""
    run = fake_run({1: 1.0, 2: 1.0, 4: 1.0}, p50=0.9, cpu=0.85)
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for r in b["rows"]:
                r["server_cpu_s"], r["server_cpu_cores"] = 4.6, 2.0
                if b["arm"] == "one_trip":
                    want = {1: q1, 8: q8}.get(r["concurrency"])
                    r["qps"] = want[lay["shards"]] if want else 100
    run["summary"] = summary(run)
    return run


def test_a_value_on_its_bound_holds_and_misses_are_listed(tmp_path: Path) -> None:
    # 8-client gains rise while 1-client gains fall: gain_grows reads 8 clients
    run = run_on_the_bounds(q1={1: 150, 2: 140, 4: 130}, q8={1: 110, 2: 115, 4: 125})
    by = {c["id"]: c for c in score(run)}
    for cid, bound in [
        ("qps_up_1", 1.10),
        ("qps_up_2", 1.15),
        ("qps_up_4", 1.25),
        ("p50_down_1_client", 0.90),
        ("coord_cpu_down", 0.85),
        ("not_worse_32", 1.00),
    ]:
        assert by[cid]["value"] == bound and by[cid]["held"], cid
    assert by["gain_grows"]["value"] == 0 and by["gain_grows"]["held"]
    assert not by["qps_much_up_1"]["held"]
    (tmp_path / "x.json").write_text(json.dumps(run))
    o = outcome("x", tmp_path)
    assert (o["held"], o["of"], o["missed"]) == (9, 10, ["qps_much_up_1"])
    # and the reverse: falling at 8 clients misses even when 1 client rises
    run = run_on_the_bounds(q1={1: 110, 2: 120, 4: 130}, q8={1: 130, 2: 120, 4: 125})
    by = {c["id"]: c for c in score(run)}
    assert by["gain_grows"]["value"] == 1 and not by["gain_grows"]["held"]
