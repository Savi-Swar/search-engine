"""One coordinator against two: every coordinator agrees with one process, the
generator splits its clients evenly over them, one client stays on the first,
and the scorer reads the summary the way the prediction says."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_xproc_scale import DOCS

from search_engine.bench import loadgen
from search_engine.bench.coord_workers import (
    ARMS,
    CLAIMS,
    ORDER,
    PROSE,
    block,
    claim_values,
    row_values,
    score,
    summary,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy

RESULTS = Path(__file__).resolve().parents[1] / "results"

built = pytest.mark.skipif(
    not loadgen.BINARY.is_file(), reason="se-loadgen not built (cargo build --release -p loadgen)"
)


def test_order_is_abba_over_one_and_two_coordinators() -> None:
    assert ORDER == ("c1", "c2", "c2", "c1")
    assert ARMS == {"c1": 1, "c2": 2}


@built
def test_two_coordinators_split_the_clients_and_agree_with_one_process(tmp_path: Path) -> None:
    build_indexes(DOCS, [2], tmp_path)
    queries = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]
    args = argparse.Namespace(
        k=5,
        check=5,
        concurrency=[1, 4],
        seconds=0.5,
        warmup=0.2,
        generator="rust",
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
        assert b["coordinators"] == ARMS[b["arm"]]
        assert len(b["warm"]) == len(b["check"]) == b["coordinators"]
        assert all(w["queries"] == 5 and w["not_200"] == 0 for w in b["warm"])
        assert all(c["same_up_to_ties"] == 5 for c in b["check"])
        for r in b["rows"]:
            assert r["errors"] == 0 and r["requests"] > 0
            assert len(r["paths_each"]) == b["coordinators"]
            assert r["paths"]["two_phase"] == r["paths"]["stale"] == 0
            assert r["paths"]["stats_fetches"] == 0  # every cache warmed by its own pass
            handled = [p["one_trip"] for p in r["paths_each"]]
            assert sum(handled) >= r["requests"]
            if b["arm"] == "c2" and r["concurrency"] == 1:
                assert handled[1] == 0  # one client keeps to the first coordinator
            if b["arm"] == "c2" and r["concurrency"] == 4:
                assert min(handled) > 0.3 * sum(handled)
    assert [b["arm"] for b in blocks] == list(ORDER)


def fake_row(c: int, qps: float, coord_s: list[float], each: list[int]) -> dict:
    return {
        "concurrency": c,
        "qps": qps,
        "requests": int(qps * 20),
        "external_latency_ms": {"p50": 1000 * c / qps, "p99": 2000 * c / qps},
        "server_cpu_s": 50.0,
        "server_cpu_cores": 2.5,  # 20 s of wall
        "coordinator_cpu_s": sum(coord_s),
        "coordinator_cpu_s_each": coord_s,
        "paths_each": [
            {"one_trip": h, "two_phase": 0, "stale": 0, "stats_fetches": 0} for h in each
        ],
        "paths": {"one_trip": sum(each), "two_phase": 0, "stale": 0, "stats_fetches": 0},
    }


def fake_run(gain: dict[int, float], busiest: float = 0.6, server: float = 2.7) -> dict:
    """A run whose c2 arm serves ``gain[S]`` times c1's q/s at 8 and 32 clients
    and the same at 1 client, its busiest coordinator ``busiest`` vCPUs and
    its server side ``server`` vCPUs busy at 8 clients."""

    def blk(arm: str, s: int) -> dict:
        n = ARMS[arm]
        rows = []
        for c in (1, 8, 32):
            q = 100.0 * (gain[s] if n == 2 and c > 1 else 1.0)
            each = [2000] if n == 1 else ([2000, 0] if c == 1 else [1000, 1000])
            cpu = [20.0 * busiest] if n == 1 else [20.0 * busiest, 20.0 * busiest * 0.9]
            r = fake_row(c, q, cpu, each)
            if n == 2 and c == 8:
                r["server_cpu_cores"] = server
                r["server_cpu_s"] = 20.0 * server
            rows.append(r)
        return {
            "arm": arm,
            "coordinators": n,
            "warm": [{"queries": 50, "not_200": 0}] * n,
            "check": [{"queries": 50, "same_up_to_ties": 50, "not_answered_200": 0}] * n,
            "rows": rows,
        }

    run = {
        "closed_loop": {"clients": [1, 8, 32]},
        "layouts": [{"shards": s, "blocks": [blk(a, s) for a in ORDER]} for s in sorted(gain)],
        "machine": {"cpu": "test", "extension_build": "release"},
    }
    run["summary"] = summary(run)
    return run


def test_row_values_read_cpu_over_the_rows_wall_and_handled_queries() -> None:
    # 2,400 handled (warm-up included) against 2,000 timed requests: CPU per
    # query divides by what the coordinators handled over the CPU's window
    v = row_values(fake_row(8, 100.0, [12.0, 8.0], [1800, 600]))
    assert v["coordinator_cpu_ms_per_query"] == pytest.approx(20e3 / 2400)
    assert v["coordinator_vcpus"] == pytest.approx(1.0)  # 20 s of CPU over 20 s
    assert v["busiest_coordinator_vcpus"] == pytest.approx(0.6)
    assert v["shard_vcpus"] == pytest.approx(1.5)
    assert v["server_vcpus"] == 2.5


def test_the_scorer_holds_a_run_that_meets_every_bound() -> None:
    claims = score(fake_run({1: 1.0, 2: 1.1, 4: 1.25}))
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]


def test_the_scorer_misses_what_falls_short() -> None:
    by = {c["id"]: c for c in score(fake_run({1: 0.9, 2: 1.02, 4: 1.1}, busiest=0.9, server=2.5))}
    assert by["qps_up_4"]["held"] and not by["qps_much_up_4"]["held"]
    assert not by["qps_up_2"]["held"] and not by["not_worse_1"]["held"]
    assert not by["coord_off_path_4"]["held"] and not by["server_busier_4"]["held"]
    assert not by["qps_32_not_worse"]["held"] and by["qps_32_not_worse"]["value"] == pytest.approx(
        0.9
    )


def test_bad_checks_impure_rows_and_uneven_splits_fail_their_claims() -> None:
    run = fake_run({1: 1.0, 2: 1.1, 4: 1.25})
    bad = copy.deepcopy(run)
    bad["layouts"][1]["blocks"][1]["check"] = [
        {"queries": 50, "same_up_to_ties": 50, "not_answered_200": 0},
        {"queries": 50, "same_up_to_ties": 48, "not_answered_200": 1},
    ]
    bad["layouts"][0]["blocks"][2]["warm"] = [
        {"queries": 50, "not_200": 0},
        {"queries": 50, "not_200": 2},
    ]
    r = bad["layouts"][2]["blocks"][3]["rows"][1]
    r["paths"] = {**r["paths"], "two_phase": 1, "stale": 2, "stats_fetches": 4}
    r = bad["layouts"][2]["blocks"][1]["rows"][1]  # 8 clients
    assert r["concurrency"] == 8
    r["paths_each"][0]["one_trip"], r["paths_each"][1]["one_trip"] = 1200, 800
    v = claim_values(bad)
    assert v["exact"] == 5 and v["paths_pure"] == 7
    assert v["split_even"] == pytest.approx(0.1)
    # a c1 block or a 1-client row is never "uneven"
    assert claim_values(run)["split_even"] == 0


def test_the_control_reads_every_layouts_one_client_row() -> None:
    run = fake_run({1: 1.0, 2: 1.1, 4: 1.25})
    for b in run["layouts"][2]["blocks"]:
        if b["arm"] == "c2":
            b["rows"][0]["qps"] = 88.0
    run["summary"] = summary(run)
    v = claim_values(run)
    assert v["control_1_client"] == pytest.approx(0.12)


def test_the_predictions_claims_are_the_ones_the_scorer_checks() -> None:
    pred = json.loads((RESULTS / "coord_workers_nq_prediction.json").read_text())
    assert [c["id"] for c in pred["claims"]] == [c[0] for c in CLAIMS]
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        assert (c["id"], c["op"], c["bound"]) == (cid, op, bound)


def wall(r: dict) -> float:
    return r["server_cpu_s"] / r["server_cpu_cores"]


def med8(rows: list[dict], f) -> float:
    import statistics

    return statistics.median(f(r) for r in rows)


def test_the_predictions_basis_follows_from_the_coord_ab_run() -> None:

    pred = json.loads((RESULTS / "coord_workers_nq_prediction.json").read_text())
    basis = " ".join(pred["basis"])
    run = json.loads((RESULTS / "coord_ab_nq.json").read_text())
    frags = []
    for lay in run["layouts"]:
        rows = [
            next(r for r in b["rows"] if r["concurrency"] == 8)
            for b in lay["blocks"]
            if b["arm"] == "one_trip"
        ]

        qps = med8(rows, lambda r: r["qps"])
        coord = med8(rows, lambda r: r["coordinator_cpu_s"] / wall(r))
        coord_ms = med8(rows, lambda r: 1e3 * r["coordinator_cpu_s"] / r["paths"]["one_trip"])
        server = med8(rows, lambda r: r["server_cpu_cores"])
        server_ms = med8(rows, lambda r: 1e3 * r["server_cpu_s"] / r["paths"]["one_trip"])
        frags.append(
            f"{qps:.0f} q/s, coordinator {coord:.2f}"
            if lay["shards"] > 1
            else f"{qps:.0f} q/s, coordinator {coord:.2f} vCPUs"
        )
        frags += [f"{coord_ms:.2f} ms", f"{server:.2f}", f"{server_ms:.2f} ms"]
        lo, hi = 2.6 / server_ms * 1e3, 2.9 / server_ms * 1e3
        frags += [f"{lo:.0f}", f"{hi:.0f}", f"{lo / qps:.2f}", f"{hi / qps:.2f}"]
        if lay["shards"] == 4:
            frags += [
                f"2.6 / {server_ms:.2f} ms = {lo:.0f}",
                f"2.9 / {server_ms:.2f} ms = {hi:.0f}",
            ]
    for f in frags:
        assert f in basis, f
    peak = max(
        r["server_cpu_cores"] for lay in run["layouts"] for b in lay["blocks"] for r in b["rows"]
    )
    assert f"{peak:.2f} of its 3 vCPUs" in basis
    one = [
        next(r for r in b["rows"] if r["concurrency"] == 1)["qps"]
        for lay in run["layouts"]
        for b in lay["blocks"]
        if b["arm"] == "one_trip"
    ]
    spread = max(max(one[i : i + 2]) / min(one[i : i + 2]) - 1 for i in range(0, len(one), 2))
    assert f"up to {spread:.0%} in q/s at 1 client" in basis


def server_ms_per_handled(run: dict, arm: str) -> float:
    """Server CPU per query the coordinators handled at 4 shards and 8
    clients: per block, then the median (the prediction's unit)."""
    import statistics

    lay = next(x for x in run["layouts"] if x["shards"] == 4)
    vals = []
    for blk in lay["blocks"]:
        if blk["arm"] == arm:
            r = next(x for x in blk["rows"] if x["concurrency"] == 8)
            handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
            vals.append(1e3 * r["server_cpu_s"] / handled)
    assert len(vals) == 2
    return statistics.median(vals)


def outcome_fragments(o: dict, run: dict) -> list[str]:
    """Every number in the outcome's prose, rebuilt from its computed keys
    and the run file."""
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}
    v = {c["id"]: c["value"] for c in o["claims"]}

    def f2(x: float) -> str:
        return f"{x:.2f}"

    def ratios(c: int, key: str = "qps") -> str:
        r = [f2(s[(n, c)]["c2_over_c1"][key]) for n in (1, 2, 4)]
        return f"{r[0]}, {r[1]} and {r[2]}"

    a, b = s[(4, 8)]["c1"], s[(4, 8)]["c2"]
    q32 = s[(4, 32)]
    srv = [s[(n, c)]["c2"]["server_vcpus"] for n in (1, 2, 4) for c in (8, 32)]
    ident = sorted(
        {
            c["identical_top_k"]
            for lay in run["layouts"]
            for blk in lay["blocks"]
            for c in blk["check"]
        }
    )
    return [
        f"({o['cpu']}, 4 vCPUs on 2 cores)",
        f"{o['held']} of {o['of']} claims held",
        f"({ident[0]} or {ident[-1]} in the identical order)",
        f"all {run['queries']:,} queries",
        f"within {v['split_even']:.4f} of half",
        f"differed by {v['control_1_client']:.1%} at most",
        f"served {ratios(8)} times one coordinator's",
        ", ".join(
            f"{s[(n, 8)]['c2']['qps']:.0f} against {s[(n, 8)]['c1']['qps']:.0f}" for n in (1, 2, 4)
        ),
        f"at 32 clients {ratios(32)} times",
        f"one coordinator kept {f2(a['busiest_coordinator_vcpus'])} vCPUs busy",
        f"the busier kept {f2(b['busiest_coordinator_vcpus'])} and both together "
        f"{f2(b['coordinator_vcpus'])}",
        f"the shards went from {f2(a['shard_vcpus'])} to {f2(b['shard_vcpus'])} vCPUs",
        f"the server side from {f2(a['server_vcpus'])} to {f2(b['server_vcpus'])} of its 3",
        f"kept {f2(min(srv))} to {f2(max(srv))} vCPUs busy in every layout",
        f"the p50 was {ratios(8, 'p50')} of one coordinator's and the p99 {ratios(8, 'p99')}",
        f"at 32 clients the p99 was {ratios(32, 'p99')}",
        f"fell from {server_ms_per_handled(run, 'c1'):.1f} to "
        f"{server_ms_per_handled(run, 'c2'):.1f} ms",
        f"raised p99 to {f2(q32['c2_over_c1']['p99'])} of one coordinator's "
        f"({q32['c2']['p99']:.1f} against {q32['c1']['p99']:.1f} ms)",
        f"q/s rose {f2(q32['c2_over_c1']['qps'])} times and p50 fell to "
        f"{f2(q32['c2_over_c1']['p50'])}",
        f"({s[(2, 32)]['c2']['coordinator_cpu_ms_per_query']:.2f} and "
        f"{q32['c2']['coordinator_cpu_ms_per_query']:.2f} ms against "
        f"{s[(2, 32)]['c1']['coordinator_cpu_ms_per_query']:.2f} and "
        f"{q32['c1']['coordinator_cpu_ms_per_query']:.2f})",
        f"took {f2(b['coordinator_vcpus'])} of the {f2(b['server_vcpus'])} busy server vCPUs "
        f"({b['coordinator_vcpus'] / b['server_vcpus']:.0%})",
    ]


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "coord_workers_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "coord_workers_nq.json").read_text())
    pred = json.loads((RESULTS / "coord_workers_nq_prediction.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for f in outcome_fragments(o, run):
        assert f in prose, f
    # the bounds stated in the prose are true, not rounded down
    v = {c["id"]: c["value"] for c in o["claims"]}
    assert v["split_even"] <= float(f"{v['split_even']:.4f}")
    assert v["control_1_client"] <= float(f"{v['control_1_client']:.3f}")
    # the model's ranges quoted against the gains are the prediction's
    basis = " ".join(pred["basis"])
    for lo, hi in (("1.03", "1.15"), ("1.10", "1.22"), ("1.00", "1.11")):
        assert f"({lo} to {hi}" in basis and f"{lo} to {hi}" in prose
    s = {(r["shards"], r["clients"]): r["c2_over_c1"]["qps"] for r in o["summary"]}
    assert s[(2, 8)] > 1.15 and s[(4, 8)] > 1.22 and 1.00 <= s[(1, 8)] <= 1.11
    assert o["cpu"] in " ".join(o["order_of_events"])
    assert (
        "AMD EPYC 7763" in json.loads((RESULTS / "coord_ab_nq.json").read_text())["machine"]["cpu"]
    )


def test_in_every_loaded_cell_the_arms_blocks_are_apart() -> None:
    run = json.loads((RESULTS / "coord_workers_nq.json").read_text())
    for lay in run["layouts"]:
        for c in (8, 32):
            qps = {
                arm: [
                    next(r for r in blk["rows"] if r["concurrency"] == c)["qps"]
                    for blk in lay["blocks"]
                    if blk["arm"] == arm
                ]
                for arm in ARMS
            }
            assert len(qps["c1"]) == len(qps["c2"]) == 2
            assert min(qps["c2"]) > max(qps["c1"]), (lay["shards"], c, qps)


def rescore(tmp_path: Path) -> dict:
    """Run ``coord_workers outcome`` as a script over the files in ``tmp_path``
    (code below the main guard would fail here) and read what it wrote."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.coord_workers",
            "outcome",
            "coord_workers_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "11 of 11 held" in done.stdout
    return json.loads((tmp_path / "coord_workers_nq_outcome.json").read_text())


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "coord_workers_nq_outcome.json").read_text())
    shutil.copy(RESULTS / "coord_workers_nq.json", tmp_path)
    # with no outcome file yet: the computed keys, no prose
    assert rescore(tmp_path) == {k: v for k, v in committed.items() if k not in PROSE}
    # over the committed outcome: the same file, its prose kept
    shutil.copy(RESULTS / "coord_workers_nq_outcome.json", tmp_path)
    assert rescore(tmp_path) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "coord_workers_nq_outcome.json").read_text()
    assert written == (RESULTS / "coord_workers_nq_outcome.json").read_text()


def test_the_committed_summary_is_the_median_of_the_blocks() -> None:
    # the scorer reads run["summary"] as the runner wrote it: recompute it
    run = json.loads((RESULTS / "coord_workers_nq.json").read_text())
    assert summary(run) == run["summary"]


def test_a_value_on_its_bound_holds_and_one_past_it_misses(monkeypatch) -> None:
    import search_engine.bench.coord_workers as cw

    on = {cid: bound for cid, _, _, bound in CLAIMS}
    monkeypatch.setattr(cw, "claim_values", lambda run: on)
    assert all(c["held"] for c in score({}))
    step = {"ge": -1e-9, "le": 1e-9, "eq": 1}
    past = {cid: bound + step[op] for cid, _, op, bound in CLAIMS}
    monkeypatch.setattr(cw, "claim_values", lambda run: past)
    claims = score({})
    assert not any(c["held"] for c in claims)
    assert [c["op"] for c in claims] == [op for _, _, op, _ in CLAIMS]


def test_a_row_takes_each_coordinators_cpu_and_counts_over_the_row(monkeypatch) -> None:
    import search_engine.bench.coord_workers as cw

    stage = {"after": False}
    cpu = {11: (5.0, 7.5), 22: (1.0, 4.0)}  # pid: (before, after)
    seen = {"u1": (100, 160), "u2": (50, 90)}  # url: one_trip before, after

    def fake_cpu(pids: list[int]) -> float:
        (pid,) = pids
        return cpu[pid][stage["after"]]

    def fake_counts(url: str) -> dict:
        n = seen[url][stage["after"]]
        return {"one_trip": n, "two_phase": 0, "stale": 0, "stats_fetches": 0}

    def fake_row(urls, queries, args, procs, clients) -> dict:
        assert urls == ["u1", "u2"]
        stage["after"] = True
        return {"concurrency": clients}

    monkeypatch.setattr(cw, "proc_cpu_s", fake_cpu)
    monkeypatch.setattr(cw, "counts", fake_counts)
    monkeypatch.setattr(cw, "closed_row", fake_row)
    r = cw.coordinators_row(["u1", "u2"], [11, 22], [], None, None, 8)
    assert r["coordinator_cpu_s_each"] == [2.5, 3.0]
    assert r["coordinator_cpu_s"] == 5.5
    assert [p["one_trip"] for p in r["paths_each"]] == [60, 40]
    assert r["paths"] == {"one_trip": 100, "two_phase": 0, "stale": 0, "stats_fetches": 0}
