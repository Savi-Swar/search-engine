"""One coordinator against two: every coordinator agrees with one process, the
generator splits its clients evenly over them, one client stays on the first,
and the scorer reads the summary the way the prediction says."""

import argparse
import copy
import json
from pathlib import Path

import pytest
from test_xproc_scale import DOCS

from search_engine.bench import loadgen
from search_engine.bench.coord_workers import (
    ARMS,
    CLAIMS,
    ORDER,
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
