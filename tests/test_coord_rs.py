"""The compiled coordinator against the Python one: the same answers from real
processes, and a scorer that reads the summary the way the prediction says."""

import argparse
import copy
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from test_coord_workers import fake_row
from test_xproc_scale import DOCS

from search_engine.bench import coord_rs, loadgen
from search_engine.bench.coord_rs import (
    ARMS,
    CLAIMS,
    ORDER,
    PROSE,
    block,
    claim_values,
    score,
    start_coordinator,
    summary,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy

RESULTS = Path(__file__).resolve().parents[1] / "results"

built = pytest.mark.skipif(
    not (loadgen.BINARY.is_file() and coord_rs.BINARY.is_file()),
    reason="a binary is not built: cargo build --release -p loadgen -p coordinator",
)

QUERIES = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]


def test_the_order_is_a_palindrome_over_the_three_arms() -> None:
    assert ORDER == ("py1", "py2", "rs1", "rs1", "py2", "py1")
    assert list(reversed(ORDER)) == list(ORDER)
    assert ARMS == {"py1": ("python", 1), "py2": ("python", 2), "rs1": ("rust", 1)}


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """One process over the whole corpus and two shard processes."""
    work = tmp_path_factory.mktemp("coord_rs")
    build_indexes(DOCS, [2], work)
    with Procs() as procs:
        ref = procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")})
        urls = [
            procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / f"s2_{j}.idx")})
            for j in range(2)
        ]
        for u in [ref, *urls]:
            wait_healthy(u, timeout=120)
        yield ref, urls, procs


@built
def test_the_compiled_coordinator_answers_exactly_as_the_python_one(shards) -> None:
    _, urls, _ = shards
    env = {"SE_SHARDS": ";".join(urls), "SE_COORD_THREADS": "1"}
    with Procs() as cp:
        py = start_coordinator(cp, "python", env)
        rs = start_coordinator(cp, "rust", env)
        two = start_coordinator(cp, "rust", {**env, "SE_COORD_ONE_TRIP": "0"})
        threads = start_coordinator(cp, "rust", {**env, "SE_COORD_THREADS": "3"})
        for u in (py, rs, two, threads):
            wait_healthy(u, timeout=120)
        keys = ("query", "k", "hits", "shards", "corpus_docs", "round_trips")
        for q in [*QUERIES, "Searching engines'  ENGINE", "naïve c++ & more", "zzzz nothing", ""]:
            for k in (1, 3, 10):
                # twice: the first call fetches statistics, the second is cached
                for _ in range(2):
                    a, b, c = (
                        httpx.get(f"{u}/search", params={"q": q, "k": k}, timeout=30)
                        for u in (py, rs, two)
                    )
                    assert a.status_code == b.status_code == c.status_code == 200, q
                    assert {x: b.json()[x] for x in keys} == {x: a.json()[x] for x in keys}, q
                    assert c.json()["hits"] == a.json()["hits"] and c.json()["round_trips"] == 2
                    assert set(b.json()) == set(a.json())
                    # the scores, digit for digit as the shards wrote them
                    assert [h["score"] for h in json.loads(b.text)["hits"]] == [
                        h["score"] for h in json.loads(a.text)["hits"]
                    ]
                    d = httpx.get(f"{threads}/search", params={"q": q, "k": k}, timeout=30)
                    assert d.status_code == 200 and d.json()["hits"] == a.json()["hits"]
        # k as FastAPI reads it: the same status, and the same body when it is
        # an answer or the range error (a 422's detail is FastAPI's own shape)
        for k in ["0", "1001", "-1", "99999999999999999999", " 5", "+5", "1_0", "5.0", "1"]:
            a, b = (httpx.get(f"{u}/search", params={"q": "search", "k": k}) for u in (py, rs))
            assert a.status_code == b.status_code, k
            assert a.status_code in (200, 400), k
            if a.status_code == 400:
                assert a.json() == b.json() == {"detail": "k must be in 1..1000"}
            else:
                assert (b.json()["k"], b.json()["hits"]) == (a.json()["k"], a.json()["hits"]), k
        for params in [
            {"k": 3},
            {"q": "x", "k": "ten"},
            {"q": "x", "k": "5.5"},
            {"q": "x", "k": ""},
        ]:
            a, b = (httpx.get(f"{u}/search", params=params, timeout=30) for u in (py, rs))
            assert a.status_code == b.status_code == 422, params
        for method, path in [("POST", "/search?q=x"), ("HEAD", "/health"), ("GET", "/nope")]:
            a, b = (httpx.request(method, u + path, timeout=30) for u in (py, rs))
            assert a.status_code == b.status_code and a.status_code in (404, 405)
            assert a.content == b.content or method != "GET"
            assert method == "HEAD" or a.json() == b.json()
        ha, hb, hc = (httpx.get(f"{u}/health", timeout=30).json() for u in (py, rs, two))
        # se-coordinator adds its two-round switch and counts (SE_COORD_LEAD), off here
        rust_only = {"lead": 0, "floored": 0}
        assert hb["queries"] == {**ha["queries"], **rust_only}
        assert hb["queries"]["two_phase"] == 0
        assert hc["queries"]["one_trip"] == 0 and hc["queries"]["two_phase"] > 0
        assert (hb["one_trip"], hc["one_trip"]) == (True, False)
        assert (hb["lead"], hc["lead"]) == (False, False)
        assert set(hb) == set(ha) | {"lead"} and hb["status"] == ha["status"] == "ok"
        assert [set(r) for r in hb["replicas"]] == [set(r) for r in ha["replicas"]]
        assert [(r["group"], r["replica"], r["up"], r["docs"]) for r in hb["replicas"]] == [
            (r["group"], r["replica"], r["up"], r["docs"]) for r in ha["replicas"]
        ]


@built
def test_the_compiled_coordinator_refuses_a_setup_it_cannot_serve() -> None:
    def run(env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(coord_rs.BINARY), "--port", "1"],
            env={"PATH": "/usr/bin:/bin", **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    for env, said in [
        ({}, "SE_SHARDS is not set"),
        ({"SE_SHARDS": " ; , "}, "SE_SHARDS is not set"),
        ({"SE_SHARDS": "https://127.0.0.1:1"}, "'https://127.0.0.1:1'".replace("'", '"')),
        ({"SE_SHARDS": "http://127.0.0.1:1;127.0.0.1:2"}, "is not an http://host[:port] URL"),
        ({"SE_SHARDS": "http://127.0.0.1:1", "SE_SHARD_COOLDOWN_S": "soon"}, "is not a number"),
    ]:
        r = run(env)
        assert r.returncode == 2 and said in r.stderr, (env, r.stderr)
    r = subprocess.run([str(coord_rs.BINARY)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and r.stderr.startswith("usage: ")


@built
def test_every_arm_agrees_with_one_process_and_stays_on_one_trip(shards) -> None:
    ref, urls, procs = shards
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
    blocks = [block(arm, i, urls, ref, QUERIES, args, procs) for i, arm in enumerate(ORDER)]
    for b in blocks:
        assert (b["kind"], b["coordinators"]) == ARMS[b["arm"]]
        # the process each block talked to is the coordinator its arm names
        assert len(b["programs"]) == b["coordinators"]
        for name in b["programs"]:
            assert (name == "se-coordinator") == (b["kind"] == "rust"), b["programs"]
            assert b["kind"] == "rust" or name.lower().startswith("python"), b["programs"]
        assert len(b["warm"]) == len(b["check"]) == b["coordinators"]
        assert all(w["queries"] == 5 and w["not_200"] == 0 for w in b["warm"])
        assert all(c["same_up_to_ties"] == 5 for c in b["check"])
        for r in b["rows"]:
            assert r["errors"] == 0 and r["requests"] > 0
            assert r["paths"]["two_phase"] == r["paths"]["stale"] == 0
            assert r["paths"]["stats_fetches"] == 0
            assert sum(p["one_trip"] for p in r["paths_each"]) >= r["requests"]
            assert r["coordinator_cpu_s"] is None or r["coordinator_cpu_s"] >= 0
    assert [b["arm"] for b in blocks] == list(ORDER)


def fake_run(
    py2: dict[int, float], rs: dict[int, float], rs_one: float = 0.5, rs_cpu: float = 0.05
) -> dict:
    """A run where, against py1's 100 q/s, py2 serves ``py2[S]`` times and rs1
    ``rs[S]`` times at 8 and 32 clients; at 1 client rs1's p50 is ``rs_one`` of
    py1's; and rs1's coordinator CPU is ``rs_cpu`` of a Python coordinator's
    (12 s over a 20 s row)."""

    def blk(arm: str, s: int) -> dict:
        kind, n = ARMS[arm]
        rows = []
        for c in (1, 8, 32):
            if arm == "py1":
                q = 100.0
            elif arm == "py2":
                q = 100.0 * (py2[s] if c > 1 else 1.0)
            else:
                q = 100.0 * (rs[s] if c > 1 else 1 / rs_one)
            each = [2000] if n == 1 else ([2000, 0] if c == 1 else [1000, 1000])
            cpu = [12.0 * rs_cpu] if kind == "rust" else [12.0 / n] * n
            rows.append(fake_row(c, q, cpu, each))
        return {
            "arm": arm,
            "kind": kind,
            "coordinators": n,
            "warm": [{"queries": 50, "not_200": 0}] * n,
            "check": [{"queries": 50, "same_up_to_ties": 50, "not_answered_200": 0}] * n,
            "rows": rows,
        }

    run = {
        "closed_loop": {"clients": [1, 8, 32]},
        "layouts": [{"shards": s, "blocks": [blk(a, s) for a in ORDER]} for s in sorted(py2)],
        "machine": {"cpu": "test", "extension_build": "release"},
    }
    run["summary"] = summary(run)
    return run


GOOD = {"py2": {1: 1.05, 2: 1.15, 4: 1.2}, "rs": {1: 1.2, 2: 1.4, 4: 1.9}}


def test_summary_takes_each_arms_median_and_the_compiled_arm_over_each_python_arm() -> None:
    run = fake_run(**GOOD)
    # the two blocks of an arm differ: the median is their mean, not either
    for b in run["layouts"][2]["blocks"][:3]:
        b["rows"][1]["qps"] *= 1.1
    row = next(r for r in summary(run) if (r["shards"], r["clients"]) == (4, 8))
    assert row["py1"]["qps"] == pytest.approx(105.0)
    assert row["py2"]["qps"] == pytest.approx(126.0)
    assert row["rs1"]["qps"] == pytest.approx(199.5)
    assert row["rs1_over_py1"]["qps"] == pytest.approx(1.9)
    assert row["rs1_over_py2"]["qps"] == pytest.approx(199.5 / 126.0)
    assert row["rs1"]["coordinator_cpu_ms_per_query"] == pytest.approx(0.3)
    assert row["py2"]["coordinator_cpu_ms_per_query"] == pytest.approx(6.0)
    one = next(r for r in summary(run) if (r["shards"], r["clients"]) == (4, 1))
    assert one["rs1_over_py1"]["p50"] == pytest.approx(0.5)


def test_the_scorer_holds_a_run_that_meets_every_bound() -> None:
    claims = score(fake_run(**GOOD))
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]


def test_the_scorer_misses_what_falls_short() -> None:
    run = fake_run(
        py2={1: 1.0, 2: 1.1, 4: 1.05}, rs={1: 0.98, 2: 1.2, 4: 1.4}, rs_one=0.95, rs_cpu=0.5
    )
    by = {c["id"]: c for c in score(run)}
    held = {cid for cid, c in by.items() if c["held"]}
    assert held == {"exact", "paths_pure", "split_even", "rs_over_py2_4", "p99_8_4"}
    assert by["rs_over_py2_4"]["value"] == pytest.approx(1.4 / 1.05)
    assert by["rs_over_py2_2"]["value"] == pytest.approx(1.2 / 1.1)
    assert by["rs_32_not_worse"]["value"] == pytest.approx(0.98)
    assert by["p50_one_client_all"]["value"] == pytest.approx(0.95)
    assert by["coord_cpu_4"]["value"] == pytest.approx(0.5)
    assert by["coord_vcpus_4"]["value"] == pytest.approx(0.3)
    assert by["py2_repeats_4"]["value"] == pytest.approx(1.05)
    assert by["p99_8_4"]["value"] == pytest.approx(1.05 / 1.4)


def test_each_claim_reads_its_own_cell() -> None:
    # every layout and load differs, so a claim reading a neighbour's cell shows
    run = fake_run(py2={1: 1.0, 2: 1.1, 4: 1.25}, rs={1: 1.3, 2: 1.65, 4: 2.5})
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            if b["arm"] == "rs1":
                b["rows"][2]["qps"] *= {1: 0.9, 2: 0.8, 4: 0.6}[lay["shards"]]
                b["rows"][0]["external_latency_ms"]["p50"] /= {1: 0.6, 2: 0.8, 4: 1.0}[
                    lay["shards"]
                ]
    run["summary"] = summary(run)
    v = claim_values(run)
    assert v["rs_over_py2_1"] == pytest.approx(1.3)
    assert v["rs_over_py2_2"] == pytest.approx(1.5)
    assert v["rs_over_py2_4"] == v["rs_much_over_py2_4"] == pytest.approx(2.0)
    assert v["rs_over_py1_4"] == pytest.approx(2.5)
    assert v["py2_repeats_4"] == pytest.approx(1.25)
    # 32 clients: 1.17, 1.2 and 1.2 times py2; the smallest
    assert v["rs_32_not_worse"] == pytest.approx(1.3 * 0.9)
    # 1 client: p50 0.5 / 0.6, 0.5 / 0.8 and 0.5 of py1's; the largest, and 4 shards' own
    assert v["p50_one_client_all"] == pytest.approx(0.5 / 0.6)
    assert v["p50_one_client_4"] == pytest.approx(0.5)


def test_bad_checks_impure_rows_and_uneven_splits_fail_their_claims() -> None:
    run = fake_run(**GOOD)
    assert (claim_values(run)["exact"], claim_values(run)["split_even"]) == (0, 0)
    bad = copy.deepcopy(run)
    bad["layouts"][1]["blocks"][2]["check"] = [
        {"queries": 50, "same_up_to_ties": 48, "not_answered_200": 1}
    ]
    bad["layouts"][0]["blocks"][1]["warm"] = [
        {"queries": 50, "not_200": 0},
        {"queries": 50, "not_200": 2},
    ]
    r = bad["layouts"][2]["blocks"][3]["rows"][1]
    r["paths"] = {**r["paths"], "two_phase": 1, "stale": 2, "stats_fetches": 4}
    r = bad["layouts"][2]["blocks"][4]["rows"][1]  # py2, 8 clients
    assert r["concurrency"] == 8 and len(r["paths_each"]) == 2
    r["paths_each"][0]["one_trip"], r["paths_each"][1]["one_trip"] = 1200, 800
    v = claim_values(bad)
    assert v["exact"] == 5 and v["paths_pure"] == 7
    assert v["split_even"] == pytest.approx(0.1)


def test_a_value_on_its_bound_holds_and_one_past_it_misses(monkeypatch) -> None:
    on = {cid: bound for cid, _, _, bound in CLAIMS}
    monkeypatch.setattr(coord_rs, "claim_values", lambda run: on)
    assert all(c["held"] for c in score({}))
    step = {"ge": -1e-9, "le": 1e-9, "eq": 1}
    past = {cid: bound + step[op] for cid, _, op, bound in CLAIMS}
    monkeypatch.setattr(coord_rs, "claim_values", lambda run: past)
    assert not any(c["held"] for c in score({}))


def test_the_predictions_claims_are_the_ones_the_scorer_checks() -> None:
    pred = json.loads((RESULTS / "coord_rs_nq_prediction.json").read_text())
    assert [c["id"] for c in pred["claims"]] == [c[0] for c in CLAIMS]
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        assert (c["id"], c["op"], c["bound"]) == (cid, op, bound)
        assert 0 < c["p"] < 1
    assert pred["order"].count("py1, py2, rs1, rs1, py2, py1") == 1
    assert set(pred["arms"]) == set(ARMS)


def test_the_predictions_basis_follows_from_the_coord_workers_run() -> None:
    pred = json.loads((RESULTS / "coord_rs_nq_prediction.json").read_text())
    basis = " ".join(pred["basis"])
    run = json.loads((RESULTS / "coord_workers_nq.json").read_text())
    assert run["machine"]["cpu"] == "INTEL(R) XEON(R) PLATINUM 8573C"

    def cell(shards: int, clients: int, arm: str) -> dict[str, float]:
        """Per block, then the median: q/s, coordinator and shard CPU per
        handled query (ms), and the server side's vCPUs."""
        lay = next(x for x in run["layouts"] if x["shards"] == shards)
        vals = []
        for b in lay["blocks"]:
            if b["arm"] == arm:
                r = next(x for x in b["rows"] if x["concurrency"] == clients)
                handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
                vals.append(
                    {
                        "qps": r["qps"],
                        "coord": 1e3 * r["coordinator_cpu_s"] / handled,
                        "shard": 1e3 * (r["server_cpu_s"] - r["coordinator_cpu_s"]) / handled,
                        "busy": r["server_cpu_cores"],
                    }
                )
        assert len(vals) == 2
        return {k: statistics.median(v[k] for v in vals) for k in vals[0]}

    two = {n: cell(n, 8, "c2") for n in (1, 2, 4)}
    one = {n: cell(n, 8, "c1") for n in (1, 2, 4)}
    frags = [
        f"1 shard {two[1]['qps']:.0f} q/s, coordinators {two[1]['coord']:.2f} ms and shards "
        f"{two[1]['shard']:.2f} ms a query, server side {two[1]['busy']:.2f} vCPUs busy",
        f"One Python coordinator: {one[1]['qps']:.0f}, {one[2]['qps']:.0f} and "
        f"{one[4]['qps']:.0f} q/s",
    ]
    for n in (2, 4):
        t = two[n]
        frags.append(
            f"{n} shards {t['qps']:.0f} q/s, {t['coord']:.2f} ms and {t['shard']:.2f} ms, "
            f"{t['busy']:.2f} vCPUs"
        )
    # the model: busy vCPUs / (shard ms + coordinator ms), at its two ends
    for n, text in ((4, "at 4 shards"), (2, "at 2 shards"), (1, "at 1 shard")):
        lo = 2.85e3 / (1.12 * two[n]["shard"] + 0.6)
        hi = 2.95e3 / (two[n]["shard"] + 0.1)
        frags.append(f"{lo:.0f} to {hi:.0f}")
        frags.append(f"{text} (" + f"{lo / two[n]['qps']:.2f} to {hi / two[n]['qps']:.2f}")
        frags.append(f"{lo / one[n]['qps']:.2f} to {hi / one[n]['qps']:.2f}")
    solo = {n: cell(n, 1, "c1") for n in (1, 2, 4)}
    wall = {n: 1e3 / solo[n]["qps"] for n in solo}
    frags.append(f"{wall[1]:.2f}, {wall[2]:.2f} and {wall[4]:.2f} ms")
    frags.append(f"{solo[1]['coord']:.2f}, {solo[2]['coord']:.2f} and {solo[4]['coord']:.2f} ms")
    ends = [
        f"{(wall[n] - solo[n]['coord'] + 0.1) / wall[n]:.2f} to "
        f"{(wall[n] - solo[n]['coord'] + 0.6) / wall[n]:.2f}"
        for n in (1, 2, 4)
    ]
    frags.append(f"{ends[0]}, {ends[1]} and {ends[2]}")
    for f in frags:
        assert f in basis, f
    # every bound on a q/s ratio sits inside or under its modelled range
    bounds = {c["id"]: c["bound"] for c in pred["claims"]}
    for cid, n, base in (
        ("rs_over_py2_4", 4, two),
        ("rs_over_py2_2", 2, two),
        ("rs_over_py2_1", 1, two),
        ("rs_over_py1_4", 4, one),
    ):
        hi = 2.95e3 / (two[n]["shard"] + 0.1) / base[n]["qps"]
        assert bounds[cid] < hi, cid


def outcome_fragments(o: dict, run: dict) -> list[str]:
    """Every number in the outcome's prose that comes from the run, rebuilt
    from its computed keys, the run file and coord_workers' outcome."""
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}
    v = {c["id"]: c["value"] for c in o["claims"]}
    cw = json.loads((RESULTS / "coord_workers_nq_outcome.json").read_text())
    cw48 = next(r for r in cw["summary"] if (r["shards"], r["clients"]) == (4, 8))

    def f2(x: float) -> str:
        return f"{x:.2f}"

    def three(c: int, ratio: str, key: str = "qps") -> str:
        r = [f2(s[(n, c)][ratio][key]) for n in (1, 2, 4)]
        return f"{r[0]}, {r[1]} and {r[2]}"

    def shard_ms(x: dict) -> float:
        return 1e3 * x["shard_vcpus"] / x["qps"]

    a = s[(4, 8)]
    py1, py2, rs1 = a["py1"], a["py2"], a["rs1"]
    one, q32 = s[(4, 1)], s[(4, 32)]
    cpu1 = {arm: one[arm]["coordinator_cpu_ms_per_query"] for arm in ("py1", "rs1")}
    ident = sorted(
        {c["identical_top_k"] for lay in run["layouts"] for b in lay["blocks"] for c in b["check"]}
    )
    return [
        f"({o['cpu']}, 4 vCPUs on 2 cores), {o['extension_build']} build",
        f"served {py1['qps']:.0f} q/s at 4 shards and 8 clients here against "
        f"{cw48['c1']['qps']:.0f} there",
        f"{o['held']} of {o['of']} claims held",
        f"({ident[0]} or {ident[-1]} in the identical order)",
        f"all {run['queries']:,} queries",
        f"within {math.ceil(v['split_even'] * 1e4) / 1e4:.4f} of half",
        f"served {three(8, 'rs1_over_py2')} times two Python coordinators'",
        ", ".join(
            f"{s[(n, 8)]['rs1']['qps']:.0f} against {s[(n, 8)]['py2']['qps']:.0f}"
            for n in (1, 2, 4)
        ),
        f"and {three(8, 'rs1_over_py1')} times one Python coordinator's",
        f"at 32 clients {three(32, 'rs1_over_py2')} times",
        f"kept {f2(rs1['coordinator_vcpus'])} vCPUs busy, against {f2(py2['coordinator_vcpus'])} "
        f"for the two Python coordinators together and {f2(py1['coordinator_vcpus'])} for one",
        f"at {rs1['coordinator_cpu_ms_per_query']:.2f} ms of CPU a query against "
        f"{py1['coordinator_cpu_ms_per_query']:.2f} for one Python coordinator "
        f"({v['coord_cpu_4']:.3f} of it)",
        f"from {f2(py2['shard_vcpus'])} behind two Python coordinators to {f2(rs1['shard_vcpus'])}",
        f"kept {f2(rs1['server_vcpus'])} of its 3 busy",
        f"{shard_ms(py2):.1f} ms behind two Python coordinators and {shard_ms(rs1):.1f} behind",
        f"{1 - shard_ms(rs1) / shard_ms(py2):.1%} less",
        f"p50 was {three(8, 'rs1_over_py2', 'p50')} of two Python coordinators' and its p99 "
        f"{three(8, 'rs1_over_py2', 'p99')}",
        f"at 32 clients its p99 was {three(32, 'rs1_over_py2', 'p99')}",
        f"p50 was {three(1, 'rs1_over_py1', 'p50')} of one Python coordinator's",
        f"served {v['py2_repeats_4']:.2f} times one's q/s at 4 shards and 8 clients "
        f"({cw48['c2_over_c1']['qps']:.2f} on the 8573C)",
        f"to {q32['py2']['p99']:.1f} ms against {q32['py1']['p99']:.1f} "
        f"({q32['py2']['p99'] / q32['py1']['p99']:.2f} times)",
        f"p99 there was {q32['rs1']['p99']:.1f} ms",
        f"{f2(s[(2, 1)]['rs1_over_py1']['p50'])} and {f2(s[(4, 1)]['rs1_over_py1']['p50'])} "
        "of one Python coordinator's",
        f"held at {v['p50_one_client_4']:.4f} against its bound of 0.60",
        f"fell by {one['py1']['p50'] - one['rs1']['p50']:.2f} ms "
        f"({one['py1']['p50']:.2f} to {one['rs1']['p50']:.2f})",
        f"fell by {cpu1['py1'] - cpu1['rs1']:.2f} ms ({cpu1['py1']:.2f} to {cpu1['rs1']:.2f})",
        f"at its top edge ({v['rs_over_py2_4']:.3f})",
        f"({shard_ms(py2):.2f} to {shard_ms(rs1):.2f} ms at 4 shards and 8 clients)",
        f"py2_repeats_4 held at {v['py2_repeats_4']:.2f}",
        f"the shards hold {f2(rs1['shard_vcpus'])} of the {f2(rs1['server_vcpus'])} busy server "
        f"vCPUs at 4 shards and 8 clients ({rs1['shard_vcpus'] / rs1['server_vcpus']:.0%})",
    ]


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "coord_rs_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "coord_rs_nq.json").read_text())
    pred = json.loads((RESULTS / "coord_rs_nq_prediction.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for f in outcome_fragments(o, run):
        assert f in prose, f
    v = {c["id"]: c["value"] for c in o["claims"]}
    # the bounds stated in the prose are true, not rounded down
    assert v["split_even"] <= math.ceil(v["split_even"] * 1e4) / 1e4
    assert v["p50_one_client_4"] <= 0.60 and v["rs_over_py2_4"] <= 1.58
    # the model's ranges quoted in the prose are the prediction's
    basis = " ".join(pred["basis"])
    for r in ("1.05 to 1.32", "1.13 to 1.40", "1.30 to 1.58", "0.60 to 0.70", "0.45 to 0.52"):
        assert r in basis and r in prose, r
    assert "256 to 310 q/s at 4 shards" in basis and "(256 to 310 at 4 shards)" in prose
    # every 8-client ratio over two Python coordinators lies inside its modelled range
    s = {(r["shards"], r["clients"]): r["rs1_over_py2"]["qps"] for r in o["summary"]}
    assert 1.05 <= s[(1, 8)] <= 1.32 and 1.13 <= s[(2, 8)] <= 1.40 and 1.30 <= s[(4, 8)] <= 1.58
    p50 = {
        n: r["rs1_over_py1"]["p50"]
        for r in o["summary"]
        for n in [r["shards"]]
        if r["clients"] == 1
    }
    assert p50[2] > 0.70 and p50[4] > 0.52
    assert o["cpu"] in " ".join(o["order_of_events"]) and o["extension_build"] == "release"
    # the run predates the ``programs`` key a block records now
    assert all("programs" not in b for lay in run["layouts"] for b in lay["blocks"])


def test_in_every_loaded_cell_the_compiled_blocks_beat_every_python_block() -> None:
    run = json.loads((RESULTS / "coord_rs_nq.json").read_text())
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
            assert all(len(q) == 2 for q in qps.values())
            assert min(qps["rs1"]) > max(qps["py1"] + qps["py2"]), (lay["shards"], c, qps)


def rescore(tmp_path: Path) -> dict:
    """Run ``coord_rs outcome`` as a script over the files in ``tmp_path``
    (code below the main guard would fail here) and read what it wrote."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.coord_rs",
            "outcome",
            "coord_rs_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "15 of 15 held" in done.stdout
    return json.loads((tmp_path / "coord_rs_nq_outcome.json").read_text())


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "coord_rs_nq_outcome.json").read_text())
    shutil.copy(RESULTS / "coord_rs_nq.json", tmp_path)
    # with no outcome file yet: the computed keys, no prose
    assert rescore(tmp_path) == {k: v for k, v in committed.items() if k not in PROSE}
    # over the committed outcome: the same file, its prose kept
    shutil.copy(RESULTS / "coord_rs_nq_outcome.json", tmp_path)
    assert rescore(tmp_path) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "coord_rs_nq_outcome.json").read_text()
    assert written == (RESULTS / "coord_rs_nq_outcome.json").read_text()
