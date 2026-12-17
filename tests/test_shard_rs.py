"""The compiled shard server against the Python one: a block that talks to the
program its arm names, and a scorer that reads the summary the way the
prediction says."""

import argparse
import copy
import json
import statistics
from pathlib import Path

import pytest
from test_xproc_scale import DOCS

from search_engine.bench import coord_rs, loadgen, shard_rs
from search_engine.bench.shard_rs import (
    ARMS,
    CLAIMS,
    ORDER,
    TARGET_QPS,
    block,
    claim_values,
    in_process,
    score,
    summary,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy

RESULTS = Path(__file__).resolve().parents[1] / "results"

built = pytest.mark.skipif(
    not (loadgen.BINARY.is_file() and coord_rs.BINARY.is_file() and shard_rs.BINARY.is_file()),
    reason="a binary is not built: cargo build --release -p loadgen -p coordinator -p shard",
)

QUERIES = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]


def test_the_order_is_a_palindrome_over_the_two_arms() -> None:
    assert ORDER == ("py", "rs", "rs", "py")
    assert list(reversed(ORDER)) == list(ORDER)
    assert ARMS == {"py": "python", "rs": "rust"}


@pytest.fixture(scope="module")
def indexes(tmp_path_factory):
    work = tmp_path_factory.mktemp("shard_rs")
    build_indexes(DOCS, [2], work)
    return work


def test_in_process_sums_each_shards_search_cost(indexes) -> None:
    one = in_process([indexes / "whole.idx"], QUERIES, 5)
    two = in_process([indexes / f"s2_{j}.idx" for j in range(2)], QUERIES, 5)
    assert [e["index"] for e in two["each"]] == ["s2_0.idx", "s2_1.idx"]
    assert two["cpu_ms_per_query"] == pytest.approx(sum(e["cpu_ms_per_query"] for e in two["each"]))
    assert two["steps_per_query"] == pytest.approx(sum(e["steps_per_query"] for e in two["each"]))
    assert one["cpu_ms_per_query"] > 0 and one["steps_per_query"] > 0


@built
def test_every_block_runs_its_arms_program_and_agrees_with_one_process(indexes) -> None:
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
        shard_threads=2,
    )
    shards = [indexes / f"s2_{j}.idx" for j in range(2)]
    with Procs() as procs:
        ref = procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(indexes / "whole.idx")}
        )
        wait_healthy(ref, timeout=120)
        blocks = [block(arm, i, shards, ref, QUERIES, args) for i, arm in enumerate(ORDER)]
    for b in blocks:
        assert b["kind"] == ARMS[b["arm"]]
        assert len(b["programs"]) == 2
        for name in b["programs"]:
            assert (name == "se-shard") == (b["kind"] == "rust"), b["programs"]
            assert b["kind"] == "rust" or name.lower().startswith("python"), b["programs"]
        assert b["coordinator_program"] == "se-coordinator"
        assert all(w["queries"] == 5 and w["not_200"] == 0 for w in b["warm"])
        assert all(c["same_up_to_ties"] == 5 for c in b["check"])
        for r in b["rows"]:
            assert r["errors"] == 0 and r["requests"] > 0
            assert r["paths"]["two_phase"] == r["paths"]["stale"] == 0
            assert r["paths"]["stats_fetches"] == 0
    assert [b["arm"] for b in blocks] == list(ORDER)


def fake_row(c: int, qps: float, server_s: float, lat: float = 200.0, handled: int = 2000) -> dict:
    """A 20 s row: the server side used ``server_s`` CPU seconds, 1 s of them
    the coordinator's, over ``handled`` queries; p99 is ``lat`` * c / q/s."""
    return {
        "concurrency": c,
        "qps": qps,
        "requests": int(qps * 20),
        "external_latency_ms": {"p50": lat / 2 * c / qps, "p99": lat * c / qps},
        "server_cpu_s": server_s,
        "server_cpu_cores": server_s / 20,
        "coordinator_cpu_s": 1.0,
        "coordinator_cpu_s_each": [1.0],
        "paths_each": [{"one_trip": handled, "two_phase": 0, "stale": 0, "stats_fetches": 0}],
        "paths": {"one_trip": handled, "two_phase": 0, "stale": 0, "stats_fetches": 0},
    }


INPROC = {1: 3.0, 2: 3.9, 4: 4.5}


def fake_run(
    cpu: dict[int, float], qps: dict[int, float], qps32: float | None = None, lat: float = 200.0
) -> dict:
    """Against py's 100 q/s and 49 s of shard CPU a row (24.5 ms a query over
    2,000 queries), rs uses ``cpu[S]`` of py's shard CPU and serves ``qps[S]``
    times its q/s at 8 clients (``qps32`` at 32 clients, else the same)."""

    def blk(arm: str, s: int) -> dict:
        rows = []
        for c in (1, 8, 32):
            if arm == "py":
                rows.append(fake_row(c, 100.0, 50.0, lat))
            else:
                gain = qps[s] if c != 32 or qps32 is None else qps32
                rows.append(fake_row(c, 100.0 * gain, 1.0 + 49.0 * cpu[s], lat))
        kind = ARMS[arm]
        name = "se-shard" if kind == "rust" else "python3.12"
        return {
            "arm": arm,
            "kind": kind,
            "programs": [name] * s,
            "warm": [{"queries": 50, "not_200": 0}],
            "check": [{"queries": 50, "same_up_to_ties": 50, "not_answered_200": 0}],
            "rows": rows,
        }

    run = {
        "closed_loop": {"clients": [1, 8, 32]},
        "layouts": [
            {
                "shards": s,
                "in_process": {"cpu_ms_per_query": INPROC[s]},
                "blocks": [blk(a, s) for a in ORDER],
            }
            for s in sorted(cpu)
        ],
        "machine": {"cpu": "test", "extension_build": "release"},
    }
    run["summary"] = summary(run)
    return run


GOOD = {"cpu": {1: 0.9, 2: 0.8, 4: 0.65}, "qps": {1: 1.1, 2: 1.25, 4: 1.6}}


def test_summary_takes_each_arms_median_and_shard_cpu_per_query() -> None:
    run = fake_run(**GOOD)
    # the two blocks of an arm differ: the median is their mean, not either
    for b in run["layouts"][2]["blocks"][:2]:
        b["rows"][1]["qps"] *= 1.1
    row = next(r for r in summary(run) if (r["shards"], r["clients"]) == (4, 8))
    assert row["py"]["qps"] == pytest.approx(105.0)
    assert row["rs"]["qps"] == pytest.approx(168.0)
    assert row["rs_over_py"]["qps"] == pytest.approx(1.6)
    # (50 - 1) s over 2,000 queries, and (1 + 49 * 0.65 - 1) s
    assert row["py"]["shard_cpu_ms_per_query"] == pytest.approx(24.5)
    assert row["rs"]["shard_cpu_ms_per_query"] == pytest.approx(24.5 * 0.65)
    assert row["rs_over_py"]["shard_cpu_ms_per_query"] == pytest.approx(0.65)
    # q/s per busy server vCPU, then the vCPUs for the target
    busy = (1 + 49 * 0.65) / 20
    assert row["rs"]["qps_per_server_vcpu"] == pytest.approx(168.0 / busy)
    assert row["rs"]["vcpus_for_target"] == pytest.approx(TARGET_QPS * busy / 168.0)
    assert row["in_process_cpu_ms_per_query"] == INPROC[4]


def test_the_scorer_holds_a_run_that_meets_every_bound() -> None:
    run = fake_run(**GOOD)
    # vCPUs for 10,000 q/s: shrink the CPU of every row so the projection fits
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for r in b["rows"]:
                r["server_cpu_cores"] = r["server_cpu_s"] / 2000
    run["summary"] = summary(run)
    claims = score(run)
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]


def test_the_scorer_misses_what_falls_short() -> None:
    run = fake_run(
        cpu={1: 0.97, 2: 0.95, 4: 0.97}, qps={1: 1.01, 2: 1.05, 4: 1.1}, qps32=0.95, lat=2000
    )
    by = {c["id"]: c for c in score(run)}
    held = {cid for cid, c in by.items() if c["held"]}
    assert held == {"exact", "paths_pure", "programs", "split_cost_4", "p99_8_all"}
    assert by["cpu_4"]["value"] == pytest.approx(0.97)
    assert by["cpu_1"]["value"] == pytest.approx(0.97)
    assert by["cpu_falls_with_shards"]["value"] == pytest.approx(1.0)
    assert by["split_cost_4"]["value"] == pytest.approx(1.5)
    assert by["qps_4"]["value"] == pytest.approx(1.1)
    assert by["qps_32_all"]["value"] == pytest.approx(0.95)
    assert by["p99_8_all"]["value"] == pytest.approx(1 / 1.01)
    # 2,000 ms over 4 shards' 110 q/s at 8 clients
    assert by["p99_target_4"]["value"] == pytest.approx(2000 * 8 / 110)
    assert by["vcpus_4"]["value"] > 65


def test_each_claim_reads_its_own_cell() -> None:
    # every layout and load differs, so a claim reading a neighbour's cell shows
    run = fake_run(cpu={1: 0.9, 2: 0.8, 4: 0.6}, qps={1: 1.1, 2: 1.3, 4: 1.7})
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            if b["arm"] == "rs":
                b["rows"][2]["qps"] *= {1: 0.9, 2: 0.8, 4: 0.7}[lay["shards"]]
    run["summary"] = summary(run)
    v = claim_values(run)
    assert v["qps_1"] == pytest.approx(1.1)
    assert v["qps_2"] == pytest.approx(1.3)
    assert v["qps_4"] == v["qps_4_much"] == pytest.approx(1.7)
    assert v["cpu_4"] == v["cpu_4_much"] == pytest.approx(0.6)
    assert v["cpu_1"] == pytest.approx(0.9)
    assert v["cpu_falls_with_shards"] == pytest.approx(0.6 / 0.9)
    assert v["split_cost_4"] == pytest.approx(INPROC[4] / INPROC[1])
    # 32 clients: 0.99, 1.04 and 1.19 times py; the smallest
    assert v["qps_32_all"] == pytest.approx(1.1 * 0.9)
    # 8 clients: p99 falls as q/s rises, so the largest ratio is 1 shard's
    assert v["p99_8_all"] == pytest.approx(1 / 1.1)


def test_bad_checks_impure_rows_and_wrong_programs_fail_their_claims() -> None:
    run = fake_run(**GOOD)
    v = claim_values(run)
    assert (v["exact"], v["paths_pure"], v["programs"]) == (0, 0, 0)
    bad = copy.deepcopy(run)
    bad["layouts"][1]["blocks"][2]["check"] = [
        {"queries": 50, "same_up_to_ties": 48, "not_answered_200": 1}
    ]
    bad["layouts"][0]["blocks"][1]["warm"] = [{"queries": 50, "not_200": 2}]
    r = bad["layouts"][2]["blocks"][3]["rows"][1]
    r["paths"] = {**r["paths"], "two_phase": 1, "stale": 2, "stats_fetches": 4}
    # an rs block that ran Python shards, and a py block that ran se-shard
    bad["layouts"][2]["blocks"][1]["programs"][3] = "python3.12"
    bad["layouts"][1]["blocks"][0]["programs"][0] = "se-shard"
    bad["layouts"][0]["blocks"][3]["programs"][0] = None
    v = claim_values(bad)
    assert v["exact"] == 5 and v["paths_pure"] == 7 and v["programs"] == 3


def test_a_value_on_its_bound_holds_and_one_past_it_misses(monkeypatch) -> None:
    inside = {"ge": 0, "le": 0, "eq": 0, "lt": -1e-9}
    on = {cid: bound + inside[op] for cid, _, op, bound in CLAIMS}
    monkeypatch.setattr(shard_rs, "claim_values", lambda run: on)
    assert all(c["held"] for c in score({}))
    step = {"ge": -1e-9, "le": 1e-9, "eq": 1, "lt": 0}
    past = {cid: bound + step[op] for cid, _, op, bound in CLAIMS}
    monkeypatch.setattr(shard_rs, "claim_values", lambda run: past)
    assert not any(c["held"] for c in score({}))


def test_the_predictions_claims_are_the_ones_the_scorer_checks() -> None:
    pred = json.loads((RESULTS / "shard_rs_nq_prediction.json").read_text())
    assert [c["id"] for c in pred["claims"]] == [c[0] for c in CLAIMS]
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        assert (c["id"], c["op"], c["bound"]) == (cid, op, bound)
        assert 0 < c["p"] < 1
    assert pred["order"].count("py, rs, rs, py") == 1
    assert set(pred["arms"]) == set(ARMS)
    assert "--shard-threads 3" in pred["command"] and "--out shard_rs_nq" in pred["command"]


def test_the_predictions_basis_follows_from_the_committed_runs() -> None:
    pred = json.loads((RESULTS / "shard_rs_nq_prediction.json").read_text())
    basis = " ".join(pred["basis"])
    run = json.loads((RESULTS / "coord_rs_nq.json").read_text())
    assert run["machine"]["cpu"] == "Intel(R) Xeon(R) 6975P-C"

    def cell(n: int) -> dict[str, float]:
        """rs1 at 8 clients, per block and then the median: q/s, shard CPU per
        handled query (ms), the server side's vCPUs and p99."""
        lay = next(x for x in run["layouts"] if x["shards"] == n)
        vals = []
        for b in lay["blocks"]:
            if b["arm"] == "rs1":
                r = next(x for x in b["rows"] if x["concurrency"] == 8)
                handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
                vals.append(
                    {
                        "qps": r["qps"],
                        "shard": 1e3 * (r["server_cpu_s"] - r["coordinator_cpu_s"]) / handled,
                        "busy": r["server_cpu_cores"],
                        "p99": r["external_latency_ms"]["p99"],
                    }
                )
        assert len(vals) == 2
        return {k: statistics.median(v[k] for v in vals) for k in vals[0]}

    c = {n: cell(n) for n in (1, 2, 4)}
    frags = [
        f"1 shard {c[1]['qps']:.0f} q/s, shards {c[1]['shard']:.2f} ms a query, server side "
        f"{c[1]['busy']:.2f} vCPUs busy, p99 {c[1]['p99']:.1f} ms",
    ]
    for n in (2, 4):
        frags.append(
            f"{n} shards {c[n]['qps']:.0f} q/s, {c[n]['shard']:.2f} ms, {c[n]['busy']:.2f} vCPUs, "
            f"p99 {c[n]['p99']:.1f} ms"
        )
    frags.append(f"{TARGET_QPS / (c[4]['qps'] / c[4]['busy']):.1f} server vCPUs for 10,000 q/s")
    qc = json.loads((RESULTS / "query_cost_nq.json").read_text())
    g = qc["sampled"]["groups"]
    cpu8 = next(r for r in qc["layouts"][0]["load"] if r["concurrency"] == 8)
    cpu8 = cpu8["server_cpu_ms_per_query"]
    other = 1 - g["rust_extension"] - g["kernel"]
    frags.append(
        f"{g['rust_extension']:.1%} of its CPU in the Rust extension, {g['kernel']:.1%} in the "
        f"kernel and {other:.1%} in the interpreter"
    )
    frags.append(f"{cpu8:.2f} ms, so {other * cpu8:.2f} ms of a request was Python's")
    lo, hi = other * c[1]["shard"], (c[4]["shard"] - c[1]["shard"]) / 3
    frags.append(f"{other:.1%} of the 1-shard {c[1]['shard']:.2f} ms, {lo:.2f} ms")
    frags.append(f"at most {hi:.2f} ms")
    frags.append(f"(({c[4]['shard']:.2f} - {c[1]['shard']:.2f}) / 3)")
    ratio = {}
    for n in (1, 2, 4):
        s = c[n]["shard"]
        ratio[n] = ((s - n * (hi - 0.05)) / s, (s - n * (lo - 0.15)) / s)
    frags.append(
        f"is {ratio[1][0]:.2f} to {ratio[1][1]:.2f} at 1 shard, {ratio[2][0]:.2f} to "
        f"{ratio[2][1]:.2f} at 2 and {ratio[4][0]:.2f} to {ratio[4][1]:.2f} at 4"
    )
    gains = [f"{1 / ratio[n][1]:.2f} to {1 / ratio[n][0]:.2f}" for n in (1, 2, 4)]
    frags.append(f"q/s rises {gains[0]}, {gains[1]} and {gains[2]} times")
    split = (
        (c[4]["shard"] - 4 * hi) / (c[1]["shard"] - hi),
        (c[4]["shard"] - 4 * lo) / (c[1]["shard"] - lo),
    )
    frags.append(
        f"{split[0]:.2f} to {split[1]:.2f} times one shard's, the low end with O at {hi:.2f}"
    )
    frags.append(f"{c[1]['busy']:.2f} of its 3 vCPUs busy")
    frags.append(f"at 4 shards ({c[4]['busy']:.2f})")
    for f in frags:
        assert f in basis, f
    # every bound on a ratio sits outside its modelled range, on the side the
    # claim allows, and the 'much' claims inside it
    b = {cl["id"]: cl["bound"] for cl in pred["claims"]}
    assert b["cpu_4"] > ratio[4][1] and ratio[4][0] < b["cpu_4_much"] < ratio[4][1]
    assert b["cpu_1"] > ratio[1][1]
    assert b["qps_4"] < 1 / ratio[4][1] < b["qps_4_much"] < 1 / ratio[4][0]
    assert b["qps_2"] < 1 / ratio[2][1]
    assert b["qps_1"] < 1 / ratio[1][1]
    assert split[0] < b["split_cost_4"] < split[1]
    assert b["p99_target_4"] > c[4]["p99"]
    assert b["vcpus_4"] < TARGET_QPS / (c[4]["qps"] / c[4]["busy"])
