"""How a host's se-shard processes share its cores: arm parsing, the block
order, the placement record and its check, the in-process orders, the summary
and ratios, the scorer, and one real block per kind of arm."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_shard_rs import QUERIES, built
from test_xproc_scale import DOCS

from search_engine.bench.shard_place import (
    CLAIMS,
    DEFAULT_ARMS,
    ORDERS,
    PROSE,
    allowed_cpus,
    block,
    block_order,
    claim_values,
    in_process,
    misplaced,
    parse_arm,
    ratios,
    score,
    summary,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy


def test_an_arm_names_its_cpus_and_threads() -> None:
    assert parse_arm("free=0-2:3") == ("free", "0-2", 3)
    assert parse_arm("core=0,2:3") == ("core", "0,2", 3)
    assert parse_arm("local=:2") == ("local", None, 2)
    for bad in ("free", "free=0-2", "=0:1"):
        with pytest.raises(ValueError):
            parse_arm(bad)
    names = [parse_arm(a)[0] for a in DEFAULT_ARMS]
    assert names == ["free", "t1", "core", "one"]
    assert [parse_arm(a)[1:] for a in DEFAULT_ARMS] == [
        ("0-2", 3),
        ("0-2", 1),
        ("0,2", 3),
        ("0", 3),
    ]


def test_the_blocks_run_the_arms_forward_then_back() -> None:
    assert block_order(["a", "b", "c"], 2) == ["a", "b", "c", "c", "b", "a"]
    assert block_order(["a", "b"], 3) == ["a", "b", "b", "a", "a", "b"]
    order = block_order(["free", "t1", "core", "one"], 2)
    assert order == order[::-1]
    # every arm's mean position is the middle
    for a in ("free", "t1", "core", "one"):
        assert sum(i for i, x in enumerate(order) if x == a) / 2 == pytest.approx(3.5)


def test_the_in_process_orders_run_by_shard_by_query_by_query_by_shard() -> None:
    assert ORDERS == ("by_shard", "by_query", "by_query", "by_shard")


def placed_block(**kw):
    b = {
        "cpus": "0-2",
        "threads": 3,
        "programs": ["se-shard", "se-shard"],
        "allowed_cpus": ["0-2", "0,1,2"],
        "search_threads": [3, 3],
    }
    return {**b, **kw}


def test_a_shard_off_its_arms_cpus_threads_or_program_is_misplaced() -> None:
    assert misplaced(placed_block()) == 0
    assert misplaced(placed_block(allowed_cpus=["0-3", "0-2"])) == 1
    assert misplaced(placed_block(allowed_cpus=[None, "0-2"])) == 1
    assert misplaced(placed_block(search_threads=[1, 3])) == 1
    assert misplaced(placed_block(programs=["python3", "se-shard"])) == 1
    assert misplaced(placed_block(programs=[None, "python3"], search_threads=[None, 3])) == 3
    # an unpinned arm checks the program and threads only
    assert misplaced(placed_block(cpus=None, allowed_cpus=[None, "0-3"])) == 0


def test_allowed_cpus_reads_the_kernels_list() -> None:
    import os

    got = allowed_cpus(os.getpid())
    if sys.platform.startswith("linux"):
        assert got is not None and len(got) > 0
    else:
        assert got is None
    assert allowed_cpus(2**30) is None


@pytest.fixture(scope="module")
def indexes(tmp_path_factory):
    work = tmp_path_factory.mktemp("shard_place")
    build_indexes(DOCS, [2], work)
    return work


def test_both_in_process_orders_do_the_same_search(indexes) -> None:
    for paths in ([indexes / "whole.idx"], [indexes / f"s2_{j}.idx" for j in range(2)]):
        ip = in_process(paths, QUERIES, 5)
        assert [p["order"] for p in ip["passes"]] == list(ORDERS)
        steps = {p["steps_per_query"] for p in ip["passes"]}
        assert len(steps) == 1 and steps.pop() > 0
        for o in ("by_shard", "by_query"):
            assert ip[o]["cpu_ms_per_query"] > 0
            mine = [p["cpu_ms_per_query"] for p in ip["passes"] if p["order"] == o]
            assert ip[o]["cpu_ms_per_query"] == pytest.approx(sum(mine) / 2)
        assert ip["stats_docs"] == len(DOCS)


def test_the_split_searches_more_steps_with_summed_statistics(indexes) -> None:
    one = in_process([indexes / "whole.idx"], QUERIES, 5)
    two = in_process([indexes / f"s2_{j}.idx" for j in range(2)], QUERIES, 5)
    assert two["by_shard"]["steps_per_query"] >= one["by_shard"]["steps_per_query"]


@built
@pytest.mark.parametrize("threads", [1, 2])
def test_a_block_places_its_shards_and_agrees_with_one_process(indexes, threads) -> None:
    args = argparse.Namespace(
        k=5,
        check=5,
        warm=3,
        clients=[1, 4],
        seconds=0.5,
        warmup=0.2,
        generator="rust",
        gen_threads=1,
        coord_cpus=None,
        client_cpus=None,
    )
    shards = [indexes / f"s2_{j}.idx" for j in range(2)]
    with Procs() as procs:
        ref = procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(indexes / "whole.idx")}
        )
        wait_healthy(ref, timeout=120)
        b = block("free", None, threads, 0, shards, ref, QUERIES, args)
    assert b["arm"] == "free" and b["cpus"] is None and b["threads"] == threads
    assert b["programs"] == ["se-shard", "se-shard"]
    assert b["search_threads"] == [threads, threads]
    assert b["coordinator_program"] == "se-coordinator"
    assert misplaced(b) == 0
    assert b["warm"][0]["queries"] == 3 and b["warm"][0]["not_200"] == 0
    assert all(c["same_up_to_ties"] == 5 and c["not_answered_200"] == 0 for c in b["check"])
    assert [r["concurrency"] for r in b["rows"]] == [1, 4]
    for r in b["rows"]:
        assert r["errors"] == 0 and r["paths"]["two_phase"] == 0
    if sys.platform.startswith("linux"):
        assert all(a is not None for a in b["allowed_cpus"])


ARMS = [
    {"name": "free", "cpus": "0-2", "threads": 3},
    {"name": "t1", "cpus": "0-2", "threads": 1},
    {"name": "core", "cpus": "0,2", "threads": 3},
    {"name": "one", "cpus": "0", "threads": 3},
]
# shard CPU ms per query and q/s by (shards, arm, clients)
CPU = {
    (1, "free", 1): 3.5,
    (1, "free", 8): 3.75,
    (4, "free", 1): 5.6,
    (4, "free", 8): 5.4,
    (1, "t1", 1): 3.5,
    (1, "t1", 8): 3.5,
    (4, "t1", 1): 5.5,
    (4, "t1", 8): 5.3,
    (1, "core", 1): 3.4,
    (1, "core", 8): 3.6,
    (4, "core", 1): 5.2,
    (4, "core", 8): 5.0,
    (1, "one", 1): 3.4,
    (1, "one", 8): 3.4,
    (4, "one", 1): 5.0,
    (4, "one", 8): 4.9,
}
QPS = {(n, a, c): 100.0 * c for n, a, c in CPU}
QPS[(1, "t1", 8)] = 300.0  # one search thread caps one shard
QPS[(4, "core", 8)] = 600.0


def fake_row(c, cpu_ms, qps, **paths):
    handled = 1000
    return {
        "concurrency": c,
        "qps": qps,
        "server_cpu_s": 1.0 + cpu_ms,
        "server_cpu_cores": 2.0,
        "coordinator_cpu_s": 1.0,
        "coordinator_cpu_s_each": [1.0],
        "paths": {"one_trip": handled, "two_phase": 0, "stale": 0, "stats_fetches": 0, **paths},
        "errors": 0,
        "external_latency_ms": {"p50": 3.0, "p99": 9.0},
    }


def fake_run(cpu=None, qps=None, ip=None):
    """A run in the shape ``summary``, ``ratios`` and ``claim_values`` read:
    two blocks per arm and layout, both with the same values."""
    cpu, qps = cpu or CPU, qps or QPS
    ip = ip or {1: (3.5, 3.55, 80_000), 4: (3.7, 4.6, 106_000)}
    layouts = []
    for n in (1, 4):
        blocks = []
        for order, a in enumerate(block_order([x["name"] for x in ARMS], 2)):
            arm = next(x for x in ARMS if x["name"] == a)
            blocks.append(
                {
                    "arm": a,
                    "order": order,
                    "cpus": arm["cpus"],
                    "threads": arm["threads"],
                    "programs": ["se-shard"] * n,
                    "allowed_cpus": [arm["cpus"]] * n,
                    "search_threads": [arm["threads"]] * n,
                    "warm": [{"queries": 1000, "not_200": 0}],
                    "check": [{"queries": 200, "same_up_to_ties": 200, "not_answered_200": 0}],
                    "rows": [fake_row(c, cpu[(n, a, c)], qps[(n, a, c)]) for c in (1, 8)],
                }
            )
        by_shard, by_query, steps = ip[n]
        layouts.append(
            {
                "shards": n,
                "blocks": blocks,
                "in_process": {
                    "by_shard": {"cpu_ms_per_query": by_shard, "steps_per_query": steps},
                    "by_query": {"cpu_ms_per_query": by_query, "steps_per_query": steps},
                },
            }
        )
    run = {"arms": ARMS, "clients": [1, 8], "layouts": layouts}
    run["summary"] = summary(run)
    return run


def test_the_summary_takes_each_arms_median_per_layout_and_clients() -> None:
    run = fake_run()
    s = {(r["shards"], r["arm"], r["clients"]): r for r in run["summary"]}
    assert len(s) == 2 * 4 * 2
    for key, ms in CPU.items():
        assert s[key]["shard_cpu_ms_per_query"] == pytest.approx(ms)
        assert s[key]["qps"] == QPS[key]
        assert s[key]["blocks"] == 2
    # a median: one block's outlier does not move it with three blocks
    run["layouts"][1]["blocks"].append(copy.deepcopy(run["layouts"][1]["blocks"][0]))
    run["layouts"][1]["blocks"][-1]["rows"][0]["server_cpu_s"] = 100.0
    s2 = {(r["shards"], r["arm"], r["clients"]): r for r in summary(run)}
    assert s2[(4, "free", 1)]["shard_cpu_ms_per_query"] == pytest.approx(5.6)
    assert s2[(4, "free", 1)]["blocks"] == 3


def test_the_ratios_compare_layouts_arms_and_in_process_orders() -> None:
    q = ratios(fake_run())
    assert q["split"]["free_1"] == pytest.approx(5.6 / 3.5)
    assert q["split"]["one_8"] == pytest.approx(4.9 / 3.4)
    assert q["over_free"]["core_4_8"]["shard_cpu_ms_per_query"] == pytest.approx(5.0 / 5.4)
    assert q["over_free"]["core_4_8"]["qps"] == pytest.approx(600 / 800)
    assert q["over_free"]["free_1_1"]["qps"] == 1
    assert q["in_process"][4]["by_query_over_by_shard"] == pytest.approx(4.6 / 3.7)
    assert q["in_process_split"]["by_query"] == pytest.approx(4.6 / 3.55)
    assert q["in_process_split"]["by_shard"] == pytest.approx(3.7 / 3.5)
    assert q["in_process_split"]["steps"] == pytest.approx(106 / 80)


def test_the_claims_hold_on_a_run_built_to_hold_them() -> None:
    claims = score(fake_run())
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]
    v = claim_values(fake_run())
    assert v["free_over_core_4_8_qps"] == pytest.approx(800 / 600)
    assert v["ip_noise_1"] == pytest.approx(abs(3.55 / 3.5 - 1))
    assert v["ip_locality"] == pytest.approx((4.6 / 3.7) / (3.55 / 3.5))


@pytest.mark.parametrize(
    "cid,key,value",
    [
        ("split_free_1", (4, "free", 1), 4.8),
        ("split_one_1", (4, "one", 1), 4.0),
        ("one_4_1", (4, "one", 1), 4.6),
        ("core_4_8", (4, "core", 8), 4.8),
    ],
)
def test_a_cpu_claim_misses_when_its_value_crosses_the_bound(cid, key, value) -> None:
    cpu = {**CPU, key: value}
    held = {c["id"]: c["held"] for c in score(fake_run(cpu=cpu))}
    assert not held[cid]


def test_the_qps_and_in_process_claims_miss_across_their_bounds() -> None:
    held = {c["id"]: c["held"] for c in score(fake_run(qps={**QPS, (4, "t1", 8): 700.0}))}
    assert not held["t1_4_8_qps"]
    held = {c["id"]: c["held"] for c in score(fake_run(qps={**QPS, (1, "t1", 8): 500.0}))}
    assert not held["t1_1_8_qps"]
    held = {c["id"]: c["held"] for c in score(fake_run(qps={**QPS, (4, "core", 8): 750.0}))}
    assert not held["free_over_core_4_8_qps"]
    ip = {1: (3.5, 3.8, 80_000), 4: (3.9, 4.0, 90_000)}
    held = {c["id"]: c["held"] for c in score(fake_run(ip=ip))}
    assert not held["ip_by_query_split"] and not held["ip_by_shard_split"]
    assert not held["ip_steps_split"] and not held["ip_noise_1"] and not held["ip_locality"]


def test_the_checks_count_every_fault() -> None:
    run = fake_run()
    b = run["layouts"][1]["blocks"][3]
    b["check"][0]["same_up_to_ties"] = 199
    b["check"][0]["not_answered_200"] = 1
    b["warm"][0]["not_200"] = 2
    assert claim_values(run)["exact"] == 4
    run = fake_run()
    b = run["layouts"][0]["blocks"][5]
    b["rows"][0]["errors"] = 1
    b["rows"][0]["paths"]["two_phase"] = 2
    b["rows"][1]["paths"]["stale"] = 3
    b["rows"][1]["paths"]["stats_fetches"] = 4
    assert claim_values(run)["clean"] == 10
    run = fake_run()
    run["layouts"][1]["blocks"][0]["allowed_cpus"][2] = "0-3"
    run["layouts"][0]["blocks"][7]["search_threads"] = [1]
    assert claim_values(run)["placed"] == 2


RESULTS = Path(__file__).resolve().parents[1] / "results"


def basis_numbers() -> dict[str, float]:
    """The prediction's basis, rebuilt from committed files: PR 120's NQ run
    of ``bench/shard_prof.py`` (``shard_prof_nq.json``: its setup is this
    harness's ``free`` arm with the coordinator on the shards' vCPUs) and
    this harness's SciFact smoke run (``shard_place_smoke.json``)."""
    run = json.loads((RESULTS / "shard_prof_nq.json").read_text())
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    ip = {lay["shards"]: lay["in_process"] for lay in run["layouts"]}
    q = {(n, c): n * s[(n, c)]["shard_ms_per_request"] for n, c in s}
    smoke = json.loads((RESULTS / "shard_place_smoke.json").read_text())
    sv = claim_values(smoke)
    return {
        "q_1_1": q[(1, 1)],
        "q_1_8": q[(1, 8)],
        "q_4_1": q[(4, 1)],
        "q_4_8": q[(4, 8)],
        "split_1": q[(4, 1)] / q[(1, 1)],
        "split_8": q[(4, 8)] / q[(1, 8)],
        "load_1": q[(1, 8)] / q[(1, 1)],
        "qps_1_8": s[(1, 8)]["qps"],
        "qps_4_8": s[(4, 8)]["qps"],
        "mig_4_1": s[(4, 1)]["per_request"]["cpu-migrations"],
        "mig_4_8": s[(4, 8)]["per_request"]["cpu-migrations"],
        "ip_1": ip[1]["summed"]["cpu_ms_per_query"],
        "ip_4": ip[4]["summed"]["cpu_ms_per_query"],
        "ip_split": ip[4]["summed"]["cpu_ms_per_query"] / ip[1]["summed"]["cpu_ms_per_query"],
        "steps_1": ip[1]["summed"]["steps_per_query"],
        "steps_4": ip[4]["summed"]["steps_per_query"],
        "steps_split": ip[4]["summed"]["steps_per_query"] / ip[1]["summed"]["steps_per_query"],
        "ns_step_1": 1e6 * ip[1]["summed"]["cpu_ms_per_query"] / ip[1]["summed"]["steps_per_query"],
        "ns_step_4": 1e6 * ip[4]["summed"]["cpu_ms_per_query"] / ip[4]["summed"]["steps_per_query"],
        "stage_spread": ip[1]["summed"]["cpu_ms_per_query"] / ip[1]["own"]["cpu_ms_per_query"],
        "smoke_exact": sv["exact"],
        "smoke_clean": sv["clean"],
        "smoke_placed": sv["placed"],
        "smoke_noise": sv["ip_noise_1"],
        "smoke_t1_4_8": sv["t1_4_8_qps"],
    }


def test_the_prediction_states_the_claims_and_the_basis_it_was_built_from() -> None:
    p = json.loads((RESULTS / "shard_place_nq_prediction.json").read_text())
    assert [(c["id"], c["op"], c["bound"]) for c in p["claims"]] == [
        (c, op, b) for c, _, op, b in CLAIMS
    ]
    assert all(0 < c["p"] < 1 for c in p["claims"])
    v = basis_numbers()
    text = " ".join(p["basis"])
    for frag in (
        f"shard CPU per query {v['q_1_1']:.3f} and {v['q_1_8']:.3f} ms at 1 shard",
        f"{v['q_4_1']:.3f} and {v['q_4_8']:.3f} ms at 4 shards",
        f"the split cost {v['split_1']:.2f} with one client and {v['split_8']:.2f} with eight",
        f"{v['qps_1_8']:.0f} at 1 shard and {v['qps_4_8']:.0f} at 4",
        f"{v['mig_4_1']:.2f} CPU migrations a shard request at 4 shards with one client and "
        f"{v['mig_4_8']:.2f} with eight",
        f"{v['ip_1']:.3f} ms a query at 1 shard and {v['ip_4']:.3f} summed over 4 "
        f"(split {v['ip_split']:.3f})",
        f"{v['steps_1']:,.0f} and {v['steps_4']:,.0f} MaxScore steps "
        f"(split {v['steps_split']:.2f})",
        f"{v['ns_step_1']:.1f} ns a step at 1 shard against {v['ns_step_4']:.1f} at 4",
        f"differed by {v['stage_spread'] - 1:.3f}",
        f"a query cost {v['load_1']:.2f} times its one-client cost",
        f"{v['smoke_exact']} faults in the top-k checks, {v['smoke_clean']} in the timed rows, and "
        f"{v['smoke_placed']} shard processes off",
    ):
        assert frag in text, frag
    assert v["smoke_exact"] == v["smoke_clean"] == v["smoke_placed"] == 0
    assert "--arms free=0-2:3 t1=0-2:1 core=0,2:3 one=0:3" in p["command"]
    assert "50112347111" in " ".join(p["limits"]) and "50116057497" in " ".join(p["limits"])


def block_spreads(run: dict) -> dict[tuple[int, str, int], float]:
    """Per layout, arm and client count: the larger of the arm's block values
    of shard CPU per query over the smaller."""
    from search_engine.bench.shard_rs import shard_values

    out = {}
    for lay in run["layouts"]:
        for arm in run["arms"]:
            for c in run["clients"]:
                v = [
                    shard_values(next(r for r in b["rows"] if r["concurrency"] == c))[
                        "shard_cpu_ms_per_query"
                    ]
                    for b in lay["blocks"]
                    if b["arm"] == arm["name"]
                ]
                out[(lay["shards"], arm["name"], c)] = max(v) / min(v)
    return out


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """Every number the outcome's prose states, rebuilt from the outcome and
    the run file, by name."""
    v = {c["id"]: c["value"] for c in o["claims"]}
    q = o["ratios"]
    sp, of = q["split"], q["over_free"]
    s = {(r["shards"], r["arm"], r["clients"]): r for r in o["summary"]}
    checks = [c for lay in run["layouts"] for b in lay["blocks"] for c in b["check"]]
    ident = sorted({c["identical_top_k"] for c in checks})
    passes = {lay["shards"]: lay["in_process"]["passes"] for lay in run["layouts"]}
    p1 = [p["cpu_ms_per_query"] for p in passes[1]]
    p4 = {o: [p["cpu_ms_per_query"] for p in passes[4] if p["order"] == o] for o in ORDERS}
    spread = block_spreads(run)
    worst = max(spread, key=spread.get)
    ip4 = q["in_process"]["4"]  # JSON keys are strings
    f1 = s[(1, "free", 1)]["shard_cpu_ms_per_query"]
    return {
        "held": f"{o['held']} of {o['of']} claims held",
        "where": f"{o['cpu']}, 4 vCPUs on 2 cores), {o['extension_build']} build",
        "load": f"load average of {run['machine']['loadavg_at_start'][0]:.1f}",
        "slower": f"{f1:.2f} ms a query at 1 shard and one client",
        "exact": f"all {checks[0]['queries']} checked queries like one process up to tie order "
        f"({ident[0]} or {ident[-1]} in the identical order)",
        "warm": f"warmed all {run['queries']:,} queries",
        "drift_ip": f"from {p1[0]:.2f} to {max(p1):.2f} ms",
        "drift_blocks": f"up to {spread[worst]:.2f} times apart ({worst[1]}, {worst[0]} shards, "
        f"{worst[2]} clients)",
        "one_tight": f"within {spread[(4, 'one', 1)] - 1:.1%} of each other at 4 shards "
        "and one client",
        "split_free": f"{sp['free_1']:.2f} with one client and {sp['free_8']:.2f} with eight",
        "split_one": f"{sp['one_1']:.2f} and {sp['one_8']:.2f}",
        "steps": f"{v['ip_steps_split']:.2f} times the MaxScore steps",
        "ip_bq": f"{v['ip_by_query_split']:.2f} by query and {v['ip_by_shard_split']:.2f} by shard",
        "ip4": f"by shard {p4['by_shard'][0]:.2f} and {p4['by_shard'][1]:.2f} ms, by query "
        f"{p4['by_query'][0]:.2f} and {p4['by_query'][1]:.2f}",
        "ip4_ratio": f"{ip4['by_query_over_by_shard']:.2f} times",
        "core": f"{of['core_4_1']['shard_cpu_ms_per_query']:.3f} and "
        f"{of['core_4_8']['shard_cpu_ms_per_query']:.3f} of free's shard CPU per query",
        "core_qps": f"{of['core_4_8']['qps']:.2f} of its q/s",
        "one": f"{v['one_4_1']:.3f} of free's",
        "one_qps": f"{of['one_4_1']['qps']:.2f} and {of['one_4_8']['qps']:.2f} of free's q/s",
        "t1": f"{of['t1_4_8']['qps']:.2f} of free's q/s at 4 shards and {of['t1_1_8']['qps']:.2f} "
        "at 1 shard",
        "free_qps": f"{s[(1, 'free', 8)]['qps']:.0f} q/s at 1 shard and "
        f"{s[(4, 'free', 8)]['qps']:.0f} at 4",
        "load_1": f"{s[(1, 'free', 8)]['shard_cpu_ms_per_query'] / f1:.2f} times "
        "its one-client cost",
        "noise": f"{v['ip_noise_1']:.3f}",
        "locality": f"{v['ip_locality']:.3f}",
        "free_over_core": f"{v['free_over_core_4_8_qps']:.2f}",
    }


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "shard_place_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "shard_place_nq.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for name, f in outcome_fragments(o, run).items():
        assert f in prose, (name, f)
    v = {c["id"]: c["value"] for c in o["claims"]}
    b = basis_numbers()
    assert f"against {b['q_1_1']:.2f} in the basis" in prose
    assert f"cost {b['load_1']:.2f} times one" in prose
    assert f"{v['ip_by_shard_split']:.3f} against at most 1.10; {b['ip_split']:.3f} on the" in prose
    assert f"{v['core_4_8']:.3f} against at least 0.90" in prose
    spread = block_spreads(run)
    assert f"differ by up to {max(spread.values()):.2f} times" in prose
    assert f"near its {v['ip_steps_split']:.2f} times the MaxScore steps" in prose
    # the loose numbers: about 1.4 times; differences of a fifth or less sit in the drift
    assert "still costs about 1.4 times" in prose
    sp = o["ratios"]["split"]
    assert 1.35 <= sp["one_1"] < 1.45 and 1.35 <= sp["one_8"] < 1.45
    assert "of a fifth or less" in prose
    # the 4-shard passes of the same order agree within 3%
    assert "same-order 4-shard passes agreed within 3%" in prose
    p4 = {}
    for p in next(lay for lay in run["layouts"] if lay["shards"] == 4)["in_process"]["passes"]:
        p4.setdefault(p["order"], []).append(p["cpu_ms_per_query"])
    for xs in p4.values():
        assert max(xs) / min(xs) < 1.03
    assert max(p4["by_shard"]) < min(p4["by_query"])
    assert max(spread.values()) > 1.2
    assert o["extension_build"] == "release" and o["held"] == 12
    assert o["missed"] == ["core_4_8", "ip_by_shard_split", "ip_noise_1", "ip_locality"]
    events = " ".join(o["order_of_events"])
    for run_id in ("50118295576", "50112347111", "50116057497"):
        assert run_id in events, run_id
    assert "12,080" in events and o["cpu"] in events


def test_the_committed_summary_is_rebuilt_from_its_blocks() -> None:
    """``outcome`` copies the run's summary: rebuild it from the raw rows."""
    run = json.loads((RESULTS / "shard_place_nq.json").read_text())
    assert summary(run) == run["summary"]


def rescore(tmp_path: Path) -> dict:
    """Run ``shard_place outcome`` as a script over the files in ``tmp_path``
    and read what it wrote."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.shard_place",
            "outcome",
            "shard_place_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "12 of 16 held" in done.stdout
    return json.loads((tmp_path / "shard_place_nq_outcome.json").read_text())


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "shard_place_nq_outcome.json").read_text())
    shutil.copy(RESULTS / "shard_place_nq.json", tmp_path)
    assert rescore(tmp_path) == {k: v for k, v in committed.items() if k not in PROSE}
    shutil.copy(RESULTS / "shard_place_nq_outcome.json", tmp_path)
    assert rescore(tmp_path) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "shard_place_nq_outcome.json").read_text()
    assert written == (RESULTS / "shard_place_nq_outcome.json").read_text()


def test_the_noise_claim_counts_a_drop_as_noise_too() -> None:
    # by query 7% below by shard at 1 shard is as far from 1 as 7% above
    run = fake_run(ip={1: (3.5, 3.5 * 0.93, 80_000), 4: (3.7, 4.6, 106_000)})
    v = claim_values(run)
    assert v["ip_noise_1"] == pytest.approx(0.07)
    held = {c["id"]: c["held"] for c in score(run)}
    assert not held["ip_noise_1"]


def test_a_value_exactly_at_its_bound_holds(monkeypatch) -> None:
    """The prediction says "at least" and "at most": a value on the bound
    holds for every comparison."""
    import search_engine.bench.shard_place as sp

    monkeypatch.setattr(sp, "claim_values", lambda run: {c[0]: c[3] for c in CLAIMS})
    claims = sp.score({})
    assert {c["op"] for c in claims} == {"eq", "ge", "le"}
    assert all(c["held"] for c in claims)
