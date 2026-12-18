"""bench/lead_served.py: the summary and the claims, on a made-up run."""

import copy
import json
import statistics as st

import pytest

from search_engine.bench import lead_served as ls
from search_engine.bench import loadgen


def fake_row(arm: str, clients: int, shards: int, rank: int) -> dict:
    """One row: arm two at 0.85 of one's shard CPU, 1.15 times its q/s at 8
    clients, 1.4 times its p50 and 1.3 its p99 at 1 client; an arm's blocks
    (``rank`` 0 to 3 within it) differ by 1% a step in q/s."""
    two = arm == "two"
    qps = (400.0 if clients == 8 else 300.0) / shards * 4
    qps *= (1.15 if clients == 8 else 1 / 1.4) if two else 1.0
    qps *= 1 + 0.01 * rank
    wall = 23.0
    handled = int(qps * wall)
    shard_ms = 6.0 * (0.85 if two else 1.0)
    coord_s = 0.3e-3 * handled
    server_s = shard_ms * 1e-3 * handled + coord_s
    p50 = 2.5 * (1.4 if two and clients == 1 else 1.0)
    p99 = 9.0 * (1.3 if two and clients == 1 else 1.0)
    led = handled if two else 0
    return {
        "concurrency": clients,
        "qps": qps,
        "external_latency_ms": {"p50": p50, "p99": p99},
        "server_cpu_s": server_s,
        "server_cpu_cores": server_s / wall,
        "coordinator_cpu_s": coord_s,
        "coordinator_cpu_s_each": [coord_s],
        "paths": {"one_trip": handled, "two_phase": 0, "stale": 0, "stats_fetches": 0},
        "paths_each": [
            {
                "one_trip": handled,
                "two_phase": 0,
                "stale": 0,
                "stats_fetches": 0,
                "lead": led,
                "floored": led,
            }
        ],
    }


def fake_run() -> dict:
    layouts = []
    for s in (4, 8):
        blocks = []
        for order, arm in enumerate(ls.ORDER):
            blocks.append(
                {
                    "arm": arm,
                    "order": order,
                    "lead": arm == "two",
                    "other_lead": arm != "two",
                    "programs": ["se-shard"] * s,
                    "coordinator_program": "se-coordinator",
                    "warm": [{"queries": 50, "not_200": 0}],
                    "check": [
                        {
                            "queries": 50,
                            "identical_top_k": 50,
                            "same_up_to_ties": 50,
                            "not_answered_200": 0,
                        }
                    ],
                    "against_other": {"queries": 50, "differ": 0, "not_answered_200": 0},
                    "rows": [fake_row(arm, c, s, ls.ORDER[:order].count(arm)) for c in (1, 8)],
                }
            )
        layouts.append({"shards": s, "blocks": blocks})
    run = {"layouts": layouts, "closed_loop": {"clients": [1, 8]}}
    run["summary"] = ls.summary(run)
    return run


def test_the_order_balances_the_arms_in_each_half() -> None:
    assert len(ls.ORDER) == 8
    for half in (ls.ORDER[:4], ls.ORDER[4:]):
        assert sorted(half) == ["one", "one", "two", "two"]
    # each arm's mean position is the same, so a linear drift cancels
    pos = {a: [i for i, x in enumerate(ls.ORDER) if x == a] for a in ls.ARMS}
    assert sum(pos["one"]) == sum(pos["two"])
    assert ls.ARMS == {"one": "0", "two": "1"}


def test_the_summary_takes_each_arms_median_and_two_over_one() -> None:
    run = fake_run()
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    assert sorted(s) == [(4, 1), (4, 8), (8, 1), (8, 8)]
    for (_, c), r in s.items():
        assert r["one"]["blocks"] == r["two"]["blocks"] == 4
        t = r["two_over_one"]
        assert t["shard_cpu_ms_per_query"] == pytest.approx(0.85)
        assert t["coordinator_cpu_ms_per_query"] == pytest.approx(1.0)
        assert t["qps"] == pytest.approx(1.15 if c == 8 else 1 / 1.4)
        assert t["p50"] == pytest.approx(1.4 if c == 1 else 1.0)
        assert t["p99"] == pytest.approx(1.3 if c == 1 else 1.0)
        # each arm's four blocks are 0 to 3 percent apart in q/s
        assert r["one"]["qps_spread"] == pytest.approx(0.03)
        assert r["two"]["qps_spread"] == pytest.approx(0.03)
        assert r["one"]["shard_cpu_ms_per_query"] == pytest.approx(6.0)


def test_the_claims_hold_on_the_made_up_run_and_count_every_fault() -> None:
    run = fake_run()
    v = ls.claim_values(run)
    assert v["cpu_4"] == pytest.approx(0.85) and v["qps_8"] == pytest.approx(1.15)
    assert v["p50_4_low"] == v["p50_4_high"] == pytest.approx(1.4)
    assert v["p99_4_high"] == pytest.approx(1.3)
    assert v["qps_4_resolved"] == pytest.approx(0.15 - 0.03)
    assert all(c["held"] for c in ls.score(run))
    assert {c[0] for c in ls.CLAIMS} == set(v)
    assert {c[2] for c in ls.CLAIMS} == {"eq", "ge", "le"}

    def faulty(edit) -> dict:
        bad = copy.deepcopy(run)
        edit(bad["layouts"][1]["blocks"][5])
        return ls.claim_values(bad)

    def held(values: dict, cid: str) -> bool:
        op, bound = next((c[2], c[3]) for c in ls.CLAIMS if c[0] == cid)
        x = values[cid]
        return {"eq": x == bound, "ge": x >= bound, "le": x <= bound}[op]

    edits = {
        "exact": [
            lambda b: b["check"][0].update(same_up_to_ties=49),
            lambda b: b["check"][0].update(not_answered_200=1),
            lambda b: b["warm"][0].update(not_200=2),
        ],
        "arms_agree": [
            lambda b: b["against_other"].update(differ=1),
            lambda b: b["against_other"].update(not_answered_200=1),
        ],
        "paths_pure": [
            lambda b: b["rows"][1]["paths"].update(two_phase=1),
            lambda b: b["rows"][0]["paths"].update(stale=1),
            lambda b: b["rows"][1]["paths"].update(stats_fetches=3),
        ],
        "lead_pure": [
            lambda b: b["rows"][0]["paths_each"][0].update(lead=1),
        ],
        "programs": [
            lambda b: b.update(lead=True),
            lambda b: b.update(other_lead=False),
            lambda b: b["programs"].__setitem__(3, "python3"),
            lambda b: b["programs"].__setitem__(0, None),
            lambda b: b.update(coordinator_program="python"),
        ],
    }
    # block 5 of the 8-shard layout is arm one
    assert run["layouts"][1]["blocks"][5]["arm"] == "one"
    for cid, fs in edits.items():
        for f in fs:
            values = faulty(f)
            assert not held(values, cid), cid
            assert all(held(values, o) for o in edits if o != cid), cid
    # in a block of arm two, a row with a query outside the two rounds
    bad = copy.deepcopy(run)
    two = bad["layouts"][0]["blocks"][1]
    assert two["arm"] == "two"
    two["rows"][1]["paths_each"][0]["lead"] -= 1
    assert ls.claim_values(bad)["lead_pure"] == 1


def test_a_value_exactly_at_its_bound_holds(monkeypatch) -> None:
    monkeypatch.setattr(ls, "claim_values", lambda run: {c[0]: c[3] for c in ls.CLAIMS})
    assert all(c["held"] for c in ls.score({}))


# The prediction's basis (results/lead_served_nq_prediction.json), rebuilt
# from the committed files it names.
RESULTS = loadgen.REPO / "results"


def basis_numbers() -> dict:
    lead = json.loads((RESULTS / "shard_lead_nq.json").read_text())
    ip = {}
    for lay in lead["layouts"]:
        if lay.get("blocks"):
            ip[lay["shards"]] = {
                a: st.median(b["cpu_ms_per_query"][a] for b in lay["blocks"])
                for a in ("indep", "lead")
            }
    prof = {
        c["id"]: c["value"]
        for c in json.loads((RESULTS / "shard_prof_nq_outcome.json").read_text())["claims"]
    }
    rs = {
        (r["shards"], r["clients"]): r["rs"]
        for r in json.loads((RESULTS / "shard_rs_nq.json").read_text())["summary"]
    }
    sm = {
        (r["shards"], r["clients"]): r
        for r in json.loads((RESULTS / "lead_served_smoke.json").read_text())["summary"]
    }
    return {
        "inproc_cpu_ratio_4": ip[4]["lead"] / ip[4]["indep"],
        "inproc_cpu_ratio_8": ip[8]["lead"] / ip[8]["indep"],
        "inproc_indep_ms_8": ip[8]["indep"],
        "search_share_4": prof["search_share_4"],
        "outside_ms_per_request_4": prof["outside_4"],
        "served_slowdown_4_8": prof["slowdown_4_8"],
        "rs_shard_cpu_ms_4_8": rs[(4, 8)]["shard_cpu_ms_per_query"],
        "rs_coord_cpu_ms_4_8": rs[(4, 8)]["coordinator_cpu_ms_per_query"],
        "rs_server_vcpus_4_8": rs[(4, 8)]["server_vcpus"],
        "rs_p50_4_1": rs[(4, 1)]["p50"],
        "smoke_cpu_4_8": sm[(4, 8)]["two_over_one"]["shard_cpu_ms_per_query"],
        "smoke_qps_4_8": sm[(4, 8)]["two_over_one"]["qps"],
        "smoke_server_vcpus_4_8": sm[(4, 8)]["one"]["server_vcpus"],
        "smoke_coord_ratio_4_8": sm[(4, 8)]["two_over_one"]["coordinator_cpu_ms_per_query"],
        "smoke_p50_4_1": sm[(4, 1)]["two_over_one"]["p50"],
        "smoke_p50_8_1": sm[(8, 1)]["two_over_one"]["p50"],
        "smoke_p99_4_1": sm[(4, 1)]["two_over_one"]["p99"],
        "smoke_qps_spread_max": max(r[a]["qps_spread"] for r in sm.values() for a in ls.ARMS),
    }


def model(b: dict) -> dict:
    cpu4 = b["search_share_4"] * b["inproc_cpu_ratio_4"] + (1 - b["search_share_4"])
    shard8 = b["served_slowdown_4_8"] * b["inproc_indep_ms_8"] + 8 * b["outside_ms_per_request_4"]
    share8 = b["served_slowdown_4_8"] * b["inproc_indep_ms_8"] / shard8
    cpu8 = share8 * b["inproc_cpu_ratio_8"] + (1 - share8)
    one4 = b["rs_shard_cpu_ms_4_8"] + b["rs_coord_cpu_ms_4_8"]
    qps4 = one4 / (cpu4 * b["rs_shard_cpu_ms_4_8"] + b["rs_coord_cpu_ms_4_8"])
    coord8 = 2 * b["rs_coord_cpu_ms_4_8"]
    qps8 = (shard8 + coord8) / (cpu8 * shard8 + coord8)
    return {
        "cpu_4": cpu4,
        "cpu_8": cpu8,
        "share_8": share8,
        "shard_ms_8": shard8,
        "qps_4": qps4,
        "qps_8": qps8,
    }


def test_the_prediction_basis_rebuilds_from_the_committed_runs() -> None:
    pred = json.loads((RESULTS / "lead_served_nq_prediction.json").read_text())
    b = basis_numbers()
    assert pred["basis_numbers"] == {k: round(v, 3) for k, v in b.items()}
    assert pred["model"] == {k: round(v, 3) for k, v in model(b).items()}
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in ls.CLAIMS
    ]
    # every number the basis prose quotes is one of them, as written
    for key in ("inproc_cpu_ratio_4", "search_share_4", "rs_server_vcpus_4_8", "smoke_p50_4_1"):
        assert str(pred["basis_numbers"][key]) in pred["basis"], key
    for key in ("cpu_4", "cpu_8", "qps_4", "qps_8"):
        assert str(pred["model"][key]) in pred["basis"], key
    smoke = json.loads((RESULTS / "lead_served_smoke.json").read_text())
    assert all(c["held"] for c in ls.score(smoke) if c["op"] == "eq")


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """The outcome prose's numbers, each rebuilt from the run and the outcome."""
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}

    def a(n: int, c: int, arm: str, k: str) -> float:
        return s[(n, c)][arm][k]

    def t(n: int, c: int, k: str) -> float:
        return s[(n, c)]["two_over_one"][k]

    blocks = sum(len(lay["blocks"]) for lay in run["layouts"])
    spread = max(s[k][arm]["qps_spread"] for k in s for arm in ls.ARMS)
    cpu = "shard_cpu_ms_per_query"
    coord = "coordinator_cpu_ms_per_query"
    return {
        "exact": f"in all {blocks} blocks the coordinator answered its {run['check']} check "
        "queries",
        "cpu": f"two rounds took {t(4, 8, cpu):.3f} of the shard CPU per query at 4 shards "
        f"and {t(8, 8, cpu):.3f} at 8",
        "qps": f"served {t(4, 8, 'qps'):.2f} and {t(8, 8, 'qps'):.2f} times the q/s "
        f"({a(4, 8, 'one', 'qps'):.0f} to {a(4, 8, 'two', 'qps'):.0f} and "
        f"{a(8, 8, 'one', 'qps'):.0f} to {a(8, 8, 'two', 'qps'):.0f})",
        "spread": f"within {spread:.1%} of each other in q/s",
        "p50": f"p50 {t(4, 1, 'p50'):.2f} times at 4 shards ({a(4, 1, 'one', 'p50'):.2f} to "
        f"{a(4, 1, 'two', 'p50'):.2f} ms) and {t(8, 1, 'p50'):.2f} at 8, p99 "
        f"{t(4, 1, 'p99'):.2f} and {t(8, 1, 'p99'):.2f}",
        "coord": f"rose {t(4, 8, coord) - 1:.1%} at 4 shards and 8 clients, from "
        f"{a(4, 8, 'one', coord):.3f} to {a(4, 8, 'two', coord):.3f} ms",
        "measured": f"measured {t(4, 8, cpu):.3f}, {t(8, 8, cpu):.3f}, {t(4, 8, 'qps'):.2f} "
        f"and {t(8, 8, 'qps'):.2f}",
        "p50_measured": f"and measured {t(4, 1, 'p50'):.2f} and {t(8, 1, 'p50'):.2f}",
        "offload": "Offload 50355733142 at the same SHA",
        "failed": "Offload 50353771751 and 50354740486",
    }


def test_the_outcome_s_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "lead_served_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "lead_served_nq.json").read_text())
    pred = json.loads((RESULTS / "lead_served_nq_prediction.json").read_text())
    prose = " ".join(o[k] for k in ls.PROSE)
    for key, frag in outcome_fragments(o, run).items():
        assert frag in prose, key
    assert (o["held"], o["of"], o["missed"]) == (14, 14, [])
    assert run["machine"]["extension_build"] == "release" and run["where"].startswith("GitHub")
    assert "1,500 s" in o["runs"] and run["machine"]["cpu"] in o["runs"]
    assert run["machine"]["cpu"] in o["limits"]
    # a range over every block's 8-client row, not over the arms' medians
    busy = [
        row["server_cpu_cores"]
        for lay in run["layouts"]
        for b in lay["blocks"]
        for row in b["rows"]
        if row["concurrency"] == 8
    ]
    assert len(busy) == 16
    assert f"({min(busy):.2f} to {max(busy):.2f} of 3 server vCPUs busy in every block)" in prose
    # what I expected, as the prediction wrote it
    m = pred["model"]
    for x in ("cpu_4", "cpu_8", "qps_4", "qps_8"):
        assert str(m[x]) in pred["basis"], x
    assert (
        f"({m['cpu_4']:.3f} and {m['cpu_8']:.3f} of the shard CPU, {m['qps_4']:.2f} and "
        f"{m['qps_8']:.2f} times the q/s;" in o["against_my_expectations"]
    )
    assert "p50 near 1.45 times at 4 shards and 1.25 at 8" in pred["basis"]
    assert "p50 near 1.45 times at 4 shards and 1.25 at 8" in o["against_my_expectations"]


def test_the_outcome_command_rescores_the_committed_run(tmp_path) -> None:
    import shutil
    import subprocess
    import sys

    for name in ("lead_served_nq.json", "lead_served_nq_outcome.json"):
        shutil.copy(RESULTS / name, tmp_path / name)
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.lead_served",
            "outcome",
            "lead_served_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "14 of 14 held" in out.stdout
    assert json.loads((tmp_path / "lead_served_nq_outcome.json").read_text()) == json.loads(
        (RESULTS / "lead_served_nq_outcome.json").read_text()
    )


def test_the_stored_summaries_are_the_medians_of_the_committed_blocks() -> None:
    """``summary`` recomputed from the blocks equals what the run and the
    outcome store; with four blocks an arm, a mean would differ."""
    for name in ("lead_served_nq", "lead_served_smoke"):
        run = json.loads((RESULTS / f"{name}.json").read_text())
        assert ls.summary(run) == run["summary"], name
    o = json.loads((RESULTS / "lead_served_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "lead_served_nq.json").read_text())
    assert o["summary"] == run["summary"]
    # the 4-shard, 8-client q/s of arm one is a median that is not the mean
    q = [
        next(r for r in b["rows"] if r["concurrency"] == 8)["qps"]
        for b in run["layouts"][0]["blocks"]
        if b["arm"] == "one"
    ]
    assert len(q) == 4 and st.median(q) != pytest.approx(st.mean(q), rel=1e-9)


def test_an_arm_s_median_is_not_its_mean_on_uneven_blocks() -> None:
    run = fake_run()
    for b in run["layouts"][0]["blocks"]:
        if b["arm"] == "one":
            # one block far off the others: the median ignores it, a mean would not
            r8 = next(r for r in b["rows"] if r["concurrency"] == 8)
            if b["order"] == 0:
                r8["qps"] *= 2
    s = {(r["shards"], r["clients"]): r for r in ls.summary(run)}
    # blocks 800, 404, 408 and 412 q/s: the median is 410, the mean 506
    one = s[(4, 8)]["one"]["qps"]
    assert one == pytest.approx(410.0)
