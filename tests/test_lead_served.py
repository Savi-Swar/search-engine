"""bench/lead_served.py: the summary and the claims, on a made-up run."""

import copy

import pytest

from search_engine.bench import lead_served as ls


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
