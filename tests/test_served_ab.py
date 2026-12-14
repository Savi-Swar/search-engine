"""The served A/B: block order, pairing, the serve switch, and one block end to end."""

import argparse
import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import InvertedIndex
from search_engine.bench import loadgen
from search_engine.bench.served_ab import (
    BASE,
    EVALUATOR,
    NEW,
    arm_blocks,
    block_order,
    decide,
    describe,
    l3_mib,
    rss_bytes,
    run_block,
    run_stats,
    score_claims,
    score_repeat,
    summarize,
)
from search_engine.live import LiveIndex
from search_engine.serve import Engine, create_app

RESULTS = Path(__file__).resolve().parents[1] / "results"

A, B = BASE, NEW


def test_block_order_lets_each_arm_lead_half_the_pairs() -> None:
    assert block_order(8) == [A, B, B, A, B, A, A, B]
    twelve = block_order(12)
    assert twelve[:8] == block_order(8) and twelve[8:] == [A, B, B, A]
    leaders = twelve[::2]
    assert leaders.count(A) == leaders.count(B) == 3
    assert all(set(twelve[i : i + 2]) == {A, B} for i in range(0, 12, 2))
    for bad in (0, 1, 7):
        with pytest.raises(ValueError, match="even"):
            block_order(bad)


def block(arm: str, cpu: dict[int, float | None], qps: dict[int, float]) -> dict:
    return {
        "arm": arm,
        "load": [{"concurrency": c, "server_cpu_ms_per_query": cpu[c], "qps": qps[c]} for c in cpu],
    }


def test_summarize_pairs_blocks_and_splits_by_leader() -> None:
    blocks = [
        block(A, {1: 4.0, 8: 5.0}, {1: 250, 8: 600}),
        block(B, {1: 3.6, 8: 4.0}, {1: 275, 8: 750}),
        block(B, {1: 3.8, 8: 4.4}, {1: 260, 8: 660}),
        block(A, {1: 4.0, 8: 5.5}, {1: 250, 8: 600}),
    ]
    s = summarize(blocks, [1, 8])
    c8 = s["c8"]
    assert [p["first"] for p in c8["pairs"]] == [A, B]
    assert [p["cpu_ratio"] for p in c8["pairs"]] == [pytest.approx(0.8), pytest.approx(0.8)]
    assert [p["qps_ratio"] for p in c8["pairs"]] == [pytest.approx(1.25), pytest.approx(1.1)]
    assert c8["by_first_arm"][A] == {
        "pairs": 1,
        "cpu_ratio_mean": pytest.approx(0.8),
        "qps_ratio_mean": pytest.approx(1.25),
    }
    assert c8["by_first_arm"][B]["qps_ratio_mean"] == pytest.approx(1.1)
    assert (c8["cpu_ratio_min"], c8["cpu_ratio_max"]) == (pytest.approx(0.8), pytest.approx(0.8))
    # each arm's own blocks: plain MaxScore 5.0 and 5.5, the new arm 4.0 and 4.4
    assert c8["arm_spread"] == {A: pytest.approx(1.1), B: pytest.approx(1.1)}
    c1 = s["c1"]
    assert [p["cpu_ratio"] for p in c1["pairs"]] == [pytest.approx(0.9), pytest.approx(0.95)]
    assert c1["cpu_ratio_mean"] == pytest.approx(0.925)
    assert c1["by_first_arm"][B]["cpu_ratio_mean"] == pytest.approx(0.95)
    assert describe(s)[0] == (
        "c1: server CPU per query, new over plain: mean 0.925 (0.900 to 0.950); "
        "plain first 0.900, new first 0.950; QPS ratio mean 1.070"
    )


def test_summarize_keeps_rows_without_cpu_and_refuses_a_bad_pair() -> None:
    # off Linux the server's CPU is not counted: ratios are None, throughput stays
    blocks = [block(A, {8: None}, {8: 600}), block(B, {8: None}, {8: 660})]
    c8 = summarize(blocks, [8])["c8"]
    assert c8["pairs"][0]["cpu_ratio"] is None
    assert c8["pairs"][0]["qps_ratio"] == pytest.approx(1.1)
    assert c8["cpu_ratio_mean"] is None and c8["arm_spread"] == {A: None, B: None}
    assert c8["by_first_arm"][B] == {"pairs": 0, "cpu_ratio_mean": None, "qps_ratio_mean": None}
    assert describe({"c8": c8}) == [
        "c8: server CPU per query, new over plain: mean n/a (n/a to n/a); "
        "plain first n/a, new first n/a; QPS ratio mean 1.100"
    ]
    with pytest.raises(ValueError, match="not one of each arm"):
        summarize([block(A, {8: 5.0}, {8: 600}), block(A, {8: 5.0}, {8: 600})], [8])


def test_rss_counts_this_process_on_linux() -> None:
    got = rss_bytes([os.getpid()])
    if Path("/proc/self/status").exists():
        assert got is not None and got > 10 * 1024 * 1024
        assert rss_bytes([]) == 0
    else:
        assert got is None


def small_index(path: Path) -> list[str]:
    ix = InvertedIndex()
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    for i in range(400):
        ix.add(f"d{i}", " ".join(words[(i * j) % 8] for j in range(1, 4 + i % 9)))
    ix.build()
    ix.save(str(path))
    return ["alpha beta", "gamma", "delta epsilon zeta", "theta alpha eta"]


def test_serve_switches_are_off_by_default_and_change_no_hit(tmp_path: Path, monkeypatch) -> None:
    queries = small_index(tmp_path / "x.idx")
    monkeypatch.setenv("SE_LEXICAL_INDEX", str(tmp_path / "x.idx"))
    monkeypatch.delenv("SE_NORM_TABLE", raising=False)
    monkeypatch.delenv("SE_PREFETCH", raising=False)
    plain = Engine.from_env()
    assert (plain.lexical.norm_table, plain.lexical.prefetch) == (False, 0)
    with TestClient(create_app(plain)) as c:
        assert c.get("/health").json()["evaluator"] == EVALUATOR[BASE]
        want = [c.get("/search", params={"q": q, "k": 10}).json()["hits"] for q in queries]
    monkeypatch.setenv("SE_NORM_TABLE", "1")
    monkeypatch.setenv("SE_PREFETCH", "8")
    new = Engine.from_env()
    assert (new.lexical.norm_table, new.lexical.prefetch) == (True, 8)
    with TestClient(create_app(new)) as c:
        assert c.get("/health").json()["evaluator"] == EVALUATOR[NEW]
        got = [c.get("/search", params={"q": q, "k": 10}).json()["hits"] for q in queries]
    strip = lambda hits: [(h["doc_id"], h["score"]) for h in hits]  # noqa: E731
    assert [strip(h) for h in got] == [strip(h) for h in want]
    assert all(len(h) == 10 for h in want)
    assert new.lexical.norm_table_bytes == 4 * new.lexical.num_docs
    assert plain.lexical.norm_table_bytes == 0
    # the loaded index is a memory map shared between worker processes: nothing of it
    # is on the heap except the table, once the new arm has searched
    assert plain.lexical.is_mapped and plain.lexical.heap_bytes == 0
    assert new.lexical.is_mapped and new.lexical.heap_bytes == new.lexical.norm_table_bytes
    # each switch is read on its own, and an empty value is off
    monkeypatch.setenv("SE_NORM_TABLE", "")
    only_prefetch = Engine.from_env().lexical
    assert (only_prefetch.norm_table, only_prefetch.prefetch) == (False, 8)
    monkeypatch.setenv("SE_NORM_TABLE", "1")
    monkeypatch.setenv("SE_PREFETCH", "")
    only_table = Engine.from_env().lexical
    assert (only_table.norm_table, only_table.prefetch) == (True, 0)
    monkeypatch.setenv("SE_PREFETCH", "eight")
    with pytest.raises(ValueError):
        Engine.from_env()


def test_health_has_no_evaluator_without_a_static_index() -> None:
    with TestClient(create_app(Engine())) as c:
        assert c.get("/health").json()["evaluator"] is None


def test_the_switches_do_not_reach_a_live_index(tmp_path: Path, monkeypatch) -> None:
    """What the README says of the public demo: with SE_LIVE_INDEX set the two
    variables are not read, even with a static base under the live index."""
    queries = small_index(tmp_path / "x.idx")
    monkeypatch.delenv("SE_LEXICAL_INDEX", raising=False)
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path / "live"))
    monkeypatch.setenv("SE_LIVE_BASE", str(tmp_path / "x.idx"))
    monkeypatch.delenv("SE_CRAWL_INTERVAL", raising=False)
    monkeypatch.setenv("SE_NORM_TABLE", "1")
    # a value that would raise if it were read
    monkeypatch.setenv("SE_PREFETCH", "eight")
    engine = Engine.from_env()
    try:
        assert isinstance(engine.lexical, LiveIndex)
        with TestClient(create_app(engine)) as c:
            health = c.get("/health").json()
            assert health["evaluator"] is None and health["lexical_docs"] == 400
            assert len(c.get("/search", params={"q": queries[0], "k": 10}).json()["hits"]) == 10
    finally:
        engine.lexical.close()


built = pytest.mark.skipif(
    not loadgen.BINARY.is_file(), reason="se-loadgen not built (cargo build --release -p loadgen)"
)


@built
@pytest.mark.parametrize("arm", [BASE, NEW])
def test_a_block_serves_its_arm_and_measures_it(arm: str, tmp_path: Path, monkeypatch) -> None:
    queries = small_index(tmp_path / "x.idx")
    # the block sets both switches itself, whatever this process has
    monkeypatch.setenv("SE_NORM_TABLE", "1" if arm == BASE else "")
    monkeypatch.setenv("SE_PREFETCH", "8" if arm == BASE else "")
    args = argparse.Namespace(
        k=10, workers=1, clients=[1, 2], seconds=1.0, warmup=0.2, warm=0.2, check=3,
        server_cpus=None, client_cpus=None,
    )  # fmt: skip
    b = run_block(arm, 0, tmp_path / "x.idx", tmp_path, queries, args)
    assert b["arm"] == arm and b["evaluator"] == EVALUATOR[arm]
    assert [r["concurrency"] for r in b["load"]] == [1, 2]
    assert all(r["qps"] > 0 and r["errors"] == 0 for r in b["load"])
    assert len(b["hits"]) == 3 and all(len(h) == 10 for h in b["hits"])
    assert b["first_search_ms"] > 0 and b["ready_s"] >= 0
    if Path("/proc/self/stat").exists():
        assert all(r["server_cpu_ms_per_query"] > 0 for r in b["load"])
        assert b["server_rss_bytes"] > 0
    else:
        assert all(r["server_cpu_ms_per_query"] is None for r in b["load"])
        assert b["server_rss_bytes"] is None


def scored_payload(
    plain_first: list[float], new_first: list[float], l3: str = "32 MiB (1 instance)", **over
) -> dict:
    """A payload with one CPU ratio per pair at 32 clients (plain MaxScore at
    1 ms per query) and a flat 0.94 at 1 client."""
    blocks = []
    for i, r in enumerate(plain_first + new_first):
        pair = [
            block(BASE, {1: 1.0, 32: 1.0}, {1: 100.0, 32: 100.0}),
            block(NEW, {1: 0.94, 32: r}, {1: 100.0, 32: 100.0 / r}),
        ]
        blocks += pair if i < len(plain_first) else pair[::-1]
    for b in blocks:
        for row in b["load"]:
            row["errors"] = 0
    out = {
        "layouts": blocks,
        "summary": summarize(blocks, [1, 32]),
        "hits_identical": {"queries": 200, "blocks_compared": len(blocks) - 1, "differing": 0},
        "machine": {"lscpu": {"L3 cache": l3}},
    }
    out.update(over)
    return out


def held(payload: dict) -> dict[str, bool]:
    return {c["id"]: c["held"] for c in score_claims(payload)}


def test_l3_size_is_read_in_mib() -> None:
    assert l3_mib({"L3 cache": "32 MiB (1 instance)"}) == 32
    assert l3_mib({"L3 cache": "0.5 GiB (2 instances)"}) == 512
    assert l3_mib({"L3 cache": "512 KiB"}) == 0.5
    assert l3_mib({}) is None
    assert l3_mib({"L3 cache": "unknown"}) is None


def test_score_holds_every_claim_on_a_clear_gain() -> None:
    p = scored_payload([0.88, 0.90, 0.89], [0.89, 0.90, 0.88])
    claims = score_claims(p)
    assert [c["id"] for c in claims] == [
        "identical",
        "cpu_c32_each_order",
        "cpu_c32_every_pair",
        "cpu_c32_mean",
        "qps_c32",
        "cpu_c1",
        "cache_reading",
        "noise_floor",
    ]
    assert all(c["held"] for c in claims)
    assert decide(claims) == "propose_default"
    by = {c["id"]: c["value"] for c in claims}
    assert by["cpu_c32_each_order"] == pytest.approx({BASE: 0.89, NEW: 0.89})
    assert by["cpu_c32_every_pair"] == {"min": 0.88, "max": 0.90}
    assert by["cpu_c1"] == pytest.approx(0.94)
    assert by["cache_reading"]["l3_mib"] == 32


def test_each_order_needs_both_orders_and_the_mean_does_not() -> None:
    # plain first 0.90, new first 0.95: mean 0.925 passes 0.96, one order misses 0.93
    p = scored_payload([0.90, 0.90, 0.90], [0.95, 0.95, 0.95], l3="480 MiB (1 instance)")
    h = held(p)
    assert not h["cpu_c32_each_order"]
    assert h["cpu_c32_every_pair"] and h["cpu_c32_mean"] and h["cache_reading"]
    assert decide(score_claims(p)) == "opt_in_lever_closed"
    # the same split the other way round misses too
    assert not held(scored_payload([0.95] * 3, [0.90] * 3))["cpu_c32_each_order"]
    # exactly at the line holds
    assert held(scored_payload([0.93] * 3, [0.93] * 3))["cpu_c32_each_order"]


def test_one_slower_pair_fails_every_pair_and_decides_against_serving() -> None:
    p = scored_payload([0.90, 0.90, 1.0], [0.90, 0.90, 0.90])
    h = held(p)
    assert not h["cpu_c32_every_pair"] and h["cpu_c32_mean"]
    assert decide(score_claims(p)) == "not_worth_serving"


def test_thresholds_of_the_mean_qps_and_one_client_claims() -> None:
    assert held(scored_payload([0.96] * 3, [0.96] * 3))["cpu_c32_mean"]
    assert not held(scored_payload([0.97] * 3, [0.97] * 3))["cpu_c32_mean"]
    assert not held(scored_payload([0.965] * 3, [0.965] * 3))["cpu_c32_mean"]
    # QPS ratio is 1/r here: 1/0.96 = 1.0417 holds, 1/0.97 = 1.031 does not
    assert held(scored_payload([0.96] * 3, [0.96] * 3))["qps_c32"]
    assert not held(scored_payload([0.97] * 3, [0.97] * 3))["qps_c32"]
    p = scored_payload([0.9] * 3, [0.9] * 3)
    assert held(p)["cpu_c1"]
    for b in p["layouts"]:
        if b["arm"] == NEW:
            b["load"][0]["server_cpu_ms_per_query"] = 0.96
    p["summary"] = summarize(p["layouts"], [1, 32])
    assert not held(p)["cpu_c1"]
    assert held(p)["cpu_c32_mean"]


def test_cache_reading_depends_on_the_l3_size() -> None:
    small, large = "32 MiB (1 instance)", "480 MiB (1 instance)"
    assert held(scored_payload([0.90] * 3, [0.90] * 3, l3=small))["cache_reading"]
    assert not held(scored_payload([0.92] * 3, [0.92] * 3, l3=small))["cache_reading"]
    assert held(scored_payload([0.92] * 3, [0.92] * 3, l3=large))["cache_reading"]
    assert not held(scored_payload([0.88] * 3, [0.88] * 3, l3=large))["cache_reading"]
    assert not held(scored_payload([0.98] * 3, [0.98] * 3, l3=large))["cache_reading"]
    # 64 MiB counts as small: 0.88 holds there and would miss the large-cache band
    assert held(scored_payload([0.88] * 3, [0.88] * 3, l3="64 MiB"))["cache_reading"]
    assert not held(scored_payload([0.90] * 3, [0.90] * 3, l3="unknown"))["cache_reading"]


def test_identical_needs_no_differing_hit_and_no_generator_error() -> None:
    p = scored_payload([0.9] * 3, [0.9] * 3)
    p["hits_identical"]["differing"] = 1
    assert not held(p)["identical"]
    # the rule names "opt-in, lever closed" only for a missed each-order claim; with
    # each order held and a differing hit no sentence of it applies
    assert held(p)["cpu_c32_each_order"]
    assert decide(score_claims(p)) == "outside_the_rule"
    # a differing hit with each order missed is the opt-in case
    q = scored_payload([0.95] * 3, [0.95] * 3)
    q["hits_identical"]["differing"] = 1
    assert decide(score_claims(q)) == "opt_in_lever_closed"
    p = scored_payload([0.9] * 3, [0.9] * 3)
    p["layouts"][5]["load"][1]["errors"] = 2
    c = score_claims(p)[0]
    assert not c["held"] and c["value"] == {"differing": 0, "generator_errors": 2}


def test_a_noisy_baseline_asks_for_a_repeat_first() -> None:
    p = scored_payload([0.9] * 3, [0.9] * 3)
    assert held(p)["noise_floor"]
    # plain MaxScore's own blocks 1.06x apart at 32 clients
    plain = [b for b in p["layouts"] if b["arm"] == BASE]
    plain[0]["load"][1]["server_cpu_ms_per_query"] = 1.06
    p["summary"] = summarize(p["layouts"], [1, 32])
    claims = score_claims(p)
    assert not {c["id"]: c["held"] for c in claims}["noise_floor"]
    assert decide(claims) == "repeat"
    plain[0]["load"][1]["server_cpu_ms_per_query"] = 1.05
    p["summary"] = summarize(p["layouts"], [1, 32])
    assert held(p)["noise_floor"]


def test_a_run_without_cpu_counts_holds_no_cpu_claim() -> None:
    blocks = []
    for _ in range(2):
        blocks += [block(BASE, {1: None, 32: None}, {1: 100.0, 32: 100.0})]
        blocks += [block(NEW, {1: None, 32: None}, {1: 100.0, 32: 110.0})]
    for b in blocks:
        for row in b["load"]:
            row["errors"] = 0
    p = {
        "layouts": blocks,
        "summary": summarize(blocks, [1, 32]),
        "hits_identical": {"differing": 0},
        "machine": {},
    }
    h = held(p)
    assert h["identical"] and h["qps_c32"]
    assert not any(h[k] for k in h if k.startswith("cpu_") or k in ("cache_reading", "noise_floor"))
    assert decide(score_claims(p)) == "repeat"


def test_a_mean_above_the_line_with_every_pair_faster_is_outside_the_rule() -> None:
    p = scored_payload([0.97] * 3, [0.98] * 3)
    h = held(p)
    assert h["cpu_c32_every_pair"] and not h["cpu_c32_mean"]
    assert decide(score_claims(p)) == "outside_the_rule"


def test_run_stats_reads_one_client_count_and_can_set_the_first_pairs_aside() -> None:
    # pair 0 (plain first) is the outlier: 0.80; the others 0.90 (new first) and 0.95, 0.94
    p = scored_payload([0.80, 0.95], [0.90, 0.94])
    # blocks are ordered plain-first pairs, then new-first pairs
    for i, b in enumerate(p["layouts"]):
        for row in b["load"]:
            row["external_latency_ms"] = {"p50": 10.0 + i, "p99": 100.0 + i}
    s = run_stats(p, 32)
    assert s["pairs"] == 4 and s["pairs_by_first"] == {BASE: 2, NEW: 2}
    assert s["cpu_ratio_mean"] == pytest.approx((0.80 + 0.95 + 0.90 + 0.94) / 4)
    assert (s["cpu_ratio_min"], s["cpu_ratio_max"]) == (0.80, 0.95)
    assert s["cpu_ratio_by_first"] == pytest.approx({BASE: 0.875, NEW: 0.92})
    assert s["qps_ratio_mean"] == pytest.approx((1 / 0.80 + 1 / 0.95 + 1 / 0.90 + 1 / 0.94) / 4)
    assert s["arms"][BASE]["cpu_ms_per_query"] == pytest.approx(1.0)
    assert s["arms"][NEW]["cpu_ms_per_query"] == pytest.approx((0.80 + 0.95 + 0.90 + 0.94) / 4)
    assert s["arms"][NEW]["qps"] == pytest.approx(
        100 * (1 / 0.8 + 1 / 0.95 + 1 / 0.9 + 1 / 0.94) / 4
    )
    # plain MaxScore's blocks are 0, 2, 5, 7; the new arm's 1, 3, 4, 6
    assert s["arms"][BASE]["p50_ms"] == pytest.approx(10 + (0 + 2 + 5 + 7) / 4)
    assert s["arms"][NEW]["p99_ms"] == pytest.approx(100 + (1 + 3 + 4 + 6) / 4)
    assert s["arm_spread"][NEW] == pytest.approx(0.95 / 0.80)
    # without the first pair
    w = run_stats(p, 32, skip_pairs=1)
    assert w["pairs"] == 3 and w["pairs_by_first"] == {BASE: 1, NEW: 2}
    assert w["cpu_ratio_by_first"] == pytest.approx({BASE: 0.95, NEW: 0.92})
    assert w["cpu_ratio_min"] == 0.90
    assert w["arms"][BASE]["blocks"] == 3
    assert w["arm_spread"][NEW] == pytest.approx(0.95 / 0.90)
    # the other client count reads its own rows
    one = run_stats(p, 1)
    assert one["cpu_ratio_mean"] == pytest.approx(0.94)
    assert one["arms"][NEW]["qps"] == pytest.approx(100.0)


def test_arm_blocks_gives_memory_and_first_search_by_arm() -> None:
    p = scored_payload([0.9, 0.9], [0.9])
    plain = [b for b in p["layouts"] if b["arm"] == BASE]
    new = [b for b in p["layouts"] if b["arm"] == NEW]
    for i, b in enumerate(plain):
        b["server_rss_bytes"], b["first_search_ms"] = 1000 + i, 11.0 + i
    for i, b in enumerate(new):
        b["server_rss_bytes"], b["first_search_ms"] = 2000 + 10 * i, [17.0, 30.0, 15.0][i]
    a = arm_blocks(p)
    assert a[BASE] == {
        "blocks": 3,
        "rss_bytes_mean": 1001,
        "first_search_ms": {"min": 11.0, "median": 12.0, "max": 13.0},
    }
    assert a[NEW]["rss_bytes_mean"] == 2010
    assert a[NEW]["first_search_ms"] == {"min": 15.0, "median": 17.0, "max": 30.0}


def repeat_held(payload: dict) -> dict[str, bool]:
    return {c["id"]: c["held"] for c in score_repeat(payload)}


def test_repeat_expectations_follow_the_addendum() -> None:
    # pair 0 (plain first) is far better than the rest, as in the scored run
    p = scored_payload([0.90, 0.935, 0.93], [0.925, 0.925, 0.925])
    r = score_repeat(p)
    assert [c["id"] for c in r] == [
        "repeat_identical",
        "repeat_mean",
        "repeat_each_order",
        "repeat_each_order_without_first_pair",
        "repeat_first_block",
    ]
    h = {c["id"]: c["held"] for c in r}
    # each order: plain first (0.90 + 0.935 + 0.93) / 3 = 0.9217, new first 0.925
    assert h["repeat_identical"] and h["repeat_mean"] and h["repeat_each_order"]
    # without pair 0 the plain-first order is (0.935 + 0.93) / 2 = 0.9325
    assert not h["repeat_each_order_without_first_pair"]
    v = {c["id"]: c["value"] for c in r}
    assert v["repeat_each_order_without_first_pair"] == pytest.approx({BASE: 0.9325, NEW: 0.925})
    assert v["repeat_each_order"] == pytest.approx({BASE: 0.9216666666666667, NEW: 0.925})
    # every plain block costs the same here, so the tie goes to the last one: not the first
    assert not h["repeat_first_block"]
    assert v["repeat_first_block"] == {"most_expensive_plain_block": 11}


def test_repeat_mean_band_and_identical() -> None:
    assert repeat_held(scored_payload([0.91] * 3, [0.91] * 3))["repeat_mean"]
    assert repeat_held(scored_payload([0.94] * 3, [0.94] * 3))["repeat_mean"]
    assert not repeat_held(scored_payload([0.90] * 3, [0.90] * 3))["repeat_mean"]
    assert not repeat_held(scored_payload([0.95] * 3, [0.95] * 3))["repeat_mean"]
    assert not repeat_held(scored_payload([0.95] * 3, [0.90] * 3))["repeat_each_order"]
    assert repeat_held(scored_payload([0.92] * 3, [0.92] * 3))[
        "repeat_each_order_without_first_pair"
    ]
    p = scored_payload([0.92] * 3, [0.92] * 3)
    p["hits_identical"]["differing"] = 3
    assert not repeat_held(p)["repeat_identical"]


def test_repeat_first_block_is_the_most_expensive_plain_block_or_not() -> None:
    p = scored_payload([0.92] * 3, [0.92] * 3)
    plain = [b for b in p["layouts"] if b["arm"] == BASE]
    plain[0]["load"][1]["server_cpu_ms_per_query"] = 1.03
    assert p["layouts"][0] is plain[0]
    assert repeat_held(p)["repeat_first_block"]
    # a costlier block of the other arm does not count: only plain MaxScore's blocks do
    p["layouts"][1]["load"][1]["server_cpu_ms_per_query"] = 2.0
    assert p["layouts"][1]["arm"] == NEW
    assert repeat_held(p)["repeat_first_block"]
    p["layouts"][1]["load"][1]["server_cpu_ms_per_query"] = 0.92
    plain[2]["load"][1]["server_cpu_ms_per_query"] = 1.04
    r = {c["id"]: c for c in score_repeat(p)}["repeat_first_block"]
    assert not r["held"] and r["value"] == {"most_expensive_plain_block": 4}
    # only the 32-client row counts
    q = scored_payload([0.92] * 3, [0.92] * 3)
    q["layouts"][0]["load"][0]["server_cpu_ms_per_query"] = 9.0
    assert not repeat_held(q)["repeat_first_block"]


def result(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_outcome_follows_from_the_two_committed_runs() -> None:
    out = result("served_ab_outcome")
    scored, repeat = result("served_ab_nq"), result("served_ab_nq_repeat1")
    pred = result("served_ab_prediction")
    add = result("served_ab_prediction_addendum_2026_12_13")

    def bare(claims: list[dict]) -> list[dict]:
        return [{k: c[k] for k in ("id", "held", "value")} for c in claims]

    assert bare(out["claims"]) == score_claims(scored)
    assert {c["id"]: c["p"] for c in out["claims"]} == {c["id"]: c["p"] for c in pred["claims"]}
    assert (out["held"], out["of"]) == (sum(c["held"] for c in out["claims"]), 8)
    assert out["decision_by_the_rule"] == decide(score_claims(scored))
    assert bare(out["repeat_expectations"]) == score_repeat(repeat)
    assert {c["id"]: c["p"] for c in out["repeat_expectations"]} == {
        c["id"]: c["p"] for c in add["expectations_for_the_repeat"]
    }
    assert (out["repeat_held"], out["repeat_of"]) == (
        sum(c["held"] for c in out["repeat_expectations"]),
        5,
    )
    assert out["repeat_claims_as_if_scored"] == score_claims(repeat)
    for name, run in (("scored", scored), ("repeat", repeat)):
        s = out["summary"][name]
        assert s["c1"] == run_stats(run, 1) and s["c32"] == run_stats(run, 32)
        assert s["c1_without_first_pair"] == run_stats(run, 1, 1)
        assert s["c32_without_first_pair"] == run_stats(run, 32, 1)
        assert s["arms"] == arm_blocks(run)
        assert s["norm_table"] == run["norm_table"]
        assert s["hits_identical"] == run["hits_identical"]
        assert s["cpu"] == run["machine"]["cpu"]
        assert s["l3_cache"] == run["machine"]["lscpu"]["L3 cache"]
        # what the run's stored summary says agrees with the recomputation
        for c in (1, 32):
            assert run["summary"][f"c{c}"]["cpu_ratio_mean"] == s[f"c{c}"]["cpu_ratio_mean"]
        assert run["phase"] == "done" and run["machine"]["extension_build"] == "release"
        assert len(run["layouts"]) == 12 and run["dataset"] == "nq"
    assert out["cost_of_the_table"]["bytes"] == scored["norm_table"]["bytes"]
    # the served index is mapped: the only index bytes on the heap are the table's
    for run in (scored, repeat):
        assert run["norm_table"]["index_heap_bytes"] == run["norm_table"]["bytes"]
    assert not any("own copy of the index" in x for x in out["limits"])
    assert any("share one memory-mapped copy" in x for x in out["limits"])


def test_what_the_outcome_says_in_words_holds_in_the_runs() -> None:
    out = result("served_ab_outcome")
    scored, repeat = out["summary"]["scored"], out["summary"]["repeat"]
    # the new arm was cheaper in every pair, at both client counts, on both runs
    assert max(s[c]["cpu_ratio_max"] for s in (scored, repeat) for c in ("c1", "c32")) < 0.95
    # the primary claim held as written and would miss without the first pair
    by = scored["c32"]["cpu_ratio_by_first"]
    assert max(by.values()) <= 0.93 < scored["c32_without_first_pair"]["cpu_ratio_by_first"][BASE]
    # the repeat misses it in both orders, with or without its first pair
    for key in ("c32", "c32_without_first_pair"):
        assert min(repeat[key]["cpu_ratio_by_first"].values()) > 0.93
    held = {c["id"]: c["held"] for c in out["claims"]}
    assert [k for k, v in held.items() if not v] == ["cache_reading"]
    rep = {c["id"]: c["held"] for c in out["repeat_expectations"]}
    assert [k for k, v in rep.items() if v] == ["repeat_identical"]
    # no differing hit and no generator error in either run
    for name in ("served_ab_nq", "served_ab_nq_repeat1"):
        run = result(name)
        assert run["hits_identical"] == {"queries": 200, "blocks_compared": 11, "differing": 0}
        assert all(r["errors"] == 0 for lay in run["layouts"] for r in lay["load"])
        # every block confirmed its own arm from /health
        for lay in run["layouts"]:
            assert lay["evaluator"] == EVALUATOR[lay["arm"]]
    # the smaller cache gained more; the outcome labels why as inference
    assert l3_mib({"L3 cache": scored["l3_cache"]}) < l3_mib({"L3 cache": repeat["l3_cache"]})
    assert scored["c32"]["cpu_ratio_mean"] < repeat["c32"]["cpu_ratio_mean"]
    assert any(r.startswith("Inference, not measured.") for r in out["reading"])
    # the table adds about three copies to the workers' resident memory
    for s in (scored, repeat):
        extra = s["arms"][NEW]["rss_bytes_mean"] - s["arms"][BASE]["rss_bytes_mean"]
        assert 2.5 * s["norm_table"]["bytes"] < extra < 3.5 * s["norm_table"]["bytes"]


def test_readme_table_reads_each_run_from_its_own_blocks() -> None:
    from search_engine import readme

    lines = readme.served_ab().splitlines()
    assert len(lines) == 2 + 2 * len(readme.SERVED_RUNS)
    assert [name for name, _ in readme.SERVED_RUNS] == ["served_ab_nq", "served_ab_nq_repeat1"]
    for i, (name, label) in enumerate(readme.SERVED_RUNS):
        run = result(name)
        for j, c in enumerate((1, 32)):
            cells = [x.strip() for x in lines[2 + 2 * i + j].strip("|").split("|")]
            assert cells[0] == label and cells[3] == str(c)
            assert cells[2] == run["machine"]["lscpu"]["L3 cache"].split(" (")[0]
            # recomputed here from the blocks, without run_stats
            cpu = {BASE: [], NEW: []}
            qps = {BASE: [], NEW: []}
            for lay in run["layouts"]:
                row = next(r for r in lay["load"] if r["concurrency"] == c)
                cpu[lay["arm"]].append(row["server_cpu_ms_per_query"])
                qps[lay["arm"]].append(row["qps"])
            assert cells[4] == f"{sum(qps[BASE]) / 6:,.0f}"
            assert cells[5] == f"{sum(cpu[BASE]) / 6:.2f}"
            assert cells[6] == f"{sum(qps[NEW]) / 6:,.0f}"
            assert cells[7] == f"{sum(cpu[NEW]) / 6:.2f}"
            # blocks pair up in order; the leader of pair p is block 2p's arm
            ratios, first = [], []
            for p in range(6):
                two = {b["arm"]: b for b in run["layouts"][2 * p : 2 * p + 2]}
                at = {
                    a: next(r for r in b["load"] if r["concurrency"] == c)[
                        "server_cpu_ms_per_query"
                    ]
                    for a, b in two.items()
                }
                ratios.append(at[NEW] / at[BASE])
                first.append(run["layouts"][2 * p]["arm"])
            mean = sum(ratios) / 6
            assert cells[8] == f"{mean:.3f} ({min(ratios):.3f} to {max(ratios):.3f})"

            led = list(zip(ratios, first, strict=True))

            def by(leader: str, pairs: list[tuple[float, str]]) -> float:
                mine = [r for r, f in pairs if f == leader]
                return sum(mine) / len(mine)

            assert cells[9] == f"{by(BASE, led):.3f} / {by(NEW, led):.3f}"
            assert cells[10] == f"{by(BASE, led[1:]):.3f} / {by(NEW, led[1:]):.3f}"
            assert cells[11] == f"{max(cpu[BASE]) / min(cpu[BASE]):.2f}x"
    assert "served_ab" in readme.RENDERERS


def test_decide_reports_a_conflict_when_two_sentences_of_the_rule_apply() -> None:
    # each order's mean is at most 0.93, yet one pair is not below 1.0: the rule both
    # proposes the default and says the switches are not worth turning on
    p = scored_payload([0.80, 0.80, 1.0], [0.85] * 3)
    h = held(p)
    assert h["identical"] and h["cpu_c32_each_order"] and h["noise_floor"]
    assert not h["cpu_c32_every_pair"]
    assert decide(score_claims(p)) == "rule_conflicts"
    # the same with a differing hit: only the every-pair sentence applies
    p["hits_identical"]["differing"] = 1
    assert decide(score_claims(p)) == "not_worth_serving"


def test_the_figures_in_the_outcomes_prose_come_from_the_runs() -> None:
    out = result("served_ab_outcome")
    scored, repeat = result("served_ab_nq"), result("served_ab_nq_repeat1")
    text = " ".join(out["reading"]) + " " + out["cost_of_the_table"]["note"]
    s32, s1 = run_stats(scored, 32), run_stats(scored, 1)
    r32, r1 = run_stats(repeat, 32), run_stats(repeat, 1)
    s32w = run_stats(scored, 32, 1)

    def first_block(run: dict) -> tuple[float, list[float], int]:
        plain = [
            (next(r for r in b["load"] if r["concurrency"] == 32)["server_cpu_ms_per_query"], i)
            for i, b in enumerate(run["layouts"])
            if b["arm"] == BASE
        ]
        return plain[0][0], [c for c, _ in plain[1:]], max(plain)[1]

    b0, rest, _ = first_block(scored)
    rb0, rrest, rtop = first_block(repeat)
    gain = sorted((1 - x["cpu_ratio_mean"]) * 100 for x in (s32, r32))
    more = sorted((x["qps_ratio_mean"] - 1) * 100 for x in (s32, r32))
    sa, ra = arm_blocks(scored), arm_blocks(repeat)
    top = max(x["cpu_ratio_max"] for x in (s32, s1, r32, r1))
    by, rby = s32["cpu_ratio_by_first"], r32["cpu_ratio_by_first"]
    over = s32w["cpu_ratio_by_first"][BASE]
    l3s = scored["machine"]["lscpu"]["L3 cache"].split(" (")[0]
    l3r = repeat["machine"]["lscpu"]["L3 cache"].split(" (")[0]
    expected = [
        f"used {s32['cpu_ratio_mean']:.3f} of plain MaxScore's server CPU per query at 32 clients "
        f"(pairs {s32['cpu_ratio_min']:.3f} to {s32['cpu_ratio_max']:.3f}) "
        f"and {s1['cpu_ratio_mean']:.3f} at 1 client; "
        f"QPS was {s32['qps_ratio_mean']:.3f} and {s1['qps_ratio_mean']:.3f} times",
        f"the ratios were {r32['cpu_ratio_mean']:.3f} "
        f"({r32['cpu_ratio_min']:.3f} to {r32['cpu_ratio_max']:.3f}) "
        f"and {r1['cpu_ratio_mean']:.3f}, "
        f"and QPS {r32['qps_ratio_mean']:.3f} and {r1['qps_ratio_mean']:.3f} times",
        f"the highest pair ratio is {top:.3f}",
        f"held on the scored run at {by[BASE]:.3f} and {by[NEW]:.3f}",
        f"used {b0:.2f} ms of CPU per query at 32 clients where plain MaxScore's other five "
        f"blocks used {min(rest):.2f} to {max(rest):.2f}, "
        f"{(b0 / (sum(rest) / 5) - 1) * 100:.1f}% above their mean",
        f"the plain-first order reads {over:.3f} and the claim would miss by {over - 0.93:.3f}",
        f"in both orders ({rby[BASE]:.3f} and {rby[NEW]:.3f})",
        f"({(rb0 / (sum(rrest) / 5) - 1) * 100:.1f}% above the mean of plain MaxScore's other "
        f"five; block {rtop} was the most expensive)",
        f"the served gain is {gain[0]:.1f}% to {gain[1]:.1f}% of server CPU per query at 32 "
        f"clients, by runner, and {more[0]:.1f}% to {more[1]:.1f}% more QPS",
        f"({l3s}: {gain[1]:.1f}%; {l3r}: {gain[0]:.1f}%)",
        f"a median {sa[NEW]['first_search_ms']['median']:.1f} ms (scored) and "
        f"{ra[NEW]['first_search_ms']['median']:.1f} ms (repeat) with the table against "
        f"{sa[BASE]['first_search_ms']['median']:.1f} and "
        f"{ra[BASE]['first_search_ms']['median']:.1f} ms without",
        f"first search took {sa[NEW]['first_search_ms']['max']:.1f} ms",
    ]
    # counts, in digits or in words as the prose has them
    word = {1: "one", 2: "two", 5: "five"}
    pairs = s32["pairs"] + r32["pairs"]
    blocks = len(scored["layouts"]) + len(repeat["layouts"])
    each_order = [
        {c["id"]: c["held"] for c in score_claims(run)}["cpu_c32_each_order"]
        for run in (scored, repeat)
    ]
    expected += [
        f"(Xeon 8370C, {l3s} L3)",
        f"(Xeon 8573C, {l3r} L3)",
        f"cheaper in all {pairs} pairs at both client counts on both runs",
        f"in the first {scored['hits_identical']['queries']} queries across the {blocks} blocks",
        f"Of the {word[out['repeat_of']]} expectations set for the repeat, "
        f"{word[out['repeat_held']]} held",
        f"held on {word[sum(each_order)]} runner of {word[len(each_order)]}",
        f"three workers on a {l3s} cache",
    ]
    assert "8370C" in scored["machine"]["cpu"] and "8573C" in repeat["machine"]["cpu"]
    assert scored["hits_identical"]["queries"] == repeat["hits_identical"]["queries"]
    assert scored["workers"] == repeat["workers"] == 3
    # figures taken from other result files
    from search_engine import readme

    share = next(
        c["value"]
        for c in result("query_cost_outcome")["claims"]
        if c["id"] == "rust_dominates_perf"
    )
    # the one NQ run whose plain-MaxScore rounds were steady (the README's own reading of
    # PR 97: "4.5% to 6.7% with a steady baseline"), at k = 100 and k = 10
    steady = sorted(
        (1 - readme.ab_design("nq_both2", "rounds", k)["ratio"]) * 100 for k in (10, 100)
    )
    low, high = share * steady[0], share * steady[-1]
    expected += [
        f"The evaluation was {share * 100:.0f}% of a serve process's CPU",
        f"the steady single-thread gain of {steady[0]:.1f}% to {steady[-1]:.1f}% "
        f"predicted about {low:.0f}% to {high:.0f}% of server CPU",
    ]
    # "the repeat is inside that band and the scored run above it"
    assert low <= gain[0] <= high < gain[1]
    # thresholds and rounded bands, quoted as written: the prediction's lines, and the
    # interleaved single-thread gains of PR 97 on the small-cache runners
    paired = [
        (1 - readme.ab_design(name, "paired", 10)["ratio"]) * 100
        for name in ("nq_paired", "nq_both1")
    ]
    assert all(20 <= g <= 30 for g in paired)
    expected += [
        "(at most 0.93 at 32 clients in each order)",
        "'At least 7% less in each order'",
        "put the small-cache gain at 10% or more",
        "do not reproduce the 20% to 30% of the interleaved single-thread runs",
        "the direction PR 97's single-thread runs showed",
    ]
    spans = []
    for fragment in expected:
        assert text.count(fragment) == 1, fragment
        at = text.index(fragment)
        spans.append((at, at + len(fragment)))
    assert len(rest) == len(rrest) == 5
    # every number written in digits in the reading and the cost note lies inside one
    # of the fragments above, so none of them can be edited without a test failing
    # (a digit that follows a letter, as in L3, is a name and not a number)
    loose = [
        text[max(0, m.start() - 30) : m.end() + 10]
        for m in re.finditer(r"(?<![A-Za-z])\d+(?:\.\d+)?", text)
        if not any(a <= m.start() and m.end() <= b for a, b in spans)
    ]
    assert loose == []
