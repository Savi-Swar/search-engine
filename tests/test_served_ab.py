"""The served A/B: block order, pairing, the serve switch, and one block end to end."""

import argparse
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import InvertedIndex
from search_engine.bench import loadgen
from search_engine.bench.served_ab import (
    BASE,
    EVALUATOR,
    NEW,
    block_order,
    describe,
    rss_bytes,
    run_block,
    summarize,
)
from search_engine.serve import Engine, create_app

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
