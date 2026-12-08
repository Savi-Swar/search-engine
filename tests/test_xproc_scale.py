"""The cross-process benchmark: real serve and coordinator processes over a tiny
split corpus must agree with one process over the whole corpus."""

from pathlib import Path

from search_engine.bench.xproc_scale import (
    Procs,
    build_indexes,
    check,
    same_results,
    shard_of,
    wait_healthy,
)

DOCS = [
    (f"d{i}", f"{w} search engine {'shard ' * (i % 3)}{'replica ' * (i % 5)}number {i}")
    for i, w in enumerate(["alpha", "beta", "gamma", "delta", "epsilon"] * 12)
]


def test_round_robin_split_covers_every_document_once() -> None:
    for s in (2, 3, 4):
        assert sorted(i for j in range(s) for i in range(10) if shard_of(i, s) == j) == list(range(10))


def test_same_results_needs_same_order_and_close_scores() -> None:
    a = [{"doc_id": "x", "score": 1.0}, {"doc_id": "y", "score": 0.5}]
    assert same_results(a, [{"doc_id": "x", "score": 1.00001}, {"doc_id": "y", "score": 0.5}])
    assert not same_results(a, list(reversed(a)))
    assert not same_results(a, [{"doc_id": "x", "score": 1.1}, {"doc_id": "y", "score": 0.5}])


def test_coordinator_processes_match_one_process(tmp_path: Path) -> None:
    info = build_indexes(DOCS, [2], tmp_path)
    assert info["whole"]["docs"] == len(DOCS)
    assert info["s2_0"]["docs"] + info["s2_1"]["docs"] == len(DOCS)
    queries = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]
    with Procs() as procs:
        ref = procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / "whole.idx")})
        shards = [
            procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / f"s2_{j}.idx")})
            for j in range(2)
        ]
        for u in [ref, *shards]:
            wait_healthy(u, timeout=120)
        coord = procs.start("search_engine.coordinator:app", {"SE_SHARDS": ";".join(shards)})
        wait_healthy(coord, timeout=120)
        assert check(ref, coord, queries, k=5) == {"queries": 5, "identical_top_k": 5}
