"""bench/query_cost.py: the stack buckets and the in-process stages."""

from __future__ import annotations

from search_engine import InvertedIndex
from search_engine.bench.query_cost import (
    classify,
    in_process,
    read_pyspy_raw,
    summarize_samples,
)

STACKS = [
    (
        [
            'process 1:"python"',
            "thread (0x1)",
            "_bootstrap (threading.py:1)",
            "run (anyio/_backends/_asyncio.py:9)",
            "search (search_engine/serve.py:701)",
            "search (_core.abi3.so)",
            "searchcore::inverted_index::InvertedIndex::search_with (inverted_index.rs)",
            "searchcore::inverted_index::maxscore (inverted_index.rs)",
        ],
        30,
    ),
    (
        [
            "thread (0x1)",
            "run (anyio/_backends/_asyncio.py:9)",
            "search (search_engine/serve.py:701)",
            "searchcore::analyzer::Analyzer::analyze (analyzer.rs)",
        ],
        5,
    ),
    (["thread (0x2)", "run (uvicorn/server.py:1)", "run_until_complete (asyncio/base.py:2)"], 10),
    (
        [
            "thread (0x1)",
            "serialize_response (fastapi/routing.py:3)",
            "validate_python (pydantic/type_adapter.py:4)",
        ],
        4,
    ),
    (
        [
            "thread (0x1)",
            "run (anyio/_backends/_asyncio.py:9)",
            "search (search_engine/serve.py:705)",
        ],
        1,
    ),
]
RAW = "\n".join(f"{';'.join(frames)} {n}" for frames, n in STACKS) + "\n"


def test_the_rust_evaluation_counts_before_the_python_frames_that_called_it() -> None:
    samples = read_pyspy_raw(RAW)
    assert [n for _, n in samples] == [30, 5, 10, 4, 1]
    kinds = [classify(";".join(f)) for f, _ in samples]
    assert kinds == [
        "rust_evaluation",
        "rust_analyzer",
        "http_server",
        "serialize_validate",
        "handler",
    ]
    s = summarize_samples(samples)
    assert s["samples"] == 50
    assert s["buckets"]["rust_evaluation"] == 0.6
    assert abs(sum(s["buckets"].values()) - 1) < 1e-9
    assert s["top_rust_frames"][0] == [
        "searchcore::inverted_index::maxscore (inverted_index.rs)",
        30,
    ]
    assert s["top_leaf_frames"][0][1] == 30


def test_in_process_times_every_stage_for_every_query() -> None:
    ix = InvertedIndex()
    for i in range(50):
        ix.add(f"d{i}", f"apple banana word{i % 7} cherry {'apple ' * (i % 3)}")
    ix.build()
    queries = ["apple", "banana cherry", "word3 apple"]
    out = in_process(ix, queries, 5, rounds=2)
    assert set(out["stages"]) == {"rust", "search", "handler", "serialize"}
    for stage in out["stages"].values():
        assert len(stage["rounds"]) == 2
        assert all(r["n"] == len(queries) for r in stage["rounds"])
        assert stage["mean_ms"] >= 0
    assert out["work_per_query"]
