import asyncio
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.bench.load import load_queries, run
from search_engine.serve import Engine, create_app


def test_load_generator_reports_external_and_server_latency(beir_tiny: Path) -> None:
    ix = InvertedIndex()
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
    ix.build()
    app = create_app(Engine(lexical=ix))
    queries = load_queries(beir_tiny / "queries.jsonl")
    assert queries
    r = asyncio.run(
        run(
            "http://test",
            queries,
            "bm25",
            3,
            concurrency=2,
            seconds=0.5,
            warmup=0.1,
            transport=httpx.ASGITransport(app=app),
        )
    )
    assert r["errors"] == 0 and r["requests"] > 0 and r["qps"] > 0
    assert r["external_latency_ms"]["p50"] >= r["server_took_ms"]["p50"]
