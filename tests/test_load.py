import asyncio
import random
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.bench.load import SHED, arrivals, load_queries, run, run_open, timeline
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


def test_arrivals_are_seeded_and_come_at_the_rate() -> None:
    a = arrivals(200, 10, random.Random(3))
    assert a == arrivals(200, 10, random.Random(3)) and a != arrivals(200, 10, random.Random(4))
    assert a == sorted(a) and a[0] >= 0 and a[-1] < 10
    assert 1800 < len(a) < 2200  # 2,000 expected, standard deviation 45


def test_timeline_buckets_by_scheduled_second() -> None:
    records = [
        (0.1, 2.0, 200),
        (0.9, 4.0, 200),
        (1.2, 9.0, 503),
        (1.5, None, SHED),
        (2.99, 1.0, 200),
    ]
    t = timeline(records, 3)
    assert [(b["offered"], b["ok"], b["failed"]) for b in t] == [(2, 2, 0), (2, 0, 2), (1, 1, 0)]
    assert t[0]["max_ms"] == 4.0 and t[1]["p99_ms"] is None
    assert t[1]["statuses"] == {"503": 1, "shed": 1}


def app_and_queries(beir_tiny: Path):
    ix = InvertedIndex()
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
    ix.build()
    return create_app(Engine(lexical=ix)), load_queries(beir_tiny / "queries.jsonl")


def test_open_loop_answers_what_it_offers_and_fires_events(beir_tiny: Path) -> None:
    app, queries = app_and_queries(beir_tiny)
    fired = []
    r = asyncio.run(
        run_open(
            "http://test",
            queries,
            "bm25",
            3,
            rate=100,
            seconds=1.0,
            warmup=0.2,
            transport=httpx.ASGITransport(app=app),
            events=[(0.5, lambda: fired.append("mid")), (5.0, lambda: fired.append("late"))],
            with_timeline=True,
        )
    )
    assert r["failed"] == {} and r["ok"] == r["offered"] > 50
    assert r["sustained_share"] > 0.9 and r["achieved_qps"] > 50
    assert r["latency_ms"]["p50"] >= r["server_took_ms"]["p50"]
    assert fired == ["mid", "late"]  # an event after the last arrival still runs
    assert [e["planned_s"] for e in r["events"]] == [0.5, 5.0]
    assert sum(b["offered"] for b in r["timeline"]) == r["offered"]


def test_open_loop_sheds_when_too_many_are_unanswered(beir_tiny: Path) -> None:
    app, queries = app_and_queries(beir_tiny)

    class Slow(httpx.AsyncBaseTransport):
        """Every answer takes 0.3 s, so at 100 requests/s they pile up."""

        inner = httpx.ASGITransport(app=app)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.3)
            return await self.inner.handle_async_request(request)

    r = asyncio.run(
        run_open(
            "http://test",
            queries,
            "bm25",
            3,
            rate=100,
            seconds=1.0,
            warmup=0.0,
            transport=Slow(),
            max_in_flight=5,
        )
    )
    assert r["failed"].get("shed", 0) > 20
    assert r["ok"] + sum(r["failed"].values()) == r["offered"]
    # Five at a time, 0.3 s each: far fewer than offered are answered in the window.
    assert r["sustained_share"] < 0.5
