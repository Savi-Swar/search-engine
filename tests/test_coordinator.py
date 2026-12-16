"""The coordinator over two in-process shards must return the scores a single
index over the whole corpus gives, and fail over between replicas."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.coordinator import Coordinator, Group, create_app, parse_shards
from search_engine.serve import Engine
from search_engine.serve import create_app as create_shard_app


class MultiAppTransport(httpx.AsyncBaseTransport):
    """Routes requests by host to in-process ASGI apps; unknown hosts fail
    like a dead machine (connection error)."""

    def __init__(self, apps: dict[str, object]) -> None:
        self.apps = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}  # type: ignore[arg-type]
        self.calls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.url.host)
        t = self.apps.get(request.url.host)
        if t is None:
            raise httpx.ConnectError(f"no route to {request.url.host}", request=request)
        return await t.handle_async_request(request)


def build(docs: list[tuple[str, str]]) -> tuple[InvertedIndex, dict]:
    ix = InvertedIndex()
    d = {}
    for i, t in docs:
        ix.add(i, t)
        d[i] = {"title": "", "text": t}
    ix.build()
    return ix, d


@pytest.fixture
def corpus(beir_tiny: Path) -> list[tuple[str, str]]:
    docs = list(iter_corpus(beir_tiny))
    docs += [
        ("x1", "statins and cholesterol in older patients"),
        ("x2", "breast cancer screening intervals"),
        ("x3", "a cohort of patients taking statins for ten years"),
    ]
    return docs


def test_coordinator_matches_single_index(corpus) -> None:
    whole, _ = build(corpus)
    s1, d1 = build(corpus[0::2])
    s2, d2 = build(corpus[1::2])
    transport = MultiAppTransport(
        {
            "shard1": create_shard_app(Engine(lexical=s1, docs=d1)),
            "shard2": create_shard_app(Engine(lexical=s2, docs=d2)),
        }
    )
    coord = Coordinator(parse_shards("http://shard1;http://shard2"), transport=transport)
    client = TestClient(create_app(coord))
    q = "statin breast cancer patients"
    body = client.get("/search", params={"q": q, "k": 5}).json()
    expect = whole.search(q, 5)
    assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in expect]
    for h, (_, score) in zip(body["hits"], expect, strict=True):
        assert abs(h["score"] - score) < 1e-5
    assert body["shards"] == 2 and body["corpus_docs"] == len(corpus)
    assert {h["shard"] for h in body["hits"]} == {0, 1}
    assert body["stats_ms"] <= body["took_ms"]
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["groups_up"] == 2


def test_failover_to_replica_and_503_when_group_is_down(corpus) -> None:
    s1, d1 = build(corpus)
    transport = MultiAppTransport({"live": create_shard_app(Engine(lexical=s1, docs=d1))})
    # group 0: a dead replica listed first, then a live one
    coord = Coordinator([Group(["http://dead", "http://live"])], transport=transport, cooldown_s=60)
    client = TestClient(create_app(coord))
    body = client.get("/search", params={"q": "statin", "k": 3}).json()
    assert body["hits"] and body["hits"][0]["shard"] == 0
    assert "dead" in transport.calls and "live" in transport.calls
    # the dead replica is cooling down: the next query goes straight to the live one
    n = len(transport.calls)
    client.get("/search", params={"q": "statin", "k": 3})
    assert transport.calls[n:] == ["live", "live"]
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert [r["up"] for r in health["replicas"]] == [False, True]
    assert health["replicas"][0]["cooling_down"]

    only_dead = Coordinator([Group(["http://dead"])], transport=transport)
    r = TestClient(create_app(only_dead)).get("/search", params={"q": "statin"})
    assert r.status_code == 503


def test_parse_shards() -> None:
    groups = parse_shards("http://a:1, http://a2:1/ ; http://b:2;")
    assert [g.replicas for g in groups] == [["http://a:1", "http://a2:1"], ["http://b:2"]]


def _two_shards(corpus):
    s1, d1 = build(corpus[0::2])
    s2, d2 = build(corpus[1::2])
    return MultiAppTransport(
        {
            "shard1": create_shard_app(Engine(lexical=s1, docs=d1)),
            "shard2": create_shard_app(Engine(lexical=s2, docs=d2)),
        }
    )


QUERIES = [
    "statin breast cancer patients",
    "statins in older patients",
    "cancer screening",
    "zzzz unknownword",
    "patients",
    "",
]


def test_one_trip_matches_two_phase_and_single_index(corpus) -> None:
    whole, _ = build(corpus)
    transport = _two_shards(corpus)
    spec = "http://shard1;http://shard2"
    coord = Coordinator(parse_shards(spec), transport=transport)
    client = TestClient(create_app(coord))
    for rnd in range(2):
        for q in QUERIES:
            n = len(transport.calls)
            body = client.get("/search", params={"q": q, "k": 7}).json()
            expect = whole.search(q, 7)
            assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in expect], q
            for h, (_, score) in zip(body["hits"], expect, strict=True):
                assert abs(h["score"] - score) < 1e-5
            if rnd == 1:
                # every term cached: one /search per shard and nothing else
                assert body["round_trips"] == 1
                assert sorted(transport.calls[n:]) == ["shard1", "shard2"]
    assert coord.counts == {
        "one_trip": 2 * len(QUERIES),
        "two_phase": 0,
        "stale": 0,
        "stats_fetches": coord.counts["stats_fetches"],
    }
    # the same scores, to the bit, as the two-phase path
    for q in QUERIES:
        a = client.get("/search", params={"q": q, "k": 7}).json()
        fresh = Coordinator(parse_shards(spec), transport=transport)
        b = asyncio.run(fresh.search_two_phase(q, 7))
        assert [(h["doc_id"], h["score"]) for h in a["hits"]] == [
            (h["doc_id"], h["score"]) for h in b["hits"]
        ]
        assert a["round_trips"] == 1 and b["round_trips"] == 2
    assert client.get("/health").json()["queries"]["one_trip"] == 3 * len(QUERIES)


def test_cached_terms_are_fetched_once_per_replica(corpus) -> None:
    transport = _two_shards(corpus)
    coord = Coordinator(parse_shards("http://shard1;http://shard2"), transport=transport)
    client = TestClient(create_app(coord))
    assert client.get("/search", params={"q": "statin cancer"}).json()["round_trips"] == 2
    assert coord.counts["stats_fetches"] == 2
    assert client.get("/search", params={"q": "cancer statins"}).json()["round_trips"] == 1
    assert coord.counts["stats_fetches"] == 2
    # one new term: only it is fetched
    assert client.get("/search", params={"q": "cancer patients"}).json()["round_trips"] == 2
    assert coord.counts["stats_fetches"] == 4
    assert set(coord.cache["http://shard1"].df) == {"statin", "cancer", "patient"}


def test_live_shard_refresh_makes_cached_stats_stale(corpus, tmp_path: Path) -> None:
    from search_engine.live import LiveIndex

    half = corpus[0::2]
    li = LiveIndex.open(tmp_path / "live")
    for i, t in corpus[1::2]:
        li.add(i, t)
    li.refresh()
    s1, d1 = build(half)
    transport = MultiAppTransport(
        {
            "shard1": create_shard_app(Engine(lexical=s1, docs=d1)),
            "shard2": create_shard_app(Engine(lexical=li, docs={})),
        }
    )
    coord = Coordinator(parse_shards("http://shard1;http://shard2"), transport=transport)
    client = TestClient(create_app(coord))
    q = "statins cholesterol patients"
    client.get("/search", params={"q": q})
    gen = coord.cache["http://shard2"].generation
    assert gen == li.generation and gen % 2 == 0
    # the live shard changes its statistics: the cache must not score with them
    li.add("y1", "statins statins cholesterol trial")
    li.add("y2", "patients with cholesterol")
    li.refresh()
    whole, _ = build(
        [*corpus, ("y1", "statins statins cholesterol trial"), ("y2", "patients with cholesterol")]
    )
    body = client.get("/search", params={"q": q, "k": 10}).json()
    expect = whole.search(q, 10)
    assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in expect]
    for h, (_, score) in zip(body["hits"], expect, strict=True):
        assert abs(h["score"] - score) < 1e-5
    assert coord.counts["stale"] == 1 and coord.counts["two_phase"] == 1
    assert body["corpus_docs"] == len(corpus) + 2
    # the next query refills the cache at the new generation and takes one trip
    body = client.get("/search", params={"q": q, "k": 10}).json()
    assert coord.cache["http://shard2"].generation == li.generation > gen
    assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in expect]
    assert body["round_trips"] == 2  # stats refetched once at the new generation
    assert client.get("/search", params={"q": q, "k": 10}).json()["round_trips"] == 1
    # a new term after another refresh: its fetch shows the new generation,
    # so every term is fetched again and the query still takes no stale trip
    li.add("y3", "cholesterol screening")
    li.refresh()
    docs = [*corpus, ("y1", "statins statins cholesterol trial")]
    docs += [("y2", "patients with cholesterol"), ("y3", "cholesterol screening")]
    whole, _ = build(docs)
    q2 = q + " screening"
    body = client.get("/search", params={"q": q2, "k": 10}).json()
    assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in whole.search(q2, 10)]
    assert body["round_trips"] == 2 and coord.counts["stale"] == 1
    assert coord.cache["http://shard2"].generation == li.generation
    # a delete leaves the statistics (and the generation) alone
    li.delete("y2")
    assert li.generation == coord.cache["http://shard2"].generation
    # a merge drops the tombstoned document from the statistics
    li.merge()
    whole, _ = build([d for d in docs if d[0] != "y2"])
    body = client.get("/search", params={"q": q2, "k": 10}).json()
    expect = whole.search(q2, 10)
    assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in expect]
    for h, (_, score) in zip(body["hits"], expect, strict=True):
        assert abs(h["score"] - score) < 1e-5
    assert body["corpus_docs"] == len(docs) - 1 and coord.counts["stale"] == 2
    li.close()


def test_shard_answers_409_for_another_generation_and_terms_stats(corpus, tmp_path) -> None:
    from search_engine.live import LiveIndex

    li = LiveIndex.open(tmp_path / "live")
    for i, t in corpus:
        li.add(i, t)
    li.refresh()
    shard = TestClient(create_shard_app(Engine(lexical=li, docs={})))
    by_q = shard.get("/stats", params={"q": "statins cancers the"}).json()
    by_terms = shard.get("/stats", params={"terms": '["statin", "cancer", "nosuchterm"]'}).json()
    assert by_q["df"] == {"statin": by_terms["df"]["statin"], "cancer": by_terms["df"]["cancer"]}
    assert by_terms["df"]["nosuchterm"] == 0
    assert by_q["generation"] == by_terms["generation"] == li.generation
    assert (by_q["num_docs"], by_q["total_len"]) == (by_terms["num_docs"], by_terms["total_len"])
    stats = json.dumps({k: by_q[k] for k in ("num_docs", "total_len", "df")})
    ok = shard.get("/search", params={"q": "statins", "stats": stats, "gen": li.generation})
    assert ok.status_code == 200
    stale = shard.get("/search", params={"q": "statins", "stats": stats, "gen": li.generation + 2})
    assert stale.status_code == 409
    assert shard.get("/stats").status_code == 400
    assert shard.get("/stats", params={"q": "a", "terms": "[]"}).status_code == 400
    assert shard.get("/stats", params={"terms": '{"a": 1}'}).status_code == 400
    assert shard.get("/stats", params={"terms": "[1]"}).status_code == 400
    li.close()


def test_generation_read_waits_for_a_publish_to_finish(tmp_path) -> None:
    from search_engine.live import LiveIndex

    li = LiveIndex.open(tmp_path / "live")
    li.add("a", "alpha beta")
    li.refresh()
    gen = li.generation
    li.generation += 1  # a publish under way
    seen: list[tuple] = []
    t = threading.Thread(target=lambda: seen.append(li.term_doc_freqs(["alpha"])))
    t.start()
    t.join(0.2)
    assert t.is_alive() and not seen
    li.generation += 1  # published
    t.join(5)
    assert seen == [(gen + 2, 1, li.global_stats("alpha")[1], [1])]
    li.close()


def test_one_trip_failure_falls_back_and_fails_over(corpus) -> None:
    s1, d1 = build(corpus)
    transport = MultiAppTransport({"live": create_shard_app(Engine(lexical=s1, docs=d1))})
    coord = Coordinator([Group(["http://live", "http://dead"])], transport=transport, cooldown_s=60)
    client = TestClient(create_app(coord))
    whole = s1.search("statin", 3)
    for _ in range(4):
        body = client.get("/search", params={"q": "statin", "k": 3}).json()
        assert [h["doc_id"] for h in body["hits"]] == [d for d, _ in whole]
    # the dead replica failed once on the one-trip path, then cooled down
    assert transport.calls.count("dead") == 1
    assert coord.counts["two_phase"] == 1 and coord.counts["one_trip"] == 3


def test_one_trip_can_be_turned_off(corpus, monkeypatch) -> None:
    transport = _two_shards(corpus)
    monkeypatch.setenv("SE_SHARDS", "http://shard1;http://shard2")
    monkeypatch.setenv("SE_COORD_ONE_TRIP", "0")
    off = Coordinator.from_env()
    assert not off.one_trip
    off.client = httpx.AsyncClient(transport=transport)
    client = TestClient(create_app(off))
    for _ in range(2):
        assert client.get("/search", params={"q": "statin"}).json()["round_trips"] == 2
    health = client.get("/health").json()
    assert health["one_trip"] is False and health["queries"]["two_phase"] == 2
    assert not off.cache
    monkeypatch.delenv("SE_COORD_ONE_TRIP")
    assert Coordinator.from_env().one_trip
