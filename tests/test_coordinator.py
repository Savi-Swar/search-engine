"""The coordinator over two in-process shards must return the scores a single
index over the whole corpus gives, and fail over between replicas."""

from __future__ import annotations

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
