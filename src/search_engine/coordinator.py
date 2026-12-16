"""Query coordinator over sharded, replicated search processes.

    SE_SHARDS="http://h1:8001,http://h1-r:8001;http://h2:8002" \\
        uv run uvicorn search_engine.coordinator:app --port 8000

``SE_SHARDS`` lists shard groups separated by ``;``; within a group, replicas
separated by ``,``. Every shard is an ordinary :mod:`search_engine.serve`
process over its slice of the corpus. A query runs in two phases:

1. ``GET /stats?q=`` on one replica of every group; the coordinator sums
   document counts, total lengths and per-term document frequencies into the
   collection statistics of the whole corpus.
2. ``GET /search?q=&k=&stats=`` on one replica of every group with those
   statistics, so every shard's BM25 scores are the numbers a single index over
   the whole corpus would give; the coordinator merges the lists by score.

Most queries need one round trip, not two. The coordinator analyzes the query
itself (the shards' analyzer, :func:`search_engine.analyze`) and keeps each
replica's document count, total length and per-term document frequencies,
tagged with the replica's ``generation``: a token made of a random epoch, drawn
when the shard's engine or live index is created, and a counter a live index
raises on every refresh and merge. It changes whenever those numbers can,
including when a shard restarts at the same address. Terms it has not seen come from
``GET /stats?terms=``; a query whose terms are all cached goes straight to
``GET /search?...&stats=&gen=`` (``SE_COORD_ONE_TRIP=0`` turns this path off,
for A/B runs), and a shard whose generation has moved on
answers 409, so a stale number never scores a hit: the coordinator drops that
replica's cache and runs the query in the two phases above. Any other answer
than a 2xx on the one-trip path (a connection error, a 5xx, a 4xx from a shard
of an older release) falls back the same way, so the two phases decide what
the caller sees.

Replicas are tried in rotation; a replica that fails (connection error, 5xx)
is skipped for ``SE_SHARD_COOLDOWN_S`` seconds and the next one is used. A
group with no reachable replica makes the query fail with 503 rather than
return a partial result silently; ``/health`` reports every replica.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from search_engine import analyze


@dataclass
class ReplicaStats:
    """One replica's collection statistics at one generation; ``df`` holds the
    terms seen so far."""

    generation: str
    num_docs: int
    total_len: int
    df: dict[str, int]


class _Fallback(Exception):
    """The one-trip path could not answer; run the two phases."""


@dataclass
class Group:
    replicas: list[str]
    down_until: dict[str, float] = field(default_factory=dict)
    _rr: int = 0

    def candidates(self, now: float) -> list[str]:
        """Replicas to try, in order: healthy ones first, rotating."""
        n = len(self.replicas)
        order = [self.replicas[(self._rr + i) % n] for i in range(n)]
        self._rr = (self._rr + 1) % n
        healthy = [r for r in order if self.down_until.get(r, 0.0) <= now]
        cooling = [r for r in order if r not in healthy]
        return healthy + cooling


def parse_shards(spec: str) -> list[Group]:
    groups = []
    for g in spec.split(";"):
        reps = [r.strip().rstrip("/") for r in g.split(",") if r.strip()]
        if reps:
            groups.append(Group(reps))
    return groups


class Coordinator:
    def __init__(
        self,
        groups: list[Group],
        transport: httpx.AsyncBaseTransport | None = None,
        cooldown_s: float = 5.0,
        timeout_s: float = 10.0,
        cache_terms: int = 1_000_000,
        one_trip: bool = True,
    ) -> None:
        self.groups = groups
        self.groups_of = {r: g for g in groups for r in g.replicas}
        self.cooldown_s = cooldown_s
        self.client = httpx.AsyncClient(transport=transport, timeout=timeout_s)
        # per replica; a replica's terms are dropped when they pass cache_terms
        self.cache: dict[str, ReplicaStats] = {}
        self.cache_terms = cache_terms
        self.one_trip = one_trip
        self.counts = {"one_trip": 0, "two_phase": 0, "stale": 0, "stats_fetches": 0}

    @classmethod
    def from_env(cls) -> Coordinator:
        spec = os.environ.get("SE_SHARDS", "")
        if not spec:
            raise RuntimeError("SE_SHARDS is not set")
        return cls(
            parse_shards(spec),
            cooldown_s=float(os.environ.get("SE_SHARD_COOLDOWN_S", "5")),
            one_trip=os.environ.get("SE_COORD_ONE_TRIP", "1") != "0",
        )

    async def call(self, group: Group, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET ``path`` on the first replica of ``group`` that answers."""
        now = time.monotonic()
        last: Exception | None = None
        for replica in group.candidates(now):
            try:
                r = await self.client.get(replica + path, params=params)
                if r.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"{r.status_code} from {replica}", request=r.request, response=r
                    )
                if r.status_code >= 400:
                    raise HTTPException(r.status_code, r.text)
                group.down_until.pop(replica, None)
                return r.json()
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                group.down_until[replica] = time.monotonic() + self.cooldown_s
                last = exc
        raise HTTPException(503, f"no replica answered for {group.replicas}: {last}")

    async def _get(self, replica: str, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET on one replica for the one-trip path. Every answer but a 2xx
        drops the replica's cache and falls back to the two phases: 409 means
        its statistics moved on; a connection error or 5xx also marks it down,
        so the fallback skips it; any other 4xx (a shard of an older release, a
        query the shard refuses) is left to the two phases to answer."""
        try:
            r = await self.client.get(replica + path, params=params)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            self._drop(replica, down=True)
            raise _Fallback(str(exc)) from exc
        if r.status_code == 409:
            self._drop(replica, down=False)
            self.counts["stale"] += 1
            raise _Fallback("stale statistics")
        if r.status_code >= 300:
            self._drop(replica, down=r.status_code >= 500)
            raise _Fallback(f"{r.status_code} from {replica}")
        return r.json()

    def _drop(self, replica: str, down: bool) -> None:
        self.cache.pop(replica, None)
        if down:
            self.groups_of[replica].down_until[replica] = time.monotonic() + self.cooldown_s

    async def replica_stats(self, replica: str, terms: list[str]) -> ReplicaStats:
        """The replica's statistics covering ``terms``, from the cache when it
        has them all; a new generation replaces everything cached."""
        c = self.cache.get(replica)
        missing = terms if c is None else [t for t in terms if t not in c.df]
        if c is not None and not missing:
            return c
        body = await self._get(replica, "/stats", {"terms": json.dumps(missing)})
        self.counts["stats_fetches"] += 1
        gen = str(body["generation"])
        if c is None or gen != c.generation:
            if c is not None and len(missing) < len(terms):
                # the cached terms are of the old generation too
                body = await self._get(replica, "/stats", {"terms": json.dumps(terms)})
                self.counts["stats_fetches"] += 1
                gen = str(body["generation"])
            c = ReplicaStats(gen, int(body["num_docs"]), int(body["total_len"]), {})
        elif len(c.df) + len(missing) > self.cache_terms:
            c.df = {t: c.df[t] for t in terms if t in c.df}
        c.df.update({t: int(n) for t, n in body["df"].items()})
        self.cache[replica] = c
        return c

    async def search(self, q: str, k: int) -> dict[str, Any]:
        if not self.one_trip:
            out = await self.search_two_phase(q, k)
            self.counts["two_phase"] += 1
            return out
        try:
            out = await self.search_one_trip(q, k)
            self.counts["one_trip"] += 1
            return out
        except _Fallback:
            out = await self.search_two_phase(q, k)
            self.counts["two_phase"] += 1
            return out

    async def search_one_trip(self, q: str, k: int) -> dict[str, Any]:
        """Cached statistics, one ``/search`` per group (plus ``/stats`` for
        terms not yet cached): the first replica each group offers."""
        t0 = time.perf_counter()
        terms = list(dict.fromkeys(analyze(q)))
        now = time.monotonic()
        picks = [g.candidates(now)[0] for g in self.groups]
        fetched = [r for r in picks if self._needs_fetch(r, terms)]
        stats = await asyncio.gather(*(self.replica_stats(r, terms) for r in picks))
        merged = {
            "num_docs": sum(s.num_docs for s in stats),
            "total_len": sum(s.total_len for s in stats),
            "df": {t: sum(s.df[t] for s in stats) for t in terms},
        }
        t_stats = time.perf_counter()
        base = {"q": q, "k": k, "mode": "bm25", "stats": json.dumps(merged)}
        results = await asyncio.gather(
            *(
                self._get(r, "/search", {**base, "gen": s.generation})
                for r, s in zip(picks, stats, strict=True)
            )
        )
        for r in picks:
            self.groups_of[r].down_until.pop(r, None)
        return self._merge(q, k, merged, results, t0, t_stats, 2 if fetched else 1)

    def _needs_fetch(self, replica: str, terms: list[str]) -> bool:
        c = self.cache.get(replica)
        return c is None or any(t not in c.df for t in terms)

    async def search_two_phase(self, q: str, k: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        stats = await asyncio.gather(*(self.call(g, "/stats", {"q": q}) for g in self.groups))
        df: dict[str, int] = {}
        for s in stats:
            for term, n in s["df"].items():
                df[term] = df.get(term, 0) + int(n)
        merged = {
            "num_docs": sum(int(s["num_docs"]) for s in stats),
            "total_len": sum(int(s["total_len"]) for s in stats),
            "df": df,
        }
        t_stats = time.perf_counter()
        params = {"q": q, "k": k, "mode": "bm25", "stats": json.dumps(merged)}
        results = await asyncio.gather(*(self.call(g, "/search", params) for g in self.groups))
        return self._merge(q, k, merged, results, t0, t_stats, 2)

    def _merge(
        self,
        q: str,
        k: int,
        merged: dict[str, Any],
        results: list[dict[str, Any]],
        t0: float,
        t_stats: float,
        round_trips: int,
    ) -> dict[str, Any]:
        hits: list[dict[str, Any]] = []
        for shard_no, r in enumerate(results):
            for h in r["hits"]:
                hits.append({**h, "shard": shard_no})
        hits.sort(key=lambda h: (-h["score"], h["doc_id"]))
        return {
            "query": q,
            "k": k,
            "hits": hits[:k],
            "shards": len(self.groups),
            "corpus_docs": merged["num_docs"],
            "stats_ms": (t_stats - t0) * 1e3,
            "round_trips": round_trips,
            "shard_took_ms_max": max(r["took_ms"] for r in results),
            "took_ms": (time.perf_counter() - t0) * 1e3,
        }

    async def health(self) -> dict[str, Any]:
        out = []
        for gi, g in enumerate(self.groups):
            for replica in g.replicas:
                try:
                    r = await self.client.get(replica + "/health")
                    ok = r.status_code == 200
                    body = r.json() if ok else {}
                except (httpx.HTTPError, httpx.InvalidURL):
                    ok, body = False, {}
                out.append(
                    {
                        "group": gi,
                        "replica": replica,
                        "up": ok,
                        "docs": body.get("lexical_docs"),
                        "cooling_down": g.down_until.get(replica, 0.0) > time.monotonic(),
                    }
                )
        groups_up = len({o["group"] for o in out if o["up"]})
        return {
            "status": "ok" if groups_up == len(self.groups) else "degraded",
            "one_trip": self.one_trip,
            "queries": dict(self.counts),
            "groups": len(self.groups),
            "groups_up": groups_up,
            "replicas": out,
        }


class ShardHit(BaseModel):
    doc_id: str
    score: float
    title: str = ""
    snippet: str = ""
    shard: int


class CoordinatedResponse(BaseModel):
    query: str
    k: int
    hits: list[ShardHit]
    shards: int
    corpus_docs: int
    stats_ms: float
    round_trips: int
    shard_took_ms_max: float
    took_ms: float


def create_app(coordinator: Coordinator | None = None) -> FastAPI:
    app = FastAPI(title="search-engine coordinator", version="0.1.0")
    state: dict[str, Coordinator] = {}

    def get() -> Coordinator:
        if "c" not in state:
            state["c"] = coordinator or Coordinator.from_env()
        return state["c"]

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return await get().health()

    @app.get("/search", response_model=CoordinatedResponse)
    async def search(q: str, k: int = 10) -> dict[str, Any]:
        if not 1 <= k <= 1000:
            raise HTTPException(400, "k must be in 1..1000")
        return await get().search(q, k)

    return app


app = create_app()
