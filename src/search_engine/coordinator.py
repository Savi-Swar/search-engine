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
    ) -> None:
        self.groups = groups
        self.cooldown_s = cooldown_s
        self.client = httpx.AsyncClient(transport=transport, timeout=timeout_s)

    @classmethod
    def from_env(cls) -> Coordinator:
        spec = os.environ.get("SE_SHARDS", "")
        if not spec:
            raise RuntimeError("SE_SHARDS is not set")
        return cls(parse_shards(spec), cooldown_s=float(os.environ.get("SE_SHARD_COOLDOWN_S", "5")))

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

    async def search(self, q: str, k: int) -> dict[str, Any]:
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
