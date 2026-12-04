"""Closed-loop HTTP load generator for the serving layer.

    uv run python -m search_engine.bench.load --url http://127.0.0.1:8000 \\
        --queries data/beir/scifact/queries.jsonl --concurrency 8 --seconds 30

Drives ``/search`` with ``--concurrency`` workers, each sending the next query as
soon as the previous answer arrives, for ``--seconds`` after a warm-up. Reports
external latency percentiles (client-measured, includes HTTP and serialisation)
next to the server's own in-handler ``took_ms``, so the two numbers the design
promises are side by side. Pure Python client, single process; at a few thousand
QPS the client is the bottleneck and the report says so (``client_cpu_pct``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import httpx

from search_engine.bench.util import machine, percentiles, save


def load_queries(path: Path) -> list[str]:
    out = []
    with path.open() as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                out.append(q["text"] if isinstance(q, dict) else str(q))
    return out


async def run(
    url: str,
    queries: list[str],
    mode: str,
    k: int,
    concurrency: int,
    seconds: float,
    warmup: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    rng = random.Random(1)
    external: list[float] = []
    internal: list[float] = []
    errors = 0
    stop = time.perf_counter() + warmup + seconds
    measure_from = time.perf_counter() + warmup
    cpu0 = os.times()

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal errors
        while time.perf_counter() < stop:
            q = rng.choice(queries)
            t0 = time.perf_counter()
            try:
                r = await client.get("/search", params={"q": q, "mode": mode, "k": k})
                took = (time.perf_counter() - t0) * 1e3
                if r.status_code != 200:
                    errors += 1
                    continue
                if t0 >= measure_from:
                    external.append(took)
                    internal.append(r.json()["took_ms"])
            except httpx.HTTPError:
                errors += 1

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=url, limits=limits, timeout=30, transport=transport
    ) as client:
        t_start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        wall = time.perf_counter() - t_start - warmup
    cpu1 = os.times()
    cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    return {
        "mode": mode,
        "k": k,
        "concurrency": concurrency,
        "seconds": seconds,
        "requests": len(external),
        "errors": errors,
        "qps": len(external) / wall if wall > 0 else 0.0,
        "external_latency_ms": percentiles(external) if external else None,
        "server_took_ms": percentiles(internal) if internal else None,
        "client_cpu_pct": 100 * cpu / (wall + warmup) if wall > 0 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--queries", type=Path, required=True, help="BEIR queries.jsonl")
    ap.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--out", default="load")
    args = ap.parse_args()
    queries = load_queries(args.queries)
    health = httpx.get(f"{args.url}/health", timeout=30).json()
    info = machine()  # before the runs: afterwards the load average includes our own load
    runs = [
        asyncio.run(run(args.url, queries, args.mode, args.k, c, args.seconds, args.warmup))
        for c in args.concurrency
    ]
    payload = {"machine": info, "url": args.url, "server_health": health, "runs": runs}
    path = save(args.out, payload)
    print(
        "| concurrency | QPS | external p50 / p99 ms | server p50 / p99 ms "
        "| errors | client CPU % |"
    )
    print("|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        e, s = r["external_latency_ms"], r["server_took_ms"]
        print(
            f"| {r['concurrency']} | {r['qps']:,.0f} | {e['p50']:.2f} / {e['p99']:.2f} | "
            f"{s['p50']:.2f} / {s['p99']:.2f} | {r['errors']} | {r['client_cpu_pct']:.0f} |"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
