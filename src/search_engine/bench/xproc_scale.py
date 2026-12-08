"""The coordinator across real processes on one machine: QPS and p99 by shard count.

    uv run python -m search_engine.bench.xproc_scale nq --shards 2 4

Builds a BM25 index over the whole BEIR corpus and, for every shard count S,
S indexes over a round-robin split of it (document i goes to shard i mod S).
Then, one layout at a time, it starts real processes on this machine:

- ``single``: one ``search_engine.serve`` process over the whole index, queried
  directly (the baseline, and the reference for the correctness check);
- ``coordinator x S``: S ``serve`` processes, one per shard, behind one
  ``search_engine.coordinator`` process (two HTTP round trips per query:
  ``/stats`` then ``/search`` on every shard). S = 1 isolates what the
  coordinator itself costs.

For every coordinated layout it first checks ``--check`` queries against the
single process (same document ids in the same order, scores equal to 1e-4),
then drives it with ``bench.load`` at each ``--concurrency`` for ``--seconds``.
Every process, and the load generator, share this one machine's cores: this
is single-machine, multi-process scaling, not a cluster.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench.load import run as load_run
from search_engine.bench.util import machine, save

DATA = Path(__file__).resolve().parents[3] / "data" / "xproc"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def shard_of(i: int, shards: int) -> int:
    """Round-robin: document number i goes to shard i mod S."""
    return i % shards


def build_indexes(docs: list[tuple[str, str]], shard_counts: list[int], out: Path) -> dict:
    """The whole index and every S-way split, saved under ``out``; build seconds and bytes."""
    out.mkdir(parents=True, exist_ok=True)
    info: dict[str, dict] = {}
    layouts = [(1, 0)] + [(s, j) for s in shard_counts for j in range(s)]
    for s, j in layouts:
        name = "whole" if s == 1 else f"s{s}_{j}"
        t0 = time.perf_counter()
        ix = InvertedIndex()
        for i, (doc_id, text) in enumerate(docs):
            if s == 1 or shard_of(i, s) == j:
                ix.add(doc_id, text)
        ix.build()
        path = out / f"{name}.idx"
        ix.save(str(path))
        info[name] = {
            "docs": ix.num_docs,
            "build_save_s": time.perf_counter() - t0,
            "bytes": path.stat().st_size,
        }
        del ix
        print(f"built {name}: {info[name]}", flush=True)
    return info


class Procs:
    """Child processes of one layout; all stopped on exit."""

    def __init__(self) -> None:
        self.procs: list[subprocess.Popen] = []

    def start(self, app: str, env: dict[str, str]) -> str:
        port = free_port()
        p = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "warning"],
            env={**os.environ, **env},
        )
        self.procs.append(p)
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> Procs:
        return self

    def __exit__(self, *exc: object) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


def wait_healthy(url: str, timeout: float = 900) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} not healthy after {timeout:.0f}s")


def same_results(a: list[dict], b: list[dict], tol: float = 1e-4) -> bool:
    return [h["doc_id"] for h in a] == [h["doc_id"] for h in b] and all(
        abs(x["score"] - y["score"]) <= tol for x, y in zip(a, b, strict=True)
    )


def check(ref: str, url: str, queries: list[str], k: int) -> dict:
    agree = 0
    with httpx.Client(timeout=60) as c:
        for q in queries:
            a = c.get(f"{ref}/search", params={"q": q, "k": k, "mode": "bm25"}).json()["hits"]
            b = c.get(f"{url}/search", params={"q": q, "k": k}).json()["hits"]
            agree += same_results(a, b)
    return {"queries": len(queries), "identical_top_k": agree}


def measure(url: str, queries: list[str], args: argparse.Namespace) -> list[dict]:
    rows = []
    for c in args.concurrency:
        r = asyncio.run(load_run(url, queries, "bm25", args.k, c, args.seconds, args.warmup))
        print(
            f"  c={c}: {r['qps']:.0f} qps, p99 {r['external_latency_ms']['p99']:.1f} ms, "
            f"errors {r['errors']}",
            flush=True,
        )
        rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true", help="keep the built indexes")
    args = ap.parse_args()

    d = download(args.dataset)
    t0 = time.perf_counter()
    docs = list(iter_corpus(d))
    load_s = time.perf_counter() - t0
    queries = list(load_queries(d).values())
    work = args.work_dir / args.dataset
    builds = build_indexes(docs, args.shards, work)
    del docs

    layouts = []
    with Procs() as ref_procs:
        ref = ref_procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")}
        )
        ready = wait_healthy(ref)
        print(f"single: ready in {ready:.0f}s", flush=True)
        layouts.append(
            {"layout": "single", "shards": 0, "ready_s": ready, "load": measure(ref, queries, args)}
        )
        for s in [1, *args.shards]:
            names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
            with Procs() as procs:
                urls = [
                    procs.start(
                        "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / f"{n}.idx")}
                    )
                    for n in names
                ]
                ready = max(wait_healthy(u) for u in urls)
                coord = procs.start("search_engine.coordinator:app", {"SE_SHARDS": ";".join(urls)})
                wait_healthy(coord)
                print(f"coordinator x {s}: ready in {ready:.0f}s", flush=True)
                agree = check(ref, coord, queries[: args.check], args.k)
                print(f"  check: {agree}", flush=True)
                layouts.append(
                    {
                        "layout": f"coordinator x {s}",
                        "shards": s,
                        "ready_s": ready,
                        "check": agree,
                        "load": measure(coord, queries, args),
                    }
                )
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)

    payload = {
        "machine": machine(),
        "cpus": os.cpu_count(),
        "where": os.environ.get("SE_WHERE", "local"),
        "scope": "single machine, multi-process: every server, the coordinator and the "
        "load generator share this machine's cores",
        "dataset": args.dataset,
        "corpus_load_s": load_s,
        "queries": len(queries),
        "k": args.k,
        "split": "round-robin by document number (i mod S)",
        "builds": builds,
        "layouts": layouts,
    }
    path = save(f"xproc_scale_{args.dataset}", payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
