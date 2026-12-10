"""One-thread search speed and recall of one HNSW graph stored as float32,
float16 and int8.

    uv run python -m search_engine.bench.hnsw_storage_speed \\
        --graph data/graphs/hnsw_1000000_ac.hnsw \\
        --queries data/vectors/arxiv_cs_1000000.queries.npy \\
        --truth data/vectors/arxiv_cs_1000000.truth10.npy

Takes a saved float32 graph (checked against ``--sha256`` when given), writes
float32, float16 and int8 copies of it next to it unless they are there, and
loads each copy mapped. Each storage is warmed (every query searched once) and then timed one
query at a time on one thread at each ``--ef``. All storages run in each of
``--rounds`` rounds, in an order that rotates by one each round (f32 f16 i8,
then f16 i8 f32, ...), so drift on a shared machine falls on all of them and
no storage always runs first; each timed pass first waits for the CPU quiet gate and records it.
Recall@10 is against the exact top 10 in ``--truth`` (``bench/hnsw.py``'s
ground truth, float32 cosine). The record goes to ``results/<--name>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from pathlib import Path

import numpy as np

K = 10
STORAGES = ("f32", "f16", "i8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def copy_path(graph: Path, storage: str) -> Path:
    """Where each storage's copy goes. Float32 gets a copy too (``_f32``),
    written by this version, so all three load mapped: a version 1 graph
    would load its vectors onto the heap instead."""
    return graph.with_name(f"{graph.stem}_{storage}.hnsw")


def time_queries(index, q: np.ndarray, ef: int) -> list[float]:
    """Milliseconds for each query, searched one at a time."""
    lat = []
    for row in q:
        t = time.perf_counter()
        index.search(row, k=K, ef=ef)
        lat.append((time.perf_counter() - t) * 1e3)
    return lat


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--sha256", default=None, help="expected sha256 of --graph")
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--ef", type=int, nargs="+", default=[40, 80])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--name", default="hnsw_storage_speed_1m")
    args = ap.parse_args(argv)

    from search_engine import Hnsw
    from search_engine.bench.util import machine, percentiles, save, wait_for_quiet

    if args.sha256 and sha256_file(args.graph) != args.sha256:
        raise SystemExit(f"{args.graph}: sha256 differs from --sha256")
    q = np.ascontiguousarray(np.load(args.queries)[: args.max_queries], dtype=np.float32)
    truth = np.load(args.truth)[: len(q)]

    base = Hnsw.load(str(args.graph))
    if base.storage != "f32":
        raise SystemExit(f"{args.graph}: want a float32 graph")
    indexes = {}
    files = {}
    for s in STORAGES:
        path = copy_path(args.graph, s)
        if not path.exists():
            base.save(str(path), storage=s)
        indexes[s] = Hnsw.load(str(path))
        assert indexes[s].storage == s and indexes[s].vectors_mapped
        files[s] = {"file": path.name, "file_bytes": path.stat().st_size}
    del base

    recall = {}
    for s, index in indexes.items():
        recall[s] = {}
        for ef in args.ef:
            ids, _ = index.search_batch(q, k=K, ef=ef)
            found = np.asarray(ids).reshape(len(q), K)
            hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth, strict=True))
            recall[s][ef] = hits / truth.size
        # Warm: every query once, so the timed passes read cached pages.
        time_queries(index, q, args.ef[0])

    info = machine()
    passes = []
    for r in range(args.rounds):
        # Rotate the order each round, so no storage always runs first.
        for s in STORAGES[r % len(STORAGES) :] + STORAGES[: r % len(STORAGES)]:
            for ef in args.ef:
                gate = wait_for_quiet()
                lat = time_queries(indexes[s], q, ef)
                passes.append(
                    {
                        "round": r,
                        "storage": s,
                        "ef": ef,
                        "qps": len(lat) / (sum(lat) / 1e3),
                        "latency_ms": percentiles(lat),
                        "quiet_gate": gate,
                    }
                )
                print(s, ef, f"{passes[-1]['qps']:.0f} qps", flush=True)

    summary = []
    for s in STORAGES:
        for ef in args.ef:
            mine = [p for p in passes if p["storage"] == s and p["ef"] == ef]
            qps = [p["qps"] for p in mine]
            summary.append(
                {
                    "storage": s,
                    "ef": ef,
                    "recall@10": recall[s][ef],
                    "qps_median": statistics.median(qps),
                    "qps_min": min(qps),
                    "qps_max": max(qps),
                    "p50_ms_median": statistics.median(p["latency_ms"]["p50"] for p in mine),
                    "p99_ms_median": statistics.median(p["latency_ms"]["p99"] for p in mine),
                }
            )
    for row in summary:
        f32 = next(x for x in summary if x["storage"] == "f32" and x["ef"] == row["ef"])
        row["qps_vs_f32"] = row["qps_median"] / f32["qps_median"]
        print(row, flush=True)
    path = save(
        args.name,
        {
            "machine": info,
            "graph": {"path": str(args.graph), "sha256": args.sha256},
            "files": files,
            "queries": len(q),
            "truth": str(args.truth),
            "threads": 1,
            "warm": "each storage searched every query once before timing; files are mapped",
            "rounds": args.rounds,
            "order": "the storages' order rotates by one each round (f32 f16 i8, f16 i8 f32, ...)",
            "summary": summary,
            "passes": passes,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
