"""Recall of the demo's dense index stored as float32, float16 and int8.

    uv run python -m search_engine.bench.hnsw_storage \\
        --index data/demo/dense.hnsw --shards data/demo/dense

Draws the same seeded query rows as ``build_demo_dense`` (``--queries``,
``--seed``), reads them from the embedding shards, takes exact float32 search
over the index's own vectors as the truth (``brute_force_batch``, as the build
record does), and reports recall@k at each ``--ef`` for each ``--storage``. A
float16 or int8 copy of the index is written next to it (``dense_f16.hnsw``,
``dense_i8.hnsw``) unless it is already there; the graph is the float32 one,
only the stored vectors change. Each storage is also searched exactly over its
own stored vectors (``exact_recall@k``): the recall its values allow with the
graph search taken out. The record goes to ``results/<--name>.json``.

The ``seconds`` are batch wall times on a shared machine, not latencies: the
demo's own latency is measured over HTTP (``bench/load.py``).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.bench.build_demo_dense import check_cover, load_records, recall


def rows_from_shards(records: list[dict[str, Any]], rows: np.ndarray) -> np.ndarray:
    """The given rows as float32, read through memory maps of the shards, so
    the whole matrix is never loaded. Where two shards cover a row (a stopped
    run and the run that finished it), the later one wins, as in
    ``build_demo_dense.assemble``."""
    out = np.empty((len(rows), records[0]["dim"]), dtype=np.float32)
    for rec in records:
        start, end = rec["rows_done"]
        part = np.load(rec["path"], mmap_mode="r")
        if part.shape[0] != end - start:
            raise ValueError(f"{rec['path']}: {part.shape[0]} rows, expected {end - start}")
        hit = (rows >= start) & (rows < end)
        out[hit] = part[rows[hit] - start]
    return out


def copy_path(index: Path, storage: str) -> Path:
    return index if storage == "f32" else index.with_name(f"{index.stem}_{storage}.hnsw")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("data/demo/dense.hnsw"))
    ap.add_argument("--shards", type=Path, default=Path("data/demo/dense"))
    ap.add_argument("--storage", nargs="+", default=["f32", "f16", "i8"])
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ef", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--name", default="hnsw_storage_demo")
    args = ap.parse_args(argv)

    from search_engine import Hnsw
    from search_engine.bench.util import machine, save

    records = load_records(args.shards)
    n = check_cover(records)
    # The same draw as build_demo_dense: same generator, same call.
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(n, size=min(args.queries, n), replace=False))
    queries = np.ascontiguousarray(rows_from_shards(records, rows))

    base = Hnsw.load(str(args.index))
    if base.storage != "f32" or len(base) != n:
        raise SystemExit(f"{args.index}: want the float32 index over {n:,} rows")
    t0 = time.perf_counter()
    exact, _ = base.brute_force_batch(queries, k=args.k)
    truth_s = time.perf_counter() - t0
    print(f"exact top-{args.k} for {len(rows)} queries in {truth_s:.0f}s", flush=True)

    out = []
    for storage in args.storage:
        path = copy_path(args.index, storage)
        if not path.exists():
            t0 = time.perf_counter()
            base.save(str(path), storage=storage)
            print(f"wrote {path} in {time.perf_counter() - t0:.0f}s", flush=True)
        index = base if storage == "f32" else Hnsw.load(str(path))
        assert index.storage == storage
        # Exact search over this storage's own vectors: the recall left once
        # the graph search is taken out, i.e. what the stored values allow.
        t0 = time.perf_counter()
        own, _ = index.brute_force_batch(queries, k=args.k)
        exact_recall = recall(exact, own, args.k)
        print(f"{storage} exact recall@{args.k} {exact_recall:.4f}", flush=True)
        exact_s = time.perf_counter() - t0
        sweep = []
        for ef in args.ef:
            t0 = time.perf_counter()
            approx, _ = index.search_batch(queries, k=args.k, ef=ef)
            secs = time.perf_counter() - t0
            sweep.append(
                {"ef": ef, f"recall@{args.k}": recall(exact, approx, args.k), "seconds": secs}
            )
            print(storage, sweep[-1], flush=True)
        out.append(
            {
                "storage": storage,
                "file": path.name,
                "file_bytes": path.stat().st_size,
                "memory_bytes": index.memory_bytes,
                f"exact_recall@{args.k}": exact_recall,
                "exact_seconds": exact_s,
                "sweep": sweep,
            }
        )
        if index is not base:
            del index

    path = save(
        args.name,
        {
            "machine": machine(),
            "index": str(args.index),
            "docs": n,
            "queries": {
                "count": len(rows),
                "seed": args.seed,
                "are": "indexed rows drawn as build_demo_dense draws them, read from the shards",
            },
            "k": args.k,
            "truth": "exact search over the float32 index's own vectors (brute_force_batch)",
            "truth_seconds": truth_s,
            "storages": out,
            "seconds_are": "batch wall time on a shared machine; not a latency",
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
