"""The demo's dense index from the embedding shards ``embed_demo`` wrote.

    uv run python -m search_engine.bench.build_demo_dense \\
        --shards data/demo/dense --docs data/demo/docs.jsonl --out data/demo

Reads every ``demo_emb_<start>_<end>.json`` record with its ``.npy`` (float16,
normalised bge-small vectors), refuses to go on unless the rows the shards
finished cover ``0:n`` exactly once and the shards agree on the corpus (same
model, dimension and sha256 of the whole id list), and checks each shard's id
checksum against the ids in ``--docs`` (the demo's ``docs.jsonl``, one
``{"_id": ...}`` per line in row order; ``--corpus`` reads them from the pinned
arXiv shards instead, for a machine without the demo directory). A range that
``embed_demo --max-seconds`` stopped and a second run finished counts as
covered. Then it builds one HNSW
over all rows and writes what ``search_engine.serve`` reads: ``dense.hnsw`` and
the row -> document id table, twice: ``dense_ids.npy`` (fixed-width bytes that
the server memory-maps, see ``search_engine.rowids``) and ``dense_ids.json``.

Before saving it measures the graph against exact search on the same vectors:
``--queries`` rows are drawn (seeded) as queries, and recall@10 is reported at
each ``--ef``. The record goes to ``results/<--name>.json``.

Memory: the vectors are held as float32 once here and once inside the index
while it builds (about 3.1 GB each for the demo's 2M rows), so this runs on a
Kaggle CPU session (``scripts/kaggle-demo-dense.sh``), not on the laptop.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.bench.embed_demo import ids_sha256
from search_engine.rowids import save_row_ids

AGREE = ("model", "dim", "dtype", "normalized", "corpus_rows", "corpus_ids_sha256")


def load_records(shards: Path) -> list[dict[str, Any]]:
    """Every shard record in ``shards`` that has rows, sorted by first row,
    with its path. A run stopped by ``--max-seconds`` before its first chunk
    leaves a record of no rows and no dimension; it is left out."""
    records = []
    for path in sorted(shards.glob("demo_emb_*.json")):
        rec = json.loads(path.read_text())
        start, end = rec["rows_done"]
        if start == end:
            continue
        rec["path"] = str(path.with_suffix(".npy"))
        records.append(rec)
    return sorted(records, key=lambda r: r["rows_done"][0])


def _stopped(rec: dict[str, Any] | None) -> str:
    """What to add to a "rows missing" message when the shard before the hole
    was stopped early: the rows it was asked for."""
    if rec is None or rec["complete"]:
        return ""
    a, b = rec["rows_requested"]
    return f" ({rec['path']} stopped at row {rec['rows_done'][1]} of {a}:{b})"


def check_cover(records: Sequence[dict[str, Any]]) -> int:
    """The row count the shards cover, or ``ValueError`` saying what is wrong:
    no shards, shards of different corpora or models, a gap or an overlap, or
    rows missing at the end.

    What counts is the rows each shard finished (``rows_done``). A run that
    ``--max-seconds`` stopped (``complete: false``) and the run that took over
    at the row it stopped at cover their range exactly once, so they pass; a
    stopped run nobody continued leaves a gap, and the message names it."""
    if not records:
        raise ValueError("no demo_emb_*.json records")
    first = records[0]
    for rec in records:
        for key in AGREE:
            if rec[key] != first[key]:
                raise ValueError(f"{rec['path']}: {key} {rec[key]!r} != {first[key]!r}")
    row = 0
    before = None
    for rec in records:
        start, end = rec["rows_done"]
        if start > row:
            raise ValueError(f"gap at row {row}: next shard starts at {start}{_stopped(before)}")
        if start < row:
            raise ValueError(f"overlap at row {row}: next shard starts at {start}")
        row, before = end, rec
    if row != first["corpus_rows"]:
        raise ValueError(
            f"shards end at row {row}, corpus has {first['corpus_rows']}{_stopped(before)}"
        )
    return row


def check_ids(records: Sequence[dict[str, Any]], ids: Sequence[str]) -> None:
    """``ValueError`` unless ``ids`` is the corpus every shard encoded."""
    if ids_sha256(ids) != records[0]["corpus_ids_sha256"]:
        raise ValueError(f"the {len(ids)} ids given are not the corpus the shards encoded")
    for rec in records:
        start, end = rec["rows_done"]
        if ids_sha256(ids[start:end]) != rec["ids_sha256"]:
            raise ValueError(f"{rec['path']}: ids of rows {start}:{end} do not match")


def assemble(records: Sequence[dict[str, Any]], n: int) -> np.ndarray:
    """All shards as one C-contiguous float32 ``(n, dim)`` array."""
    out = np.empty((n, records[0]["dim"]), dtype=np.float32)
    for rec in records:
        start, end = rec["rows_done"]
        part = np.load(rec["path"], mmap_mode="r")
        if part.shape != (end - start, out.shape[1]):
            raise ValueError(
                f"{rec['path']}: shape {part.shape}, expected {(end - start, out.shape[1])}"
            )
        out[start:end] = part
    return out


def recall(exact: Sequence[int], approx: Sequence[int], k: int) -> float:
    """Mean share of each query's exact top-k that the approximate top-k has
    (both are flat lists of ``queries * k`` row numbers)."""
    queries = len(exact) // k
    hit = sum(
        len(set(exact[q * k : (q + 1) * k]) & set(approx[q * k : (q + 1) * k]))
        for q in range(queries)
    )
    return hit / (queries * k)


def read_ids(docs: Path) -> list[str]:
    with docs.open() as f:
        return [json.loads(line)["_id"] for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, default=Path("data/demo/dense"))
    ap.add_argument("--docs", type=Path, default=Path("data/demo/docs.jsonl"))
    ap.add_argument(
        "--corpus",
        action="store_true",
        help="take the ids from the pinned arXiv shards (load_cs_abstracts), not from --docs",
    )
    ap.add_argument("--out", type=Path, default=Path("data/demo"))
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--ef", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="demo_dense_build")
    args = ap.parse_args()

    from search_engine import Hnsw
    from search_engine.bench.util import machine, save

    records = load_records(args.shards)
    n = check_cover(records)
    if args.corpus:
        from search_engine.bench.embed import load_cs_abstracts
        from search_engine.bench.embed_demo import DEMO_LIMIT

        ids, _ = load_cs_abstracts(DEMO_LIMIT, fill_other=True)
    else:
        ids = read_ids(args.docs)
    check_ids(records, ids)
    print(f"{len(records)} shards cover {n:,} rows; ids match the corpus", flush=True)

    t0 = time.perf_counter()
    data = assemble(records, n)
    load_s = time.perf_counter() - t0
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(n, size=min(args.queries, n), replace=False))
    queries = np.ascontiguousarray(data[rows])

    t0 = time.perf_counter()
    index = Hnsw(data, m=args.m, ef_construction=args.ef_construction, metric="cosine")
    build_s = time.perf_counter() - t0
    del data
    print(f"built in {build_s:.0f}s", flush=True)

    exact, _ = index.brute_force_batch(queries, k=args.k)
    sweep = []
    for ef in args.ef:
        t0 = time.perf_counter()
        approx, _ = index.search_batch(queries, k=args.k, ef=ef)
        secs = time.perf_counter() - t0
        sweep.append({"ef": ef, f"recall@{args.k}": recall(exact, approx, args.k), "seconds": secs})
        print(sweep[-1], flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "dense.hnsw"
    index.save(str(index_path))
    (args.out / "dense_ids.json").write_text(json.dumps(ids))
    save_row_ids(args.out / "dense_ids.npy", ids)
    payload = {
        "machine": machine(),
        "model": records[0]["model"],
        "dim": records[0]["dim"],
        "docs": n,
        "corpus_ids_sha256": records[0]["corpus_ids_sha256"],
        "shards": [
            {
                "rows": r["rows_done"],
                "ids_sha256": r["ids_sha256"],
                "encode_seconds": r["encode_seconds"],
            }
            for r in records
        ],
        "encode_cpu_hours": sum(r["encode_seconds"] for r in records) / 3600,
        "vectors_stored_as": "float16 in the shards, float32 in the index",
        "m": args.m,
        "ef_construction": args.ef_construction,
        "metric": "cosine",
        "assemble_seconds": load_s,
        "build_seconds": build_s,
        "index_bytes": index_path.stat().st_size,
        "ids_bytes": (args.out / "dense_ids.npy").stat().st_size,
        "memory_bytes": index.memory_bytes,
        "max_level": index.max_level,
        "unreachable_before_repair": index.unreachable_before_repair,
        "repaired": index.repaired,
        "recall_check": {
            "queries": len(rows),
            "queries_are": "indexed rows drawn with the seed, searched against all rows",
            "seed": args.seed,
            "k": args.k,
            "truth": "exact search over the same float32 vectors (brute_force_batch)",
            "sweep": sweep,
        },
    }
    path = save(args.name, payload)
    print(f"wrote {index_path} ({payload['index_bytes']:,} bytes) and {path}", flush=True)


if __name__ == "__main__":
    main()
