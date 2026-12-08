"""Dense vectors for the arXiv demo (about 2M documents), one row range at a time.

    uv run python -m search_engine.bench.embed_demo --rows 0:250000 --out out/

Reads the same papers ``build_demo --n 2000000 --fill-other`` indexes
(``load_cs_abstracts(2_000_000, fill_other=True)``: cs.* first, then the rest
of arXiv; the 2021 snapshot has 1,999,486, the ``docs`` count in
``results/demo_build.json``, which ``--n`` defaults to and the load must
match), encodes ``title + ". " + abstract`` for rows ``START:END`` with the
demo's bi-encoder (``dense.DEFAULT_MODEL``, bge-small, 384 dimensions,
normalised, no prefix on documents) and writes ``demo_emb_<START>_<END>.npy``
as float16 plus a ``.json`` record: the model, the rows encoded, the sha256 of
the ids of those rows and of the whole id list (so shards from different
machines can be checked against each other and against the local corpus), the
encode time and the machine.

``--max-seconds`` stops between chunks; the record then says how many rows
were done, and a second run with ``--rows <done>:END`` finishes the range.
Written for free Kaggle CPU sessions (``scripts/kaggle-demo-embed.sh``): the
Mac's slot is kept for the benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

DEMO_LIMIT = 2_000_000  # build_demo --n
CHUNK = 10_000
RESULTS = Path(__file__).resolve().parents[3] / "results"


def demo_docs() -> int:
    """Rows the demo indexed (``results/demo_build.json``)."""
    return int(json.loads((RESULTS / "demo_build.json").read_text())["docs"])


def parse_rows(spec: str, n: int) -> tuple[int, int]:
    """``"A:B"`` -> (A, B), checked against ``0 <= A < B <= n``."""
    a, _, b = spec.partition(":")
    start, end = int(a), int(b) if b else n
    if not 0 <= start < end <= n:
        raise ValueError(f"rows {spec!r} outside 0:{n}")
    return start, end


def shard_rows(n: int, shards: int) -> list[tuple[int, int]]:
    """Contiguous, near-equal row ranges covering ``0:n`` exactly."""
    bounds = [n * i // shards for i in range(shards + 1)]
    return [(bounds[i], bounds[i + 1]) for i in range(shards) if bounds[i] < bounds[i + 1]]


def ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def encode_rows(
    encode: Callable[[list[str]], np.ndarray],
    texts: Sequence[str],
    start: int,
    end: int,
    max_seconds: float = 0.0,
    chunk: int = CHUNK,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[np.ndarray, int, float]:
    """Encode ``texts[start:end]`` in chunks; stop between chunks once
    ``max_seconds`` (0: no limit) have passed. Returns float16 vectors for the
    rows done, the first row not done, and the encode seconds."""
    t0 = clock()
    parts: list[np.ndarray] = []
    row = start
    while row < end:
        if max_seconds and clock() - t0 >= max_seconds:
            break
        stop = min(row + chunk, end)
        parts.append(np.asarray(encode(list(texts[row:stop])), dtype=np.float16))
        row = stop
        print(f"rows {start}:{row} of {start}:{end} ({clock() - t0:.0f}s)", flush=True)
    emb = np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float16)
    return emb, row, clock() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="START:END of the demo rows")
    ap.add_argument("--n", type=int, default=None, help="default: demo_build.json docs")
    ap.add_argument("--out", type=Path, default=Path("data/demo/dense"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    args = ap.parse_args()

    from search_engine.bench.embed import load_cs_abstracts
    from search_engine.bench.util import machine
    from search_engine.dense import DEFAULT_MODEL, Encoder

    n = args.n or demo_docs()
    start, end = parse_rows(args.rows, n)
    t0 = time.perf_counter()
    ids, texts = load_cs_abstracts(DEMO_LIMIT, fill_other=True)
    if len(ids) != n:
        raise SystemExit(f"corpus has {len(ids)} rows, expected {n}")
    print(f"loaded {len(ids):,} abstracts in {time.perf_counter() - t0:.0f}s", flush=True)

    enc = Encoder(DEFAULT_MODEL)
    emb, done, secs = encode_rows(
        lambda batch: enc.encode(batch, batch_size=args.batch_size),
        texts,
        start,
        end,
        max_seconds=args.max_seconds,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"demo_emb_{start}_{done}"
    np.save(stem.with_suffix(".npy"), emb)
    record = {
        "model": DEFAULT_MODEL,
        "dim": int(emb.shape[1]) if emb.size else 0,
        "dtype": "float16",
        "normalized": True,
        "max_seq_length": 256,
        "text": "title + '. ' + abstract (load_cs_abstracts)",
        "corpus_rows": len(ids),
        "corpus_ids_sha256": ids_sha256(ids),
        "rows_requested": [start, end],
        "rows_done": [start, done],
        "complete": done == end,
        "ids_sha256": ids_sha256(ids[start:done]),
        "encode_seconds": secs,
        "docs_per_second": (done - start) / secs if secs else 0.0,
        "batch_size": args.batch_size,
        "machine": machine(),
    }
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print(f"wrote {stem}.npy {emb.shape}, {record['docs_per_second']:.1f} docs/s", flush=True)


if __name__ == "__main__":
    main()
