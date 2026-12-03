"""Embed arXiv CS abstracts with an open sentence-transformer for the ANN benchmark.

    uv run python -m search_engine.bench.embed --n 1000000 --queries 1000

Reads the parquet shards of ``gfissore/arxiv-abstracts-2021`` from
``data/arxiv/``, keeps papers whose primary category is ``cs.*``, encodes
``title + ". " + abstract`` with ``sentence-transformers/all-MiniLM-L6-v2``
(384 dimensions) and writes ``data/vectors/arxiv_cs_<n>.npy`` plus a
disjoint ``arxiv_cs_<n>.queries.npy`` and an id list.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_cs_abstracts(limit: int) -> tuple[list[str], list[str]]:
    import pyarrow.parquet as pq

    ids: list[str] = []
    texts: list[str] = []
    for shard in sorted((DATA / "arxiv").glob("*.parquet")):
        table = pq.read_table(shard, columns=["id", "title", "abstract", "categories"])
        for batch in table.to_batches(65536):
            cols = batch.to_pydict()
            for i, title, abstract, cats in zip(
                cols["id"], cols["title"], cols["abstract"], cols["categories"], strict=True
            ):
                primary = (cats[0] if isinstance(cats, list) else str(cats).split()[0]) or ""
                if not primary.startswith("cs."):
                    continue
                t = " ".join((title or "").split())
                a = " ".join((abstract or "").split())
                ids.append(str(i))
                texts.append(f"{t}. {a}" if t else a)
                if len(ids) >= limit:
                    return ids, texts
    return ids, texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-seq-length", type=int, default=256)
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    ids, texts = load_cs_abstracts(args.n + args.queries)
    print(f"loaded {len(texts):,} cs.* abstracts in {time.perf_counter() - t0:.1f}s")
    if len(texts) < args.n + args.queries:
        raise SystemExit(f"only {len(texts)} cs abstracts available")

    model = SentenceTransformer(MODEL, device=device)
    model.max_seq_length = args.max_seq_length
    t0 = time.perf_counter()
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=True,
    ).astype(np.float32)
    secs = time.perf_counter() - t0
    print(f"encoded {len(texts):,} texts in {secs:.0f}s ({len(texts) / secs:.0f}/s) on {device}")

    out = DATA / "vectors"
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"arxiv_cs_{args.n}"
    np.save(base.with_suffix(".npy"), emb[: args.n])
    np.save(base.with_name(base.name + ".queries.npy"), emb[args.n :])
    (base.with_suffix(".ids.json")).write_text(json.dumps(ids[: args.n]))
    (base.with_suffix(".meta.json")).write_text(
        json.dumps(
            {
                "model": MODEL,
                "dim": int(emb.shape[1]),
                "n": args.n,
                "queries": args.queries,
                "device": device,
                "encode_seconds": secs,
                "max_seq_length": args.max_seq_length,
            },
            indent=2,
        )
    )
    print(f"wrote {base}.npy {emb[: args.n].shape}")


if __name__ == "__main__":
    main()
