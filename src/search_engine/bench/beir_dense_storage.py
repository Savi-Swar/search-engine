"""BEIR nDCG@10 of the dense retriever with its vectors stored as float32,
float16 and int8.

    uv run python -m search_engine.bench.beir_dense_storage scifact nfcorpus fiqa

For each dataset: one HNSW over the cached ``bge-small-en-v1.5`` corpus
embeddings (``data/embeddings``, written by ``beir_hybrid``; encoded here if
missing), built once in float32, then saved and loaded again as float16 and
int8, so all three share one graph and differ only in the stored vectors.
The same query embeddings search each copy (``k = 100``, ``ef = 256``, as in
``beir_hybrid``). Reports nDCG@10 and recall@100 per storage, the per-query
nDCG@10 for paired comparisons, and how much of each top 10 matches float32's.
The record goes to ``results/<--out>.json``.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.beir_bm25 import remove_query
from search_engine.evaluation import ndcg_at_k, ndcg_by_query, recall_at_k

STORAGES = ("f32", "f16", "i8")


def top10_overlap(a: dict[str, list], b: dict[str, list]) -> float:
    """Mean share of each query's top 10 in ``a`` that is also in ``b``'s."""
    shares = []
    for q, hits in a.items():
        mine = {d for d, _ in hits[:10]}
        theirs = {d for d, _ in b.get(q, [])[:10]}
        if mine:
            shares.append(len(mine & theirs) / len(mine))
    return sum(shares) / len(shares) if shares else 0.0


def run_dataset(name: str, enc, data: Path, k: int = 100, ef: int = 256) -> dict:
    from search_engine import Hnsw
    from search_engine.dense import DEFAULT_MODEL, encode_corpus_cached

    d = download(name, root=data / "beir")
    docs = dict(iter_corpus(d))
    ids = list(docs)
    queries, qrels = judged_queries(d)
    qids = list(queries)
    emb = encode_corpus_cached(
        enc, docs, data / "embeddings" / f"{name}.{DEFAULT_MODEL.replace('/', '_')}.npy"
    )
    qemb = enc.encode([queries[q] for q in qids], query=True)
    base = Hnsw(emb, m=16, ef_construction=200, metric="cosine")
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for storage in STORAGES:
            path = Path(tmp) / f"{storage}.hnsw"
            base.save(str(path), storage=storage)
            index = Hnsw.load(str(path))
            assert index.storage == storage
            found, dists = index.search_batch(qemb, k=k + 1, ef=ef)
            run = {}
            for r, q in enumerate(qids):
                row = []
                for j in range(k + 1):
                    i = found[r * (k + 1) + j]
                    if i != 2**32 - 1:
                        row.append((ids[i], 1.0 - dists[r * (k + 1) + j]))
                run[q] = row
            runs[storage] = remove_query(run)
    return {
        "dataset": name,
        "docs": len(docs),
        "queries": len(qids),
        "ndcg@10": {s: ndcg_at_k(r, qrels, 10) for s, r in runs.items()},
        "recall@100": {s: recall_at_k(r, qrels, 100) for s, r in runs.items()},
        "top10_overlap_with_f32": {s: top10_overlap(runs["f32"], r) for s, r in runs.items()},
        "ndcg@10_by_query": {s: ndcg_by_query(r, qrels, 10) for s, r in runs.items()},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "data",
        help="holds beir/ and embeddings/",
    )
    ap.add_argument("--out", default="beir_dense_storage")
    args = ap.parse_args(argv)

    from search_engine.bench.util import machine, save
    from search_engine.dense import DEFAULT_MODEL, Encoder

    enc = Encoder(DEFAULT_MODEL)
    results = []
    for name in args.datasets:
        r = run_dataset(name, enc, args.data)
        results.append(r)
        n = r["ndcg@10"]
        print(
            f"{name}: nDCG@10 f32 {n['f32']:.4f}  f16 {n['f16']:.4f}  i8 {n['i8']:.4f}",
            flush=True,
        )
    path = save(
        args.out,
        {
            "machine": machine(),
            "bi_encoder": DEFAULT_MODEL,
            "hnsw": {"m": 16, "ef_construction": 200, "ef": 256, "k": 100, "metric": "cosine"},
            "graph": "one float32 build per dataset; the float16 and int8 copies are that "
            "index saved and loaded again, so only the stored vectors differ",
            "results": results,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
