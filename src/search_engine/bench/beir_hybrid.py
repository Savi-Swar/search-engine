"""BM25 vs dense vs hybrid fusion vs hybrid + cross-encoder rerank on BEIR.

    uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa

Dense retrieval encodes the corpus with ``BAAI/bge-small-en-v1.5`` and
searches our HNSW (ef = 256, k = 100). Fusion is RRF (k = 60) over the BM25
and dense top-100 lists. The reranker is the zero-shot
``cross-encoder/ms-marco-MiniLM-L-6-v2`` over the fused top-100. All four
runs are scored with our trec_eval-compatible nDCG@10. Embeddings are cached
in ``data/embeddings`` so the run is repeatable.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import machine, save
from search_engine.dense import DEFAULT_MODEL, DenseIndex, Encoder, encode_corpus_cached
from search_engine.evaluation import ndcg_at_k, recall_at_k
from search_engine.fusion import rrf

DATA = Path(__file__).resolve().parents[3] / "data"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank(model, queries: dict[str, str], docs: dict[str, str], run, depth: int = 100):
    out = {}
    for qid, ranked in run.items():
        cands = [d for d, _ in ranked[:depth]]
        if not cands:
            out[qid] = []
            continue
        scores = model.predict([(queries[qid], docs[d]) for d in cands], batch_size=64)
        out[qid] = sorted(zip(cands, map(float, scores), strict=True), key=lambda x: -x[1])
    return out


def run_dataset(name: str, enc: Encoder, reranker, k: int = 100) -> dict:
    d = download(name)
    docs = dict(iter_corpus(d))
    queries, qrels = judged_queries(d)
    qids = list(queries)
    texts = [queries[q] for q in qids]

    ix = InvertedIndex()
    for doc_id, text in docs.items():
        ix.add(doc_id, text)
    ix.build()
    bm25 = remove_query(dict(zip(qids, ix.search_batch(texts, k=k + 1), strict=True)))

    t0 = time.perf_counter()
    emb = encode_corpus_cached(
        enc, docs, DATA / "embeddings" / f"{name}.{DEFAULT_MODEL.replace('/', '_')}.npy"
    )
    encode_s = time.perf_counter() - t0
    dense_ix = DenseIndex(list(docs), emb)
    qemb = enc.encode(texts, query=True)
    dense = remove_query(dict(zip(qids, dense_ix.search_batch(qemb, k=k + 1, ef=256), strict=True)))

    fused = {q: rrf([bm25[q], dense[q]], k=60)[:k] for q in qids}

    t0 = time.perf_counter()
    reranked = rerank(reranker, queries, docs, fused, depth=k)
    rerank_s = time.perf_counter() - t0
    reranked_bm25 = rerank(reranker, queries, docs, bm25, depth=k)

    runs = {
        "bm25": bm25,
        "dense": dense,
        "rrf": fused,
        "rrf+rerank": reranked,
        "bm25+rerank": reranked_bm25,
    }
    return {
        "dataset": name,
        "num_docs": len(docs),
        "num_queries": len(qids),
        "ndcg@10": {n: ndcg_at_k(r, qrels, 10) for n, r in runs.items()},
        "recall@100": {n: recall_at_k(r, qrels, 100) for n, r in runs.items()},
        "encode_seconds": encode_s,
        "rerank_seconds": rerank_s,
    }


def markdown(results: list[dict]) -> str:
    cols = ["bm25", "dense", "rrf", "bm25+rerank", "rrf+rerank"]
    lines = [
        "| Dataset | BM25 | Dense (bge-small, our HNSW) | RRF(BM25, dense) | BM25 + rerank "
        "| RRF + rerank | Best delta over BM25 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        n = r["ndcg@10"]
        best = max(n[c] for c in cols[1:])
        lines.append(
            f"| {r['dataset']} | "
            + " | ".join(f"{n[c]:.4f}" for c in cols)
            + f" | {(best - n['bm25']) * 100:+.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    args = ap.parse_args()
    from sentence_transformers import CrossEncoder

    enc = Encoder()
    reranker = CrossEncoder(RERANKER, max_length=512, device=enc.model.device)
    results = [run_dataset(n, enc, reranker) for n in args.datasets]
    payload = {
        "machine": machine(),
        "bi_encoder": DEFAULT_MODEL,
        "reranker": RERANKER,
        "fusion": "rrf k=60 over top-100 lists",
        "results": results,
    }
    path = save("beir_hybrid", payload)
    print(markdown(results))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
