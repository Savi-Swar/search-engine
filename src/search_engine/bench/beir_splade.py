"""Our trained SPLADE model against our BM25 on BEIR (nDCG@10, recall@100).

    uv run python -m search_engine.bench.beir_splade scifact nfcorpus fiqa \\
        --model data/models/splade-distilbert

Corpus texts are ``title + " " + text`` as for BM25. Documents keep their
``--doc-top-k`` heaviest terms; queries keep all non-zero terms. Search is an
exact sparse dot product (``search_engine.splade.SparseIndex``). Rows merge
into ``results/beir_splade.json`` by dataset, next to the BM25 nDCG@10 of the
same dataset from ``results/beir_bm25.json``, so the delta is computed against
our committed BM25 numbers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.evaluation import ndcg_at_k, recall_at_k
from search_engine.pins import revision_for
from search_engine.splade import SparseIndex, Splade


def run_dataset(
    name: str, model: Splade, doc_top_k: int, batch: int, q_len: int = 64, k: int = 100
) -> dict:
    info = machine()
    d = download(name)
    docs = dict(iter_corpus(d))
    queries, qrels = judged_queries(d, split_for(name))
    qids = list(queries)
    ids = list(docs)
    t0 = time.perf_counter()
    dvec = model.encode([docs[i] for i in ids], batch_size=batch, top_k=doc_top_k)
    encode_s = time.perf_counter() - t0
    index = SparseIndex(ids, dvec, model.tokenizer.vocab_size)
    t0 = time.perf_counter()
    # ArguAna queries are whole arguments (median 174 words): 64 tokens keeps
    # only their start, so its scores need a longer --q-len.
    qvec = model.encode([queries[q] for q in qids], batch_size=batch, max_length=q_len)
    hits = index.search(qvec, k=k + 1)
    search_s = time.perf_counter() - t0
    run = remove_query(dict(zip(qids, hits, strict=True)))
    run = {q: h[:k] for q, h in run.items()}
    return {
        "dataset": name,
        "q_len": q_len,
        "machine": info,
        "num_docs": len(ids),
        "num_queries": len(qids),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "recall@100": recall_at_k(run, qrels, 100),
        "encode_docs_s": encode_s,
        "docs_per_s": len(ids) / encode_s if encode_s else None,
        "query_encode_and_search_s": search_s,
        "postings": index.postings,
        "mean_terms_per_doc": index.postings / max(1, len(ids)),
        "mean_terms_per_query": statistics.mean(len(x) for x in qvec.indices) if qids else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--model", default="data/models/splade-distilbert")
    ap.add_argument("--doc-top-k", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--q-len", type=int, default=64, help="query tokens kept")
    ap.add_argument("--amp", action="store_true", help="float16 encoder on CUDA")
    ap.add_argument("--out", default="beir_splade", help="results/<out>.json, merged by dataset")
    args = ap.parse_args()

    model = Splade(args.model, max_length=args.max_length, amp=args.amp)
    rows = [run_dataset(n, model, args.doc_top_k, args.batch, args.q_len) for n in args.datasets]

    bm25_path = RESULTS_DIR / "beir_bm25.json"
    bm25 = {}
    if bm25_path.exists():
        bm25 = {r["dataset"]: r["ndcg@10"] for r in json.loads(bm25_path.read_text())["results"]}
    for r in rows:
        if r["dataset"] in bm25:
            r["bm25_ndcg@10"] = bm25[r["dataset"]]
            r["delta_ndcg10_points"] = (r["ndcg@10"] - bm25[r["dataset"]]) * 100

    prev = RESULTS_DIR / f"{args.out}.json"
    if prev.exists():
        done = {r["dataset"] for r in rows}
        rows = [
            r for r in json.loads(prev.read_text())["results"] if r["dataset"] not in done
        ] + rows
    deltas = [r["delta_ndcg10_points"] for r in rows if "delta_ndcg10_points" in r]
    train = RESULTS_DIR / "splade_train.json"
    local = Path(args.model).exists()
    payload = {
        "model": str(Path(args.model)) if local else args.model,
        # a Hub checkpoint is recorded by its pinned revision; ours by its training run
        "model_revision": None if local else revision_for(args.model),
        "training": {
            k: v
            for k, v in (json.loads(train.read_text()) if train.exists() else {}).items()
            if k in ("base", "steps", "batch", "lambda_q", "lambda_d", "seconds", "generated_at")
        }
        if local
        else {},
        "doc_top_k": args.doc_top_k,
        "amp_float16": model.amp,
        "results": rows,
        "mean_delta_ndcg10_points": statistics.mean(deltas) if deltas else None,
    }
    for r in rows:
        print(
            f"{r['dataset']}: nDCG@10 {r['ndcg@10']:.4f} "
            f"(BM25 {r.get('bm25_ndcg@10', float('nan')):.4f}), "
            f"{r['mean_terms_per_doc']:.0f} terms/doc"
        )
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
