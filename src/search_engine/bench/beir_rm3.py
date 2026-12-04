"""BM25 + RM3 query expansion against plain BM25 on BEIR.

    uv run python -m search_engine.bench.beir_rm3 scifact nfcorpus fiqa arguana scidocs

Same index and evaluation as ``beir_bm25.py`` (``title + " " + text``,
k1 = 0.9, b = 0.4, nDCG@10 and recall@100 as trec_eval computes them). RM3
uses Anserini's defaults: 10 feedback documents, 10 expansion terms, original
query weight 0.5. Rows merge into ``results/beir_rm3.json`` by dataset; the
plain BM25 column is recomputed in the same run so both come from one index.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, percentiles, save
from search_engine.evaluation import ndcg_at_k, recall_at_k
from search_engine.rewrite import RM3


def run_dataset(name: str, fb_docs: int, fb_terms: int, weight: float, k: int = 100) -> dict:
    info = machine()
    d = download(name)
    docs = dict(iter_corpus(d))
    queries, qrels = judged_queries(d, split_for(name))
    ix = InvertedIndex()
    for i, t in docs.items():
        ix.add(i, t)
    ix.build()
    rm3 = RM3(ix, docs, fb_docs, fb_terms, weight)
    bm25_run, rm3_run, lat = {}, {}, []
    for qid, q in queries.items():
        bm25_run[qid] = ix.search(q, k + 1)
        t0 = time.perf_counter()
        rm3_run[qid] = rm3.search(q, k + 1)
        lat.append((time.perf_counter() - t0) * 1e3)
    bm25_run = {q: h[:k] for q, h in remove_query(bm25_run).items()}
    rm3_run = {q: h[:k] for q, h in remove_query(rm3_run).items()}
    out = {
        "dataset": name,
        "machine": info,
        "num_docs": len(docs),
        "num_queries": len(queries),
        "bm25": {
            "ndcg@10": ndcg_at_k(bm25_run, qrels, 10),
            "recall@100": recall_at_k(bm25_run, qrels, 100),
        },
        "rm3": {
            "ndcg@10": ndcg_at_k(rm3_run, qrels, 10),
            "recall@100": recall_at_k(rm3_run, qrels, 100),
        },
        "rm3_latency_ms": percentiles(lat),
    }
    out["delta_ndcg10_points"] = (out["rm3"]["ndcg@10"] - out["bm25"]["ndcg@10"]) * 100
    out["delta_recall100_points"] = (out["rm3"]["recall@100"] - out["bm25"]["recall@100"]) * 100
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--fb-docs", type=int, default=10)
    ap.add_argument("--fb-terms", type=int, default=10)
    ap.add_argument("--original-weight", type=float, default=0.5)
    args = ap.parse_args()
    rows = [
        run_dataset(n, args.fb_docs, args.fb_terms, args.original_weight) for n in args.datasets
    ]
    prev = RESULTS_DIR / "beir_rm3.json"
    if prev.exists():
        done = {r["dataset"] for r in rows}
        rows = [
            r for r in json.loads(prev.read_text())["results"] if r["dataset"] not in done
        ] + rows
    payload = {
        "rm3": {
            "fb_docs": args.fb_docs,
            "fb_terms": args.fb_terms,
            "original_weight": args.original_weight,
        },
        "bm25": {"k1": 0.9, "b": 0.4},
        "results": rows,
        "mean_delta_ndcg10_points": statistics.mean(r["delta_ndcg10_points"] for r in rows),
    }
    for r in rows:
        print(
            f"{r['dataset']}: BM25 {r['bm25']['ndcg@10']:.4f} RM3 {r['rm3']['ndcg@10']:.4f} "
            f"({r['delta_ndcg10_points']:+.2f}), recall@100 {r['delta_recall100_points']:+.2f}"
        )
    print(f"wrote {save('beir_rm3', payload)}")


if __name__ == "__main__":
    main()
