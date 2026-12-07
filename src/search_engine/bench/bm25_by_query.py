"""Per-query BM25 nDCG@10 on BEIR, for paired comparisons with SPLADE.

    uv run python -m search_engine.bench.bm25_by_query scifact nfcorpus arguana \\
        scidocs fiqa trec-covid --out bm25_by_query

The same index and ranking as ``bench/beir_bm25.py`` (whole ``title + " " +
text`` documents, k1 = 0.9, b = 0.4, exact lengths, the query id removed from
its own hits), without the timing runs. Each row's mean must equal the nDCG@10
committed in ``results/beir_bm25.json``, or the run stops. Rows carry
``ndcg@10_by_query`` in the form ``bench/compare_splade.py`` reads; the file is
marked ``"ranker": "bm25"`` so the comparison does not filter it by SPLADE's
query length (BM25 reads whole queries).
"""

from __future__ import annotations

import argparse
import json

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.evaluation import ndcg_at_k, ndcg_by_query


def run_dataset(name: str, k: int = 100) -> dict:
    d = download(name)
    queries, qrels = judged_queries(d, split_for(name))
    ix = InvertedIndex(k1=0.9, b=0.4)
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
    ix.build()
    qids = list(queries)
    hits = ix.search_batch([queries[q] for q in qids], k=k + 1)
    run = remove_query(dict(zip(qids, hits, strict=True)))
    run = {q: h[:k] for q, h in run.items()}
    return {
        "dataset": name,
        "num_docs": ix.num_docs,
        "num_queries": len(qids),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "ndcg@10_by_query": ndcg_by_query(run, qrels, 10),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out", default="bm25_by_query")
    args = ap.parse_args()
    committed = {
        r["dataset"]: r["ndcg@10"]
        for r in json.loads((RESULTS_DIR / "beir_bm25.json").read_text())["results"]
    }
    rows = []
    for name in args.datasets:
        row = run_dataset(name)
        if name in committed and abs(row["ndcg@10"] - committed[name]) > 1e-9:
            raise SystemExit(f"{name}: {row['ndcg@10']} here, {committed[name]} committed")
        row["matches_beir_bm25_json"] = name in committed
        print(f"{name}: nDCG@10 {row['ndcg@10']:.4f} over {row['num_queries']} queries")
        rows.append(row)
    payload = {"ranker": "bm25", "k1": 0.9, "b": 0.4, "machine": machine(), "results": rows}
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
