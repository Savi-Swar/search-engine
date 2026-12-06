"""Our trained SPLADE model against our BM25 on BEIR (nDCG@10, recall@100).

    uv run python -m search_engine.bench.beir_splade scifact nfcorpus fiqa \\
        --model data/models/splade-distilbert

Corpus texts are ``title + " " + text`` as for BM25. Documents keep their
``--doc-top-k`` heaviest terms; queries keep all non-zero terms. Search is an
exact sparse dot product (``search_engine.splade.SparseIndex``). Several
``--q-len`` values score the same document encoding, one row each. Rows merge
into ``results/beir_splade.json`` by (dataset, q_len), next to the BM25 nDCG@10 of the
same dataset from ``results/beir_bm25.json``, so the delta is computed against
our committed BM25 numbers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.evaluation import ndcg_at_k, ndcg_by_query, recall_at_k
from search_engine.pins import revision_for
from search_engine.splade import SparseIndex, Splade


def run_dataset(
    name: str,
    model: Splade,
    doc_top_k: int,
    batch: int,
    q_lens: tuple[int, ...] = (64,),
    k: int = 100,
) -> list[dict]:
    """One row per query length; the documents are encoded once."""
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
    return [
        _score(name, model, index, queries, qrels, qids, batch, q_len, k, info, encode_s, len(ids))
        for q_len in q_lens
    ]


def _score(name, model, index, queries, qrels, qids, batch, q_len, k, info, encode_s, n_docs):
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
        "num_docs": n_docs,
        "num_queries": len(qids),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        # per query, for paired comparisons between models (bench/compare_splade.py)
        "ndcg@10_by_query": ndcg_by_query(run, qrels, 10),
        "recall@100": recall_at_k(run, qrels, 100),
        "encode_docs_s": encode_s,
        "docs_per_s": n_docs / encode_s if encode_s else None,
        "query_encode_and_search_s": search_s,
        "postings": index.postings,
        "mean_terms_per_doc": index.postings / max(1, n_docs),
        "mean_terms_per_query": statistics.mean(len(x) for x in qvec.indices) if qids else 0,
    }


# training settings copied into each evaluation of a local checkpoint
TRAIN_KEYS = (
    "base",
    "steps",
    "batch",
    "lambda_q",
    "lambda_d",
    "q_len",
    "d_len",
    "seconds",
    "generated_at",
)


def merge_rows(old: list[dict], new: list[dict]) -> list[dict]:
    """Earlier rows, minus those the new run replaces, then the new rows. A row
    is keyed by (dataset, q_len); rows written before q_len was recorded have
    none and are replaced only by another such row."""
    done = {(r["dataset"], r.get("q_len")) for r in new}
    return [r for r in old if (r["dataset"], r.get("q_len")) not in done] + new


def commit() -> str | None:
    """The checked-out commit, or None outside a git checkout."""
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--model", default="data/models/splade-distilbert")
    ap.add_argument("--doc-top-k", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument(
        "--q-len", type=int, nargs="+", default=[64], help="query tokens kept (one row each)"
    )
    ap.add_argument("--amp", action="store_true", help="float16 encoder on CUDA")
    ap.add_argument(
        "--out", default="beir_splade", help="results/<out>.json, merged by (dataset, q_len)"
    )
    ap.add_argument(
        "--train-json", default="splade_train", help="results/<name>.json of the model's training"
    )
    args = ap.parse_args()

    model = Splade(args.model, max_length=args.max_length, amp=args.amp)
    rows = [
        row
        for n in args.datasets
        for row in run_dataset(n, model, args.doc_top_k, args.batch, tuple(args.q_len))
    ]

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
        rows = merge_rows(json.loads(prev.read_text())["results"], rows)
    by_q_len: dict[str, list[float]] = {}
    for r in rows:
        if "delta_ndcg10_points" in r:
            by_q_len.setdefault(str(r.get("q_len")), []).append(r["delta_ndcg10_points"])
    deltas = by_q_len.get(str(args.q_len[0]), [])
    train = RESULTS_DIR / f"{args.train_json}.json"
    local = Path(args.model).exists()
    payload = {
        "model": str(Path(args.model)) if local else args.model,
        # a Hub checkpoint is recorded by its pinned revision; ours by its training run
        "model_revision": None if local else revision_for(args.model),
        "training": {
            k: v
            for k, v in (json.loads(train.read_text()) if train.exists() else {}).items()
            if k in TRAIN_KEYS
        }
        if local
        else {},
        "commit": commit(),
        "doc_top_k": args.doc_top_k,
        "doc_max_length": args.max_length,
        "amp_float16": model.amp,
        "results": rows,
        # over the rows at the first --q-len (rows from before q_len was recorded are
        # left out); every query length separately below
        "mean_delta_ndcg10_points": statistics.mean(deltas) if deltas else None,
        "mean_delta_ndcg10_points_by_q_len": {q: statistics.mean(v) for q, v in by_q_len.items()},
    }
    for r in rows:
        print(
            f"{r['dataset']} (q_len {r.get('q_len')}): nDCG@10 {r['ndcg@10']:.4f} "
            f"(BM25 {r.get('bm25_ndcg@10', float('nan')):.4f}), "
            f"{r['mean_terms_per_doc']:.0f} terms/doc"
        )
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
