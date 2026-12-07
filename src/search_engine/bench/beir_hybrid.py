"""BM25 vs dense vs hybrid fusion vs hybrid + cross-encoder rerank on BEIR.

    uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa

Dense retrieval encodes the corpus with ``BAAI/bge-small-en-v1.5`` and
searches our HNSW (ef = 256, k = 100). Fusion is RRF (k = 60) over the BM25
and dense top-100 lists. The reranker is the zero-shot
``cross-encoder/ms-marco-MiniLM-L-6-v2`` over the fused top-100. All four
runs are scored with our trec_eval-compatible nDCG@10. Embeddings are cached
in ``data/embeddings`` so the run is repeatable.

With ``--splade DIR`` a third retriever joins: a trained SPLADE checkpoint
scored through our sparse index (documents at 256 tokens, 256 terms kept,
queries at 64 tokens). ``rrf3`` fuses BM25, SPLADE and dense; ``rrf3+rerank``
reranks it one query at a time, so per-query latency is recorded. Every run
keeps per-query nDCG@10, and ``--out`` also writes paired bootstrap
comparisons (``bench/compare_splade.compare``) of the fused runs against the
best single retriever (highest mean nDCG@10 over the datasets).

    uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus arguana \\
        scidocs fiqa trec-covid --splade data/models/abl-d256 --out hybrid_phase_a
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, percentiles, save
from search_engine.dense import DEFAULT_MODEL, DenseIndex, Encoder, encode_corpus_cached
from search_engine.evaluation import ndcg_at_k, ndcg_by_query, recall_at_k
from search_engine.fusion import rrf

DATA = Path(__file__).resolve().parents[3] / "data"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank(model, queries: dict[str, str], docs: dict[str, str], run, depth: int = 100, times=None):
    """Rerank each query's top ``depth``; with ``times`` (a list), append each
    query's wall time in milliseconds."""
    out = {}
    for qid, ranked in run.items():
        t0 = time.perf_counter()
        cands = [d for d, _ in ranked[:depth]]
        if not cands:
            out[qid] = []
            continue
        scores = model.predict([(queries[qid], docs[d]) for d in cands], batch_size=64)
        out[qid] = sorted(zip(cands, map(float, scores), strict=True), key=lambda x: -x[1])
        if times is not None:
            times.append((time.perf_counter() - t0) * 1e3)
    return out


def splade_run(splade, name: str, docs: dict[str, str], texts, qids, k: int, q_len: int, top_k):
    """SPLADE top-k through our sparse index; document vectors cached per
    dataset and checkpoint so a rerun does not re-encode."""
    import hashlib

    import numpy as np

    from search_engine.bench.beir_splade import _flat, _unflat, _weights_sha256
    from search_engine.splade import SparseIndex

    # Keyed on the weights, so a retrained checkpoint at the same path re-encodes.
    model_dir = Path(splade.model.name_or_path)
    weights = _weights_sha256(model_dir) if model_dir.is_dir() else None
    tag = (weights or hashlib.sha256(str(model_dir.resolve()).encode()).hexdigest())[:12]
    cache = DATA / "splade_cache" / f"{name}.{tag}.d{splade.max_length}.k{top_k}.npz"
    ids = list(docs)
    t0 = time.perf_counter()
    if cache.exists():
        dvec = _unflat(np.load(cache), "")
    else:
        dvec = splade.encode([docs[i] for i in ids], batch_size=32, top_k=top_k)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **_flat(dvec))
    encode_s = time.perf_counter() - t0
    qvec = splade.encode(texts, batch_size=32, max_length=q_len)
    index = SparseIndex(ids, dvec, splade.tokenizer.vocab_size)
    run = remove_query(dict(zip(qids, index.search(qvec, k=k + 1), strict=True)))
    return {q: h[:k] for q, h in run.items()}, encode_s


def run_dataset(
    name: str, enc: Encoder, reranker, k: int = 100, splade=None, q_len: int = 64, top_k=256
) -> dict:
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
    extra: dict = {}
    if splade is not None:
        sp, sp_s = splade_run(splade, name, docs, texts, qids, k, q_len, top_k)
        fused3 = {q: rrf([bm25[q], sp[q], dense[q]], k=60)[:k] for q in qids}
        lat: list[float] = []
        reranked3 = rerank(reranker, queries, docs, fused3, depth=k, times=lat)
        runs.update({"splade": sp, "rrf3": fused3, "rrf3+rerank": reranked3})
        extra = {
            "splade_encode_seconds": sp_s,
            "rerank_latency_ms": percentiles(lat),
            "ndcg@10_by_query": {n: ndcg_by_query(r, qrels, 10) for n, r in runs.items()},
        }
    return {
        "dataset": name,
        "num_docs": len(docs),
        "num_queries": len(qids),
        "ndcg@10": {n: ndcg_at_k(r, qrels, 10) for n, r in runs.items()},
        "recall@100": {n: recall_at_k(r, qrels, 100) for n, r in runs.items()},
        "encode_seconds": encode_s,
        "rerank_seconds": rerank_s,
        **extra,
    }


def comparisons(results: list[dict]) -> dict:
    """Paired bootstrap of each fused run against the best single retriever
    (the one with the highest mean nDCG@10 over these datasets)."""
    from statistics import mean

    from search_engine.bench.compare_splade import compare

    singles = ("bm25", "splade", "dense")
    best = max(singles, key=lambda n: mean(r["ndcg@10"][n] for r in results))

    def view(run: str) -> dict:
        return {
            "results": [
                {
                    "dataset": r["dataset"],
                    "ndcg@10": r["ndcg@10"][run],
                    "ndcg@10_by_query": r["ndcg@10_by_query"][run],
                }
                for r in results
            ]
        }

    out = {"best_single": best}
    for cand in ("rrf3", "rrf3+rerank", "rrf"):
        out[f"{cand}_vs_{best}"] = compare(view(best), view(cand), q_len=None)
    out["rrf3+rerank_vs_rrf3"] = compare(view("rrf3"), view("rrf3+rerank"), q_len=None)
    return out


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


def code_commit() -> str:
    """HEAD of the checkout this module runs from, with ``-dirty`` when tracked
    source files differ from it (results files do not count)."""
    import subprocess

    root = Path(__file__).resolve().parents[3]

    def git(*a: str) -> str:
        r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    head = git("rev-parse", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "src", "crates")
    return head + ("-dirty" if dirty else "")


def run_resumable(partial: Path, settings: dict, datasets: list[str], run_one) -> list[dict]:
    """Run ``run_one(name)`` per dataset, keeping each finished row in
    ``partial`` so a stopped run picks up where it left off. Saved rows are
    reused only when their settings (which include the code commit) equal
    these; otherwise every dataset is recomputed."""
    done: dict[str, dict] = {}
    if partial.exists():
        old = json.loads(partial.read_text())
        if old.get("settings") == settings:
            done = {r["dataset"]: r for r in old["results"]}
    for n in datasets:
        if n in done:
            print(f"{n}: kept from {partial.name}")
            continue
        done[n] = run_one(n)
        partial.write_text(json.dumps({"settings": settings, "results": list(done.values())}))
        print(f"{n}: done, kept in {partial.name}", flush=True)
    return [done[n] for n in datasets]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--splade", type=Path, default=None, help="trained SPLADE checkpoint dir")
    ap.add_argument("--splade-doc-len", type=int, default=256)
    ap.add_argument("--splade-q-len", type=int, default=64)
    ap.add_argument("--splade-top-k", type=int, default=256)
    ap.add_argument("--out", default="beir_hybrid")
    args = ap.parse_args()
    from sentence_transformers import CrossEncoder

    enc = Encoder()
    reranker = CrossEncoder(RERANKER, max_length=512, device=enc.model.device)
    splade = None
    extra: dict = {}
    if args.splade:
        from search_engine.bench.beir_splade import _weights_sha256
        from search_engine.splade import Splade

        splade = Splade(str(args.splade), max_length=args.splade_doc_len)
        extra["splade"] = {
            "model_sha256": _weights_sha256(args.splade),
            "doc_max_length": args.splade_doc_len,
            "q_len": args.splade_q_len,
            "doc_top_k": args.splade_top_k,
            "amp_float16": splade.amp,
            "device": str(splade.device),
        }
        extra["fusion3"] = "rrf k=60 over the BM25, SPLADE and dense top-100 lists"
    settings = {
        "bi_encoder": DEFAULT_MODEL,
        "reranker": RERANKER,
        "code_commit": code_commit(),
        **extra,
    }

    def run_one(n: str) -> dict:
        row = run_dataset(
            n, enc, reranker, splade=splade, q_len=args.splade_q_len, top_k=args.splade_top_k
        )
        row["machine"] = machine()
        return row

    partial = RESULTS_DIR / f"{args.out}.partial.json"
    results = run_resumable(partial, settings, args.datasets, run_one)
    payload = {
        "machine": machine(),
        "bi_encoder": DEFAULT_MODEL,
        "reranker": RERANKER,
        "fusion": "rrf k=60 over top-100 lists",
        "code_commit": settings["code_commit"],
        **extra,
        "results": results,
    }
    if splade is not None:
        payload["comparisons"] = comparisons(results)
    path = save(args.out, payload)
    print(markdown(results))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
