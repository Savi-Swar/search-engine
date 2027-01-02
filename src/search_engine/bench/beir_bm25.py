"""BM25 on BEIR against the Pyserini (Lucene) reference.

    uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa \
        --reference results/pyserini_bm25.json

Builds our inverted index over ``title + " " + text``, runs the test queries,
computes nDCG@10 and recall@100 with our trec_eval-compatible implementation,
and reports index build time and per-query latency with a 5-run noise floor.

``--lucene-norms-only`` recomputes only the two Lucene-norm columns of the
named datasets' committed rows (no timing), recording the run that made them
under ``lucene_norms_run``; every other key of a row stays as committed. It
was added when the norm encoding was found wrong (lengths up to 56 were kept
exact where Lucene keeps those up to 40, 2026-12-30).

``--quality-only`` recomputes all four quality columns (nDCG@10 and
recall@100, exact lengths and Lucene norms) and ``num_terms`` the same way,
recording the run under ``quality_run``; build time, latency and the row's
``machine`` stay the original run's. It was added when the analyzer was
brought to Lucene's tokenizer tables (2026-12-31).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import (
    RESULTS_DIR,
    load_flag,
    machine,
    percentiles,
    repeat,
    run_commit,
    save,
    wait_for_quiet,
)
from search_engine.evaluation import ndcg_at_k, recall_at_k, write_trec_run


def remove_query(run: dict[str, list[tuple[str, float]]]) -> dict[str, list[tuple[str, float]]]:
    """Drop a hit whose document id equals the query id. ArguAna's queries are
    corpus documents; Pyserini's ``--remove-query`` does the same."""
    return {qid: [(d, s) for d, s in hits if d != qid] for qid, hits in run.items()}


def run_dataset(name: str, k: int = 100, repeats: int = 5, runs_dir: Path | None = None) -> dict:
    d = download(name)
    queries, qrels = judged_queries(d, split_for(name))

    # Recorded per row: rows of one results file come from different runs.
    info = machine()

    def build() -> tuple[InvertedIndex, float]:
        t0 = time.perf_counter()
        ix = InvertedIndex(k1=0.9, b=0.4)
        for doc_id, text in iter_corpus(d):
            ix.add(doc_id, text)
        ix.build()
        return ix, time.perf_counter() - t0

    ix, build_s = build()
    build_stats = repeat(lambda: build()[1], n=repeats) if repeats > 1 else {"median": build_s}

    qids = list(queries)
    texts = [queries[q] for q in qids]
    # Throughput: batch over the Rayon pool (RAYON_NUM_THREADS, recorded).
    t0 = time.perf_counter()
    hits = ix.search_batch(texts, k=k + 1)
    batch_s = time.perf_counter() - t0
    run = remove_query(dict(zip(qids, hits, strict=True)))
    # Latency: single query at a time.
    lat = []
    for text in texts:
        t = time.perf_counter()
        ix.search(text, k=k)
        lat.append((time.perf_counter() - t) * 1e3)

    if runs_dir is not None:
        runs_dir.mkdir(parents=True, exist_ok=True)
        write_trec_run(run, runs_dir / f"run.ours.{name}.txt")

    # Same index, Lucene's lossy one-byte length norms switched on.
    ix.lucene_norms = True
    run_lucene_norms = remove_query(dict(zip(qids, ix.search_batch(texts, k=k + 1), strict=True)))
    ix.lucene_norms = False

    return {
        "dataset": name,
        "machine": info,
        "num_docs": ix.num_docs,
        "num_terms": ix.num_terms,
        "num_queries": len(qids),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "recall@100": recall_at_k(run, qrels, 100),
        "ndcg@10_lucene_norms": ndcg_at_k(run_lucene_norms, qrels, 10),
        "recall@100_lucene_norms": recall_at_k(run_lucene_norms, qrels, 100),
        "build_seconds": build_stats,
        "batch_qps": len(qids) / batch_s,
        "latency_ms": percentiles(lat),
    }


NORM_KEYS = ("ndcg@10_lucene_norms", "recall@100_lucene_norms")


def norms_dataset(name: str, k: int = 100) -> dict:
    """The Lucene-norm columns of one dataset, as ``run_dataset`` computes
    them (same build, queries, depth and query removal), and the run's facts."""
    d = download(name)
    queries, qrels = judged_queries(d, split_for(name))
    info = machine()
    ix = InvertedIndex(k1=0.9, b=0.4, lucene_norms=True)
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
    ix.build()
    qids = list(queries)
    hits = ix.search_batch([queries[q] for q in qids], k=k + 1)
    run = remove_query(dict(zip(qids, hits, strict=True)))
    return {
        "dataset": name,
        "ndcg@10_lucene_norms": ndcg_at_k(run, qrels, 10),
        "recall@100_lucene_norms": recall_at_k(run, qrels, 100),
        "lucene_norms_run": {"machine": info, **run_commit()},
    }


QUALITY_KEYS = ("ndcg@10", "recall@100", *NORM_KEYS, "num_terms")


def quality_dataset(name: str, k: int = 100) -> dict:
    """Every quality column of one dataset, as ``run_dataset`` computes them
    (same build, queries, depth and query removal), and the run's facts."""
    d = download(name)
    queries, qrels = judged_queries(d, split_for(name))
    info = machine()
    ix = InvertedIndex(k1=0.9, b=0.4)
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
    ix.build()
    qids = list(queries)
    texts = [queries[q] for q in qids]
    run = remove_query(dict(zip(qids, ix.search_batch(texts, k=k + 1), strict=True)))
    ix.lucene_norms = True
    run_ln = remove_query(dict(zip(qids, ix.search_batch(texts, k=k + 1), strict=True)))
    return {
        "dataset": name,
        "num_terms": ix.num_terms,
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "recall@100": recall_at_k(run, qrels, 100),
        "ndcg@10_lucene_norms": ndcg_at_k(run_ln, qrels, 10),
        "recall@100_lucene_norms": recall_at_k(run_ln, qrels, 100),
        "quality_run": {"machine": info, **run_commit()},
    }


def update_quality(old: list[dict], new: list[dict]) -> list[dict]:
    """Rows of ``old`` with every quality column of ``new`` swapped in; the
    replaced values move to ``before_quality_run``. Refuses a dataset with
    no committed row."""
    fresh = {r["dataset"]: r for r in new}
    missing = sorted(set(fresh) - {r["dataset"] for r in old})
    if missing:
        raise SystemExit(f"no committed row for {missing}; run the full measurement")
    out = []
    for r in old:
        if r["dataset"] in fresh:
            n = fresh[r["dataset"]]
            r = {
                **r,
                **{key: n[key] for key in QUALITY_KEYS},
                "quality_run": n["quality_run"],
                "before_quality_run": {key: r[key] for key in QUALITY_KEYS if key in r},
            }
        out.append(r)
    return out


def update_norms(old: list[dict], new: list[dict]) -> list[dict]:
    """Rows of ``old`` with the norm columns of ``new`` swapped in. Refuses a
    dataset with no committed row: a norms-only run never adds a row."""
    fresh = {r["dataset"]: r for r in new}
    missing = sorted(set(fresh) - {r["dataset"] for r in old})
    if missing:
        raise SystemExit(f"no committed row for {missing}; run the full measurement")
    out = []
    for r in old:
        if r["dataset"] in fresh:
            n = fresh[r["dataset"]]
            r = {
                **r,
                **{key: n[key] for key in NORM_KEYS},
                "lucene_norms_run": n["lucene_norms_run"],
            }
        out.append(r)
    return out


def merge_rows(old: list[dict], new: list[dict]) -> list[dict]:
    """Replace re-run datasets in place and append the ones not seen before.

    Keeping the committed order means re-running a subset (the README's
    quickstart runs SciFact alone) leaves the generated tables in the same order.
    """
    fresh = {r["dataset"]: r for r in new}
    kept = [fresh.pop(r["dataset"], r) for r in old]
    return kept + [r for r in new if r["dataset"] in fresh]


def markdown_table(results: list[dict], reference: dict | None) -> str:
    header = (
        "| Dataset | Docs | Queries | Pyserini (Lucene) BM25 | Ours, exact lengths | Delta "
        "| Ours, Lucene 1-byte norms | Delta | Ours R@100 / Pyserini R@100 "
        "| Build s (median, min-max of 5) | p50 / p99 ms |"
    )
    rows = [header, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        ref = (reference or {}).get(r["dataset"], {})
        ref_ndcg = ref.get("ndcg@10")
        ref_rec = ref.get("recall@100")

        def delta(x: float, ref: float | None = ref_ndcg) -> str:
            return f"{(x - ref) * 100:+.2f}" if ref is not None else "n/a"

        b = r["build_seconds"]
        build = f"{b['median']:.2f}"
        if "min" in b:
            build += f" ({b['min']:.2f}-{b['max']:.2f})"
        lat = f"{r['latency_ms']['p50']:.2f} / {r['latency_ms']['p99']:.2f}"
        ref_ndcg_s = f"{ref_ndcg:.4f}" if ref_ndcg is not None else "n/a"
        ref_rec_s = f"{ref_rec:.4f}" if ref_rec is not None else "n/a"
        rows.append(
            f"| {r['dataset']} | {r['num_docs']:,} | {r['num_queries']} | {ref_ndcg_s} "
            f"| {r['ndcg@10']:.4f} | {delta(r['ndcg@10'])} "
            f"| {r['ndcg@10_lucene_norms']:.4f} | {delta(r['ndcg@10_lucene_norms'])} "
            f"| {r['recall@100']:.4f} / {ref_rec_s} | {build} | {lat} |"
        )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--reference", type=Path, help="JSON of Pyserini numbers per dataset")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--runs-dir", type=Path, default=None, help="write TREC run files here")
    ap.add_argument(
        "--table-only",
        action="store_true",
        help="re-render results/beir_bm25.json against --reference without measuring",
    )
    ap.add_argument(
        "--lucene-norms-only",
        action="store_true",
        help="recompute only the Lucene-norm columns of the named datasets' rows",
    )
    ap.add_argument(
        "--quality-only",
        action="store_true",
        help="recompute every quality column of the named datasets' rows (no timing)",
    )
    args = ap.parse_args()
    if args.quality_only and args.lucene_norms_only:
        ap.error("--quality-only and --lucene-norms-only are separate runs")
    reference = json.loads(args.reference.read_text()) if args.reference else None
    results: list[dict] = []
    norms: list[dict] = []
    quality: list[dict] = []
    if args.lucene_norms_only:
        norms = [norms_dataset(n) for n in args.datasets]
    elif args.quality_only:
        quality = [quality_dataset(n) for n in args.datasets]
    elif not args.table_only:
        wait_for_quiet()  # each dataset's machine() records the gate
        results = [
            run_dataset(n, repeats=args.repeats, runs_dir=args.runs_dir) for n in args.datasets
        ]
    # Merge into the existing results file: each dataset is one row, re-running a
    # subset replaces those rows and keeps the rest.
    previous = RESULTS_DIR / "beir_bm25.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        reference = {**(old.get("reference") or {}), **(reference or {})} or None
        results = merge_rows(old.get("results", []), results)
        results = update_norms(results, norms)
        results = update_quality(results, quality)
    elif norms or quality:
        raise SystemExit("--lucene-norms-only and --quality-only need results/beir_bm25.json")
    deltas = [
        (r["ndcg@10"] - reference[r["dataset"]]["ndcg@10"]) * 100
        for r in results
        if reference and r["dataset"] in reference
    ]
    deltas_ln = [
        (r["ndcg@10_lucene_norms"] - reference[r["dataset"]]["ndcg@10"]) * 100
        for r in results
        if reference and r["dataset"] in reference
    ]
    payload = {
        # Each row carries the machine block (load, threads, build profile) of
        # the run that produced it; there is no file-level run metadata.
        "bm25": {"k1": 0.9, "b": 0.4},
        "reference": reference,
        "results": results,
        "mean_delta_ndcg10_points": statistics.mean(deltas) if deltas else None,
        "mean_delta_ndcg10_points_lucene_norms": statistics.mean(deltas_ln) if deltas_ln else None,
    }
    path = save("beir_bm25", payload)
    print(markdown_table(results, reference))
    if deltas:
        print(f"\nmean delta vs Pyserini: {statistics.mean(deltas):+.2f} nDCG@10 points")
        print(f"mean delta with Lucene norms: {statistics.mean(deltas_ln):+.2f} nDCG@10 points")
    for r in results:
        if flag := load_flag(r.get("machine", {})):
            print(f"{r['dataset']}: {flag}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
