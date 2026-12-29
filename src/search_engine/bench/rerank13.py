"""Rerank each query's first-stage top 100 with a cross-encoder, on BEIR.

    uv run python -m search_engine.bench.rerank13 scifact nfcorpus \\
        --hits data/hits --model data/models/reranker --amp --gpus 2 --out rerank13

``--hits`` holds ``<dataset>.hits.json.gz`` files written by
``splade_slices --hits-out`` (each judged query's top 100, the query's own id
removed, ids and scores only). For every dataset the query texts and the
texts of the documents those lists name are read from the BEIR files, every
``(query, document)`` pair of the top ``--depth`` is scored as
``[CLS] query [SEP] title text`` truncated to ``--max-len`` tokens, and each
list is re-sorted by that score (a tie keeps the first-stage order). Pairs are
sorted by length into batches and the batches dealt to ``--gpus`` threads, one
model copy per GPU.

A row per dataset (written after each one, so a late failure keeps the earlier
rows) holds nDCG@10 after reranking and of the first stage itself, both by
query, BM25's nDCG@10 from ``results/beir_bm25.json``, the pair count and
scoring time, and the sha256 of the hits file and of the model weights.
``results/<out>_raw.json.gz`` keeps each query's whole reranked list (ids and
cross-encoder scores, no text), so a later analysis (fusion with the first
stage, say) needs no GPU.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.splade_slices import load_hits
from search_engine.bench.util import RESULTS_DIR, machine, save, write_atomic
from search_engine.evaluation import ndcg_at_k, ndcg_by_query


def rerank(hits: list[tuple[str, float]], scores: list[float]) -> list[tuple[str, float]]:
    """``hits`` (first-stage order) re-sorted by ``scores``, highest first; equal
    scores keep their first-stage order."""
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    return [(hits[i][0], scores[i]) for i in order]


def needed_docs(run: dict[str, list[tuple[str, float]]], depth: int) -> set[str]:
    return {d for h in run.values() for d, _ in h[:depth]}


def doc_texts(d: Path, wanted: set[str]) -> dict[str, str]:
    """The texts of ``wanted`` ids, streamed from the corpus (title + text)."""
    out = {}
    for doc_id, text in iter_corpus(d):
        if doc_id in wanted:
            out[doc_id] = text
    missing = wanted - out.keys()
    if missing:
        raise SystemExit(
            f"{d.name}: {len(missing)} hit ids not in the corpus, e.g. {sorted(missing)[:3]}"
        )
    return out


def batches(pairs: list[tuple[int, int]], lengths: list[int], size: int) -> list[list[int]]:
    """Pair indices grouped ``size`` at a time in order of length, so a batch
    pads little."""
    order = sorted(range(len(pairs)), key=lambda i: lengths[i])
    return [order[s : s + size] for s in range(0, len(order), size)]


def score_pairs(
    texts_q: list[str],
    texts_d: list[str],
    model_dir: str,
    max_len: int,
    batch: int,
    gpus: int,
    amp: bool,
    device: str,
) -> tuple[list[float], float, float]:
    """Cross-encoder logits for ``(texts_q[i], texts_d[i])``, batches dealt to
    one thread per GPU, each with its own model copy and tokenizer (a fast
    tokenizer shared across threads can raise "Already borrowed"). Returns
    the scores, the seconds spent loading the models and the seconds spent
    scoring after that.

    A pair longer than ``max_len`` tokens is cut with ``longest_first``: the
    longer side loses a token at a time, so a short query keeps every token
    and only the document is cut, while a query that alone overflows (ArguAna's
    are whole arguments) is cut too instead of raising."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # rough lengths for the batch order (characters, cheap): the order only
    # changes padding, never a score
    lengths = [len(q) + len(d) for q, d in zip(texts_q, texts_d, strict=True)]
    groups = batches(list(range(len(texts_q))), lengths, batch)
    out = [0.0] * len(texts_q)
    devices = [f"cuda:{r}" for r in range(gpus)] if device == "cuda" else [device]
    errors: list[BaseException] = []
    t0 = time.perf_counter()
    loaded = [
        (
            AutoTokenizer.from_pretrained(model_dir),
            AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval(),
        )
        for dev in devices
    ]
    load_s = time.perf_counter() - t0

    def run(rank: int, dev: str) -> None:
        tok, model = loaded[rank]
        try:
            with torch.inference_mode():
                for g in groups[rank :: len(devices)]:
                    enc = tok(
                        [texts_q[i] for i in g],
                        [texts_d[i] for i in g],
                        truncation="longest_first",
                        max_length=max_len,
                        padding=True,
                        return_tensors="pt",
                    ).to(dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        logits = model(**enc).logits.squeeze(-1)
                    for i, s in zip(g, logits.float().cpu().tolist(), strict=True):
                        out[i] = s
        except BaseException as e:
            errors.append(e)

    t1 = time.perf_counter()
    threads = [threading.Thread(target=run, args=(r, d)) for r, d in enumerate(devices)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out, load_s, time.perf_counter() - t1


def rerank_dataset(name: str, hits_dir: Path, model_dir: str, args: dict) -> tuple[dict, dict]:
    d = download(name, Path(args["root"])) if args.get("root") else download(name)
    queries, qrels = judged_queries(d, split_for(name))
    hits_path = hits_dir / f"{name}.hits.json.gz"
    first = load_hits(hits_path)
    missing = set(queries) - first.keys()
    if missing:
        raise SystemExit(
            f"{name}: {len(missing)} judged queries have no hits, e.g. {sorted(missing)[:3]}"
        )
    depth = args["depth"]
    t0 = time.perf_counter()
    docs = doc_texts(d, needed_docs(first, depth))
    read_s = time.perf_counter() - t0
    qids = sorted(first)
    pairs = [(q, doc) for q in qids for doc, _ in first[q][:depth]]
    scores, load_s, score_s = score_pairs(
        [queries[q] for q, _ in pairs],
        [docs[doc] for _, doc in pairs],
        model_dir,
        args["max_len"],
        args["batch"],
        args["gpus"],
        args["amp"],
        args["device"],
    )
    run: dict[str, list[tuple[str, float]]] = {}
    at = 0
    for q in qids:
        n = min(depth, len(first[q]))
        run[q] = rerank(first[q][:n], scores[at : at + n])
        at += n
    first_cut = {q: h[:depth] for q, h in first.items()}
    row = {
        "dataset": name,
        "num_queries": len(qids),
        "depth": depth,
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "ndcg@10_by_query": ndcg_by_query(run, qrels, 10),
        "first_stage_ndcg@10": ndcg_at_k(first_cut, qrels, 10),
        "first_stage_ndcg@10_by_query": ndcg_by_query(first_cut, qrels, 10),
        "pairs": len(pairs),
        "docs_read": len(docs),
        "read_s": read_s,
        "model_load_s": load_s,
        "score_s": score_s,
        "pairs_per_s": len(pairs) / score_s if score_s > 0 else None,
        "mean_pairs_per_query": statistics.mean(min(depth, len(first[q])) for q in qids),
        "hits_sha256": _sha256(hits_path),
    }
    raw = {q: [[doc, s] for doc, s in h] for q, h in run.items()}
    return row, raw


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_sha256(model_dir: Path) -> str | None:
    from search_engine.bench.train_reranker import weights_sha256

    return weights_sha256(model_dir) if model_dir.is_dir() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--hits", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--root", default=None, help="BEIR data directory (default data/beir)")
    ap.add_argument("--out", default="rerank13")
    a = ap.parse_args()
    from search_engine.splade import device

    dev = a.device or device()
    args = {
        "depth": a.depth,
        "max_len": a.max_len,
        "batch": a.batch,
        "gpus": a.gpus if dev == "cuda" else 1,
        "amp": a.amp and dev == "cuda",
        "device": dev,
        "root": a.root,
    }
    bm25 = {
        r["dataset"]: r["ndcg@10"]
        for r in json.loads((RESULTS_DIR / "beir_bm25.json").read_text())["results"]
    }
    path = RESULTS_DIR / f"{a.out}.json"
    raw_path = RESULTS_DIR / f"{a.out}_raw.json.gz"
    old = json.loads(path.read_text()) if path.exists() else {}
    raw_all = json.loads(gzip.decompress(raw_path.read_bytes())) if raw_path.exists() else {}
    sha = model_sha256(Path(a.model))
    info = machine()
    for name in a.datasets:
        row, raw = rerank_dataset(name, a.hits, a.model, args)
        row["model_sha256"] = sha
        if name in bm25:
            row["bm25_ndcg@10"] = bm25[name]
            row["delta_ndcg10_points"] = (row["ndcg@10"] - bm25[name]) * 100
        row["gain_over_first_stage_points"] = (row["ndcg@10"] - row["first_stage_ndcg@10"]) * 100
        print(
            f"{name}: nDCG@10 {row['ndcg@10']:.4f} (first stage {row['first_stage_ndcg@10']:.4f},"
            f" BM25 {row.get('bm25_ndcg@10', float('nan')):.4f}) {row['pairs']} pairs"
            f" at {row['pairs_per_s'] or 0:.0f}/s",
            flush=True,
        )
        rows: list[dict[str, Any]] = [r for r in old.get("results", []) if r["dataset"] != name]
        rows.append(row)
        old = {
            "model": a.model,
            "model_sha256": sha,
            "settings": {k: v for k, v in args.items() if k not in ("device", "root")},
            "machine": info,
            "results": rows,
        }
        save(a.out, old)
        raw_all[name] = raw
        write_atomic(
            raw_path, gzip.compress(json.dumps(raw_all, separators=(",", ":")).encode(), mtime=0)
        )


if __name__ == "__main__":
    main()
