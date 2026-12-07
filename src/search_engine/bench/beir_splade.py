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

A collection too large for one machine's time limit is split: ``--shard I/N``
encodes the I-th of N contiguous slices of the documents (and every query at
every ``--q-len``) and saves the vectors to ``results/<out>.shard<I>of<N>.npz``
instead of scoring; ``--merge-shards`` then scores the N files together with no
model loaded, as one run whose encode time is the sum of the shards'. Queries
come from the first shard (every shard encodes the same queries).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.evaluation import ndcg_at_k, ndcg_by_query, recall_at_k
from search_engine.pins import revision_for
from search_engine.splade import SparseBatch, SparseIndex, Splade


def run_dataset(
    name: str,
    model: Splade,
    doc_top_k: int,
    batch: int,
    q_lens: tuple[int, ...] = (64,),
    k: int = 100,
    shard: tuple[int, int] | None = None,
    shard_out: Path | None = None,
) -> list[dict]:
    """One row per query length; the documents are encoded once. With
    ``shard`` = (i, n), encode slice i of n and save it to ``shard_out``."""
    info = machine()
    d = download(name)
    docs = dict(iter_corpus(d))
    queries, qrels = judged_queries(d, split_for(name))
    qids = list(queries)
    ids = list(docs)
    n_all = len(ids)
    if shard:
        i, n = shard
        ids = ids[i * n_all // n : (i + 1) * n_all // n]
    t0 = time.perf_counter()
    dvec = model.encode([docs[i] for i in ids], batch_size=batch, top_k=doc_top_k)
    encode_s = time.perf_counter() - t0
    if shard:
        qvecs = {
            q_len: model.encode([queries[q] for q in qids], batch_size=batch, max_length=q_len)
            for q_len in q_lens
        }
        save_shard(
            shard_out, name, shard, n_all, ids, dvec, qids, qvecs, encode_s, model, info, doc_top_k
        )
        return []
    index = SparseIndex(ids, dvec, model.tokenizer.vocab_size)
    return [
        _score(name, model, index, queries, qrels, qids, batch, q_len, k, info, encode_s, len(ids))
        for q_len in q_lens
    ]


def _flat(b: SparseBatch) -> dict[str, np.ndarray]:
    indptr = np.zeros(len(b.indices) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(x) for x in b.indices])
    return {
        "indptr": indptr,
        "indices": np.concatenate(b.indices) if b.indices else np.zeros(0, np.int32),
        "values": np.concatenate(b.values) if b.values else np.zeros(0, np.float32),
    }


def _unflat(z, prefix: str) -> SparseBatch:
    ptr, ind, val = z[f"{prefix}indptr"], z[f"{prefix}indices"], z[f"{prefix}values"]
    return SparseBatch(
        [ind[ptr[j] : ptr[j + 1]] for j in range(len(ptr) - 1)],
        [val[ptr[j] : ptr[j + 1]] for j in range(len(ptr) - 1)],
    )


def _weights_sha256(model_dir: Path) -> str | None:
    w = model_dir / "model.safetensors"
    if not w.exists():
        return None
    h = hashlib.sha256()
    with w.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_shard(
    path, name, shard, n_all, ids, dvec, qids, qvecs, encode_s, model, info, doc_top_k=None
) -> None:
    arrays = {f"doc_{k}": v for k, v in _flat(dvec).items()}
    for q_len, qv in qvecs.items():
        arrays.update({f"q{q_len}_{k}": v for k, v in _flat(qv).items()})
    meta = {
        "dataset": name,
        "shard": list(shard),
        "num_docs_total": n_all,
        "q_lens": list(qvecs),
        "encode_docs_s": encode_s,
        "max_length": model.max_length,
        "doc_top_k": doc_top_k,
        "vocab_size": model.tokenizer.vocab_size,
        "amp_float16": model.amp,
        "model_sha256": _weights_sha256(Path(model.model.name_or_path)),
        "machine": info,
    }
    np.savez(
        path,
        ids=np.array(ids),
        qids=np.array(qids),
        meta=np.array(json.dumps(meta)),
        **arrays,
    )
    print(f"wrote shard {shard[0]} of {shard[1]}: {len(ids)} of {n_all} documents to {path}")


def merge_shards(paths: list[Path], k: int = 100) -> tuple[list[dict], dict]:
    """Score N shard files of one dataset as one run; also returns their
    common settings (document length, float16, vocabulary).

    Refuses shards that do not form one run: a missing or repeated shard,
    different settings (including ``doc_top_k``; for shards written before it
    was recorded, a different largest document vector), different query ids
    in any shard, or document ids that are not this checkout's corpus in order.
    """
    pairs = [(np.load(p), None) for p in paths]
    pairs = [(z, json.loads(str(z["meta"]))) for z, _ in pairs]
    pairs.sort(key=lambda zm: zm[1]["shard"][0])
    loaded = [z for z, _ in pairs]
    metas = [m for _, m in pairs]
    first = metas[0]
    n = first["shard"][1]
    same = (
        "dataset",
        "num_docs_total",
        "q_lens",
        "max_length",
        "vocab_size",
        "amp_float16",
        "model_sha256",
        "doc_top_k",
    )
    if [m["shard"] for m in metas] != [[i, n] for i in range(n)]:
        raise SystemExit(f"need shards 0..{n - 1} of {n}, got {[m['shard'] for m in metas]}")
    for key in same:
        if any(m.get(key) != first.get(key) for m in metas):
            raise SystemExit(f"shards disagree on {key}: {[m.get(key) for m in metas]}")
    # Largest document vector per shard: with doc_top_k unrecorded (older
    # shards), a different cap shows up here.
    widest = [int(np.diff(z["doc_indptr"]).max(initial=0)) for z in loaded]
    if first.get("doc_top_k") is None and len(set(widest)) != 1:
        raise SystemExit(f"shards' largest document vectors differ: {widest}")
    qid_lists = [[str(x) for x in z["qids"]] for z in loaded]
    if any(q != qid_lists[0] for q in qid_lists):
        raise SystemExit("shards were encoded with different query ids")
    name = first["dataset"]
    ids = [str(x) for z in loaded for x in z["ids"]]
    if len(ids) != first["num_docs_total"] or len(set(ids)) != len(ids):
        raise SystemExit(f"shards cover {len(set(ids))} distinct of {first['num_docs_total']}")
    d = download(name)
    # The same id list run_dataset slices: dict() keeps one entry per id.
    if ids != list(dict(iter_corpus(d))):
        raise SystemExit("shard document ids are not this checkout's corpus, in order")
    parts = [_unflat(z, "doc_") for z in loaded]
    dvec = SparseBatch([x for b in parts for x in b.indices], [x for b in parts for x in b.values])
    encode_s = sum(m["encode_docs_s"] for m in metas)
    index = SparseIndex(ids, dvec, first["vocab_size"])
    queries, qrels = judged_queries(d, split_for(name))
    qids = qid_lists[0]
    if qids != list(queries):
        raise SystemExit("shard queries differ from this checkout's judged queries")
    rows = []
    for q_len in first["q_lens"]:
        row = _score(
            name,
            None,
            index,
            queries,
            qrels,
            qids,
            0,
            q_len,
            k,
            first["machine"],
            encode_s,
            len(ids),
            qvec=_unflat(loaded[0], f"q{q_len}_"),
        )
        row["shards"] = n
        row["doc_top_k"] = first.get("doc_top_k")
        row["shard_widest_doc_vector"] = widest
        row["model_sha256"] = first.get("model_sha256")
        row["shard_encode_docs_s"] = [m["encode_docs_s"] for m in metas]
        row["shard_machines"] = [
            m["machine"].get("cpu", m["machine"].get("platform")) for m in metas
        ]
        row["merged_on"] = platform.platform()
        rows.append(row)
    return rows, first


def _score(
    name, model, index, queries, qrels, qids, batch, q_len, k, info, encode_s, n_docs, qvec=None
):
    t0 = time.perf_counter()
    # ArguAna queries are whole arguments (median 174 words): 64 tokens keeps
    # only their start, so its scores need a longer --q-len.
    if qvec is None:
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
    ap.add_argument("--shard", help="I/N: encode slice I of N and save it, no scoring")
    ap.add_argument(
        "--merge-shards", type=Path, nargs="+", help="score these shard files (one dataset)"
    )
    ap.add_argument(
        "--collect",
        nargs="+",
        help="gather the rows of these results/<name>.json files (same document length) "
        "into --out instead of running anything",
    )
    args = ap.parse_args()

    if args.collect:
        files = [json.loads((RESULTS_DIR / f"{c}.json").read_text()) for c in args.collect]
        if (
            len({f["doc_max_length"] for f in files}) != 1
            or len({f["amp_float16"] for f in files}) != 1
        ):
            raise SystemExit("--collect files differ in document length or float16")
        args.max_length, amp = files[0]["doc_max_length"], files[0]["amp_float16"]
        extra = {
            k: files[0].get(k) for k in ("model", "model_revision", "training", "model_sha256")
        }
        extra["collected_from"] = args.collect
        rows = []
        for name, f in zip(args.collect, files, strict=True):
            for r in f["results"]:
                r.setdefault("model_sha256", f.get("model_sha256"))
                rows.append({**r, "from": name, "run_commit": f.get("commit")})
    elif args.merge_shards:
        rows, first = merge_shards(args.merge_shards)
        args.max_length = first["max_length"]
        # What the shards used, not this command's default: null for shards
        # written before doc_top_k was recorded.
        args.doc_top_k = first.get("doc_top_k")
        amp = first["amp_float16"]
        train = RESULTS_DIR / f"{args.train_json}.json"
        extra = {
            "model": f"shards of model.safetensors sha256 {first.get('model_sha256')}",
            "model_revision": None,
            "training": {
                k: v
                for k, v in (json.loads(train.read_text()) if train.exists() else {}).items()
                if k in TRAIN_KEYS
            },
            "model_sha256": first.get("model_sha256"),
            "merged_from": [p.name for p in args.merge_shards],
            "doc_top_k_check": (
                "recorded in every shard and equal"
                if first.get("doc_top_k") is not None
                else "not recorded (older shards); only checked by every shard having the "
                "same largest document vector"
            ),
        }
    else:
        extra = {}
        model = Splade(args.model, max_length=args.max_length, amp=args.amp)
        amp = model.amp
        shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None
        if shard and len(args.datasets) != 1:
            raise SystemExit("--shard takes one dataset")
        rows = [
            row
            for n in args.datasets
            for row in run_dataset(
                n,
                model,
                args.doc_top_k,
                args.batch,
                tuple(args.q_len),
                shard=shard,
                shard_out=RESULTS_DIR / f"{args.out}.shard{shard[0]}of{shard[1]}.npz"
                if shard
                else None,
            )
        ]
        if shard:
            return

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
        "amp_float16": amp,
        "results": rows,
        # over the rows at the first --q-len (rows from before q_len was recorded are
        # left out); every query length separately below
        "mean_delta_ndcg10_points": statistics.mean(deltas) if deltas else None,
        "mean_delta_ndcg10_points_by_q_len": {q: statistics.mean(v) for q, v in by_q_len.items()},
    }
    payload.update(extra)
    for r in rows:
        print(
            f"{r['dataset']} (q_len {r.get('q_len')}): nDCG@10 {r['ndcg@10']:.4f} "
            f"(BM25 {r.get('bm25_ndcg@10', float('nan')):.4f}), "
            f"{r['mean_terms_per_doc']:.0f} terms/doc"
        )
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
