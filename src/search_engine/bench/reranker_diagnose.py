"""Why a fine-tuned reranker falls below BM25: lexical signal in its training data.

    uv run python -m search_engine.bench.reranker_diagnose nfcorpus \\
        --tuned data/models/reranker-nfcorpus --name reranker_diagnosis_nfcorpus

Two measurements, written to ``results/<name>.json``:

1. Training groups (BM25 only, a sample of train queries): how often a judged
   positive scores below the mean of the hard negatives the trainer would pick
   (the top unjudged BM25 candidates, ``3 * negatives`` of them; the trainer
   appends dense-only candidates after BM25's, so it picks the same ones
   unless BM25's list runs out), and what share of each query's positives
   the BM25 top-50 contains at all.
2. Test (a sample of test queries, BM25 top-100): nDCG@10 of BM25 and of the
   list reranked by the zero-shot and by the fine-tuned cross-encoder, and the
   mean per-query Spearman correlation of each model's scores with BM25's
   (queries with constant BM25 scores are skipped).
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.util import machine, save
from search_engine.pins import CROSS_ENCODER


def _ranks(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a))


def _ndcg10(rel: dict[str, int], order: list[str]) -> float:
    dcg = sum((2 ** rel.get(x, 0) - 1) / np.log2(i + 2) for i, x in enumerate(order[:10]))
    ideal = sorted((2**r - 1 for r in rel.values()), reverse=True)[:10]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg else 0.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--tuned", type=Path, required=True, help="fine-tuned model directory")
    ap.add_argument("--name", required=True)
    ap.add_argument("--train-queries", type=int, default=400)
    ap.add_argument("--test-queries", type=int, default=100)
    ap.add_argument("--negatives", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rng = random.Random(args.seed)
    d = download(args.dataset)
    docs = dict(iter_corpus(d))
    train_q, train_rel = judged_queries(d, "train")
    test_q, test_rel = judged_queries(d, "test")
    ix = InvertedIndex()
    for i, t in docs.items():
        ix.add(i, t)
    ix.build()

    qs = rng.sample(sorted(train_q), min(args.train_queries, len(train_q)))
    full = dict(zip(qs, ix.search_batch([train_q[q] for q in qs], k=len(docs)), strict=True))
    below = groups = 0
    in_top50: list[float] = []
    for q in qs:
        score = dict(full[q])
        top = [x for x, _ in full[q][:50]]
        rel = {x for x, r in train_rel.get(q, {}).items() if r > 0 and x in docs}
        negs = [x for x in top if x not in rel][: args.negatives * 3]
        if len(negs) < args.negatives or not rel:
            continue
        mean_neg = float(np.mean([score.get(x, 0.0) for x in negs]))
        for p in rel:
            groups += 1
            below += score.get(p, 0.0) < mean_neg
        in_top50.append(len(rel & set(top)) / len(rel))

    tq = rng.sample(sorted(test_q), min(args.test_queries, len(test_q)))
    top100 = dict(zip(tq, ix.search_batch([test_q[q] for q in tq], k=100), strict=True))
    tok = AutoTokenizer.from_pretrained(CROSS_ENCODER["repo"], revision=CROSS_ENCODER["revision"])
    models = {
        "zero_shot": AutoModelForSequenceClassification.from_pretrained(
            CROSS_ENCODER["repo"], revision=CROSS_ENCODER["revision"]
        ),
        "fine_tuned": AutoModelForSequenceClassification.from_pretrained(args.tuned),
    }
    ndcg: dict[str, list[float]] = {"bm25": [], "zero_shot": [], "fine_tuned": []}
    rho: dict[str, list[float]] = {"zero_shot": [], "fine_tuned": []}
    for q in tq:
        cands = [x for x, _ in top100[q]]
        bm25 = np.array([s for _, s in top100[q]])
        ndcg["bm25"].append(_ndcg10(test_rel.get(q, {}), cands))
        for name, model in models.items():
            model.eval()
            scores: list[float] = []
            with torch.inference_mode():
                for s in range(0, len(cands), 50):
                    chunk = cands[s : s + 50]
                    enc = tok(
                        [test_q[q]] * len(chunk),
                        [docs[x] for x in chunk],
                        truncation=True,
                        max_length=256,
                        padding=True,
                        return_tensors="pt",
                    )
                    scores += model(**enc).logits.squeeze(-1).tolist()
            sc = np.array(scores)
            ndcg[name].append(_ndcg10(test_rel.get(q, {}), [cands[i] for i in np.argsort(-sc)]))
            if np.std(bm25) > 0 and np.std(sc) > 0:
                rho[name].append(float(np.corrcoef(_ranks(sc), _ranks(bm25))[0, 1]))

    weights = args.tuned / "model.safetensors"
    payload = {
        "machine": machine(),
        "dataset": args.dataset,
        "seed": args.seed,
        "tuned_model_sha256": _sha256(weights) if weights.exists() else None,
        "train": {
            "queries_sampled": len(qs),
            "groups": groups,
            "positives_below_mean_hard_negative_bm25": below / groups if groups else None,
            "mean_share_of_positives_in_bm25_top50": float(np.mean(in_top50)),
            "mean_positives_per_train_query": float(
                np.mean([len(train_rel[q]) for q in train_q if q in train_rel])
            ),
        },
        "test": {
            "queries_sampled": len(tq),
            "ndcg@10_bm25_top100": {k: float(np.mean(v)) for k, v in ndcg.items()},
            "spearman_with_bm25": {k: float(np.mean(v)) for k, v in rho.items()},
            "spearman_queries": {k: len(v) for k, v in rho.items()},
        },
    }
    path = save(args.name, payload)
    print(payload["train"], payload["test"], f"wrote {path}", sep="\n")


if __name__ == "__main__":
    main()
