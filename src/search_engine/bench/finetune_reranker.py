"""Fine-tune the cross-encoder reranker on a BEIR train split, test on its test split.

    uv run python -m search_engine.bench.finetune_reranker scifact --epochs 2

Starts from ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (the zero-shot reranker
in ``beir_hybrid.py``). For every train query, candidates are our BM25 top-50
followed by the dense top-50 hits BM25 did not return (the same first stages
the reranker sits behind); hard negatives are the first ``3 * --negatives``
candidates not judged relevant. With 50 BM25 candidates and the default 7
negatives those 21 are all BM25's unless fewer than 21 of BM25's candidates
are not judged relevant; only for such a query does the dense retriever
supply a negative. Each training
example is one query with one positive and ``--negatives`` hard negatives,
scored together with a softmax cross-entropy over the group (a listwise loss).
``--positives-in-pool`` keeps only positives that are themselves among the
candidates: on NFCorpus (about 43 weak, mostly indirect positives per train
query) 91.3% of positives score below the mean BM25 score of their hard
negatives and BM25's top-50 holds 25.0% of a query's positives on average (a
sample of 400 train queries, ``results/reranker_diagnosis_nfcorpus.json``), so
training on all of them teaches the model to prefer
documents that do not match the query; at test time the reranker only ever
sees in-pool documents anyway.
The train and test query sets are disjoint; documents can overlap, as they do
in BEIR.

Test: RRF of BM25 and dense top-100, reranked by the zero-shot and by the
fine-tuned model, both scoring pairs at 256 tokens (``beir_hybrid.py`` reranks
at 512, so its zero-shot numbers differ from the ones here); nDCG@10 for
BM25, RRF and both reranked lists. Rows merge into
``results/reranker_finetune.json`` by dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.evaluation import ndcg_at_k
from search_engine.fusion import rrf
from search_engine.pins import CROSS_ENCODER

BASE = CROSS_ENCODER["repo"]
REV = CROSS_ENCODER["revision"]


def rerank_run(model, tok, queries, docs, run, depth: int, dev: str, batch: int = 64):
    import torch

    model.eval()
    out = {}
    with torch.inference_mode():
        for qid, hits in run.items():
            cands = [d for d, _ in hits[:depth]]
            scores: list[float] = []
            for s in range(0, len(cands), batch):
                chunk = cands[s : s + batch]
                enc = tok(
                    [queries[qid]] * len(chunk),
                    [docs[d] for d in chunk],
                    truncation=True,
                    max_length=256,
                    padding=True,
                    return_tensors="pt",
                ).to(dev)
                scores.extend(model(**enc).logits.squeeze(-1).float().cpu().tolist())
            out[qid] = sorted(zip(cands, scores, strict=True), key=lambda x: -x[1])
    return out


def build_groups(train_q, train_rel, docs, bm25, dense, negatives: int, in_pool: bool):
    """Training groups ``(query, positive, hard negatives)`` and the number of
    positives dropped for lying outside the candidates (only with ``in_pool``).
    Candidates are the BM25 list followed by the dense hits not already in it;
    hard negatives are the first ``3 * negatives`` candidates not judged
    relevant, so dense hits are used only when BM25's list runs out."""
    groups = []
    dropped = 0
    for q in train_q:
        rel = {doc for doc, r in train_rel.get(q, {}).items() if r > 0}
        cands = list(dict.fromkeys([x for x, _ in bm25[q]] + [x for x, _ in dense[q]]))
        negs = [x for x in cands if x not in rel][: negatives * 3]
        if len(negs) < negatives:
            continue
        for pos in rel:
            if pos not in docs:
                continue
            if in_pool and pos not in cands:
                dropped += 1
                continue
            groups.append((q, pos, negs))
    return groups, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--negatives", type=int, default=7)
    ap.add_argument("--lr", type=float, default=7e-6)
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out-model", type=Path, default=None)
    ap.add_argument(
        "--positives-in-pool",
        action="store_true",
        help="train only on positives inside the first-stage candidates",
    )
    ap.add_argument(
        "--max-train-seconds",
        type=float,
        default=0.0,
        help="stop training after this long (0: no limit); the row records it",
    )
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from search_engine.dense import DEFAULT_MODEL, DenseIndex, Encoder, encode_corpus_cached
    from search_engine.splade import device

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    info = machine()
    d = download(args.dataset)
    docs = dict(iter_corpus(d))
    train_q, train_rel = judged_queries(d, "train")
    test_q, test_rel = judged_queries(d, "test")

    ix = InvertedIndex()
    for i, t in docs.items():
        ix.add(i, t)
    ix.build()
    enc = Encoder(DEFAULT_MODEL)
    root = Path(__file__).resolve().parents[3] / "data" / "embeddings"
    emb = encode_corpus_cached(
        enc, docs, root / f"{args.dataset}.{DEFAULT_MODEL.replace('/', '_')}.npy"
    )
    dix = DenseIndex(list(docs), emb)

    def first_stage(qs: dict[str, str], k: int):
        qids = list(qs)
        texts = [qs[q] for q in qids]
        bm25 = dict(zip(qids, ix.search_batch(texts, k=k), strict=True))
        dense = dict(
            zip(qids, dix.search_batch(enc.encode(texts, query=True), k=k, ef=256), strict=True)
        )
        return bm25, dense

    # training groups: (query, positive, hard negatives)
    tr_bm25, tr_dense = first_stage(train_q, 50)
    groups, dropped = build_groups(
        train_q, train_rel, docs, tr_bm25, tr_dense, args.negatives, args.positives_in_pool
    )

    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    base_model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REV).to(dev)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REV).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.perf_counter()
    log = []
    step = 0
    stopped_early = False
    for epoch in range(args.epochs):
        if stopped_early:
            break
        rng.shuffle(groups)
        model.train()
        for s in range(0, len(groups), args.groups_per_step):
            batch = groups[s : s + args.groups_per_step]
            qs, ps = [], []
            for q, pos, negs in batch:
                chosen = [pos, *rng.sample(negs, args.negatives)]
                qs += [train_q[q]] * len(chosen)
                ps += [docs[x] for x in chosen]
            enc_b = tok(
                qs, ps, truncation=True, max_length=256, padding=True, return_tensors="pt"
            ).to(dev)
            logits = model(**enc_b).logits.view(len(batch), args.negatives + 1)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(batch), dtype=torch.long, device=dev)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                log.append({"epoch": epoch, "step": step, "loss": loss.item()})
                print(json.dumps(log[-1]), flush=True)
            if args.max_train_seconds and time.perf_counter() - t0 > args.max_train_seconds:
                stopped_early = True
                break
    train_s = time.perf_counter() - t0
    if args.out_model:
        model.save_pretrained(args.out_model)
        tok.save_pretrained(args.out_model)

    te_bm25, te_dense = first_stage(test_q, args.depth)
    fused = {q: rrf([te_bm25[q], te_dense[q]], k=60)[: args.depth] for q in test_q}
    zero = rerank_run(base_model, tok, test_q, docs, fused, args.depth, dev)
    tuned = rerank_run(model, tok, test_q, docs, fused, args.depth, dev)
    ndcg = {
        "bm25": ndcg_at_k(te_bm25, test_rel, 10),
        "dense": ndcg_at_k(te_dense, test_rel, 10),
        "rrf": ndcg_at_k(fused, test_rel, 10),
        "rrf+rerank_zero_shot": ndcg_at_k(zero, test_rel, 10),
        "rrf+rerank_fine_tuned": ndcg_at_k(tuned, test_rel, 10),
    }
    row = {
        "dataset": args.dataset,
        "machine": info,
        "device": dev,
        "train_queries": len(train_q),
        "train_groups": len(groups),
        "positives_in_pool": args.positives_in_pool,
        "positives_dropped_out_of_pool": dropped,
        "test_queries": len(test_q),
        "epochs": args.epochs,
        "negatives": args.negatives,
        "lr": args.lr,
        "train_seconds": train_s,
        "train_steps": step,
        "steps_per_epoch": -(-len(groups) // args.groups_per_step),
        "groups_per_step": args.groups_per_step,
        "stopped_early": stopped_early,
        "max_train_seconds": args.max_train_seconds or None,
        "ndcg@10": ndcg,
        "delta_fine_tuned_over_bm25_points": (ndcg["rrf+rerank_fine_tuned"] - ndcg["bm25"]) * 100,
        "loss_log": log,
    }
    prev = RESULTS_DIR / "reranker_finetune.json"
    rows = [row]
    if prev.exists():
        rows = [r for r in json.loads(prev.read_text())["results"] if r["dataset"] != args.dataset]
        rows.append(row)
    path = save("reranker_finetune", {"base": BASE, "base_revision": REV, "results": rows})
    print(json.dumps(ndcg, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
