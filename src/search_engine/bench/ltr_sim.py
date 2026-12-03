"""Train a ranker from simulated clicks and test it by interleaving.

    uv run python -m search_engine.bench.ltr_sim scifact --dense

1. **Logging.** Simulated users issue the BEIR *train* queries and see the
   offline ranker's top 10 (our BM25). They follow a cascade model on the
   qrels: scanning from the top, a relevant result is clicked with probability
   ``--p-click``, a non-relevant one with ``--p-noise`` (people misclick), and
   the user stops after a click with probability ``--p-stop``. Clicks go
   through :class:`~search_engine.clicks.ClickLog` as in serving.
2. **Training.** Skip-above pairs from the log train a linear ranker over
   features of a candidate pool (BM25, BM25 without length normalisation and,
   with ``--dense``, the bi-encoder used in ``beir_hybrid.py``).
3. **Test.** On the held-out *test* queries, new simulated users see a
   team-draft interleaving of the click-trained ranker and the offline ranker.
   Reported: the click-trained ranker's win rate with a 95% interval (the
   roadmap's target is 55% or more), and both rankers' nDCG@10 on the test
   qrels.

The train and test query sets are disjoint, so the ranker cannot memorise the
documents it is evaluated on. Simulated users are a stand-in for real ones;
the README reports this as a simulation.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.util import machine, save
from search_engine.clicks import ClickLog, team_draft
from search_engine.evaluation import ndcg_at_k
from search_engine.ltr import FEATURES, LinearRanker, candidates, pair_diffs, skip_above_pairs


def simulate_clicks(
    shown: list[str],
    rel: dict[str, int],
    rng: random.Random,
    p_click: float,
    p_noise: float,
    p_stop: float,
) -> list[int]:
    """Ranks (1-based) clicked by one cascade user."""
    clicks = []
    for rank, doc in enumerate(shown, 1):
        p = p_click if rel.get(doc, 0) > 0 else p_noise
        if rng.random() < p:
            clicks.append(rank)
            if rng.random() < p_stop:
                break
    return clicks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="scifact")
    ap.add_argument("--train-users", type=int, default=5000)
    ap.add_argument("--test-users", type=int, default=5000)
    ap.add_argument("--p-click", type=float, default=0.7)
    ap.add_argument("--p-noise", type=float, default=0.05)
    ap.add_argument("--p-stop", type=float, default=0.5)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--dense", action="store_true", help="add the bi-encoder as features")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    d = download(args.dataset)
    docs = dict(iter_corpus(d))
    titles = {}
    with (d / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            titles[row["_id"]] = row.get("title") or ""
    lengths = {i: len(t.split()) for i, t in docs.items()}
    train_q, train_rel = judged_queries(d, "train")
    test_q, test_rel = judged_queries(d, "test")

    ix = InvertedIndex(0.9, 0.4)
    ix_b0 = InvertedIndex(0.9, 0.0)
    for i, t in docs.items():
        ix.add(i, t)
        ix_b0.add(i, t)
    ix.build()
    ix_b0.build()

    dense_runs: dict[str, list[tuple[str, float]]] = {}
    if args.dense:
        from search_engine.dense import DEFAULT_MODEL, DenseIndex, Encoder, encode_corpus_cached

        enc = Encoder(DEFAULT_MODEL)
        root = Path(__file__).resolve().parents[3] / "data" / "embeddings"
        emb = encode_corpus_cached(
            enc, docs, root / f"{args.dataset}.{DEFAULT_MODEL.replace('/', '_')}.npy"
        )
        dix = DenseIndex(list(docs), emb)
        allq = {**train_q, **test_q}
        qids = list(allq)
        qemb = enc.encode([allq[q] for q in qids], query=True)
        dense_runs = dict(zip(qids, dix.search_batch(qemb, k=args.pool, ef=256), strict=True))

    def lists(qid: str, text: str) -> dict:
        out = {"bm25": ix.search(text, args.pool), "bm25_b0": ix_b0.search(text, args.pool)}
        if qid in dense_runs:
            out["dense"] = dense_runs[qid]
        return out

    # 1. logging on train queries with the offline ranker
    log = ClickLog(Path(tempfile.mkdtemp(prefix="ltr-")) / "train_clicks.jsonl")
    train_ids = list(train_q)
    feats: dict[str, dict[str, np.ndarray]] = {}
    pairs_by_q: dict[str, list[tuple[str, str]]] = {}
    shown_cache: dict[str, list[str]] = {}
    for _ in range(args.train_users):
        q = rng.choice(train_ids)
        if q not in shown_cache:
            ls = lists(q, train_q[q])
            shown_cache[q] = [x for x, _ in ls["bm25"][:10]]
            feats[q] = {
                c.doc_id: c.features for c in candidates(train_q[q], ls, titles, lengths, args.pool)
            }
        shown = shown_cache[q]
        qid = log.log_impression(train_q[q], "bm25", "bm25", shown, ["a"] * len(shown))
        clicks = simulate_clicks(
            shown, train_rel.get(q, {}), rng, args.p_click, args.p_noise, args.p_stop
        )
        for r in clicks:
            log.log_click(qid, shown[r - 1], r)
        clicked = {shown[r - 1] for r in clicks}
        pairs_by_q.setdefault(q, []).extend(skip_above_pairs(shown, clicked))
    diffs = np.concatenate(
        [pair_diffs(p, feats[q]) for q, p in pairs_by_q.items() if p]
        or [np.zeros((0, len(FEATURES)))]
    )

    # 2. training
    ranker = LinearRanker()
    losses = ranker.fit(diffs)

    # 3. test: interleave on held-out queries
    test_ids = list(test_q)
    offline_run, learned_run = {}, {}
    for q in test_ids:
        ls = lists(q, test_q[q])
        offline_run[q] = ls["bm25"][:10]
        learned_run[q] = ranker.score(candidates(test_q[q], ls, titles, lengths, args.pool))[:10]
    tlog = ClickLog(Path(tempfile.mkdtemp(prefix="ltr-")) / "test_clicks.jsonl")
    checkpoints = {100, 200, 500, 1000, 2000, 5000, 10000}
    curve = []
    for i in range(1, args.test_users + 1):
        q = rng.choice(test_ids)
        a = [x for x, _ in learned_run[q]]
        b = [x for x, _ in offline_run[q]]
        shown, teams = team_draft(a, b, 10, rng)
        qid = tlog.log_impression(test_q[q], "learned", "bm25", shown, teams)
        for r in simulate_clicks(
            shown, test_rel.get(q, {}), rng, args.p_click, args.p_noise, args.p_stop
        ):
            tlog.log_click(qid, shown[r - 1], r)
        if i in checkpoints or i == args.test_users:
            curve.append({"queries": i, **tlog.evaluate().to_json()})

    payload = {
        "machine": machine(),
        "dataset": args.dataset,
        "train_queries": len(train_q),
        "test_queries": len(test_q),
        "click_model": {
            "cascade": True,
            "p_click_relevant": args.p_click,
            "p_click_nonrelevant": args.p_noise,
            "p_stop": args.p_stop,
        },
        "features": list(FEATURES),
        "dense": args.dense,
        "pool": args.pool,
        "train_users": args.train_users,
        "train_pairs": len(diffs),
        "weights": dict(zip(FEATURES, map(float, ranker.w), strict=True)),
        "train_loss_first_last": [losses[0], losses[-1]] if losses else None,
        "ndcg@10_test": {
            "offline_bm25": ndcg_at_k(offline_run, test_rel, 10),
            "click_trained": ndcg_at_k(learned_run, test_rel, 10),
        },
        "interleaving": curve,
    }
    out = f"ltr_sim_{args.dataset}{'_dense' if args.dense else ''}"
    print(f"wrote {save(out, payload)}")
    last = curve[-1]
    print(
        f"{args.dataset}: nDCG@10 offline {payload['ndcg@10_test']['offline_bm25']:.4f}, "
        f"click-trained {payload['ndcg@10_test']['click_trained']:.4f}; "
        f"win rate {last['win_rate_a']}, CI {last['ci95_low']}-{last['ci95_high']}"
    )


if __name__ == "__main__":
    main()
