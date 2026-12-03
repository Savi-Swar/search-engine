"""Does team-draft interleaving detect a known-better ranker, and how many
queries does it need?

    uv run python -m search_engine.bench.interleaving_sim scifact --users 2000

Ranker A is our BM25 (k1 = 0.9, b = 0.4). Ranker B is the same index with
length normalisation switched off (b = 0), which is worse on BEIR (its nDCG@10
is printed next to A's). Simulated users follow a cascade click model driven by
the BEIR qrels: scanning the interleaved top-10 from the top, a user clicks a
relevant document with probability ``--p-click`` and stops after a click with
probability ``--p-stop``; non-relevant documents are never clicked. The
impressions and clicks go through :class:`search_engine.clicks.ClickLog` exactly
as the serving layer writes them, and the result is the win rate of A with its
confidence interval after 50, 100, 200, ... queries. The real-traffic
experiment in the roadmap replaces the simulated users with people; this
script shows the harness is wired correctly and gives the sample size the live
test will need for a given gap.
"""

from __future__ import annotations

import argparse
import random
import tempfile
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries
from search_engine.bench.util import machine, save
from search_engine.clicks import ClickLog, team_draft
from search_engine.evaluation import ndcg_at_k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="scifact")
    ap.add_argument("--users", type=int, default=2000, help="simulated queries (with replacement)")
    ap.add_argument("--p-click", type=float, default=0.7)
    ap.add_argument("--p-stop", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    d = download(args.dataset)
    queries, qrels = judged_queries(d)
    ix_a = InvertedIndex(0.9, 0.4)
    for doc_id, text in iter_corpus(d):
        ix_a.add(doc_id, text)
    ix_a.build()
    # Ranker B: the same index with b = 0 (no length normalisation).
    ix_b = InvertedIndex(0.9, 0.0)
    for doc_id, text in iter_corpus(d):
        ix_b.add(doc_id, text)
    ix_b.build()
    qids = list(queries)
    run_a = {q: ix_a.search(queries[q], 10) for q in qids}
    run_b = {q: ix_b.search(queries[q], 10) for q in qids}
    ndcg_a = ndcg_at_k(run_a, qrels, 10)
    ndcg_b = ndcg_at_k(run_b, qrels, 10)

    tmp = Path(tempfile.mkdtemp(prefix="interleave-")) / "clicks.jsonl"
    log = ClickLog(tmp)
    checkpoints = [50, 100, 200, 500, 1000, 2000, 5000]
    curve = []
    for i in range(1, args.users + 1):
        q = rng.choice(qids)
        docs, teams = team_draft([x for x, _ in run_a[q]], [x for x, _ in run_b[q]], 10, rng)
        qid = log.log_impression(queries[q], "bm25", "bm25-b0", docs, teams)
        rel = qrels.get(q, {})
        for rank, doc in enumerate(docs, 1):
            if rel.get(doc, 0) > 0 and rng.random() < args.p_click:
                log.log_click(qid, doc, rank)
                if rng.random() < args.p_stop:
                    break
        if i in checkpoints or i == args.users:
            r = log.evaluate()
            curve.append({"queries": i, **r.to_json()})
    tmp.unlink(missing_ok=True)

    payload = {
        "machine": machine(),
        "dataset": args.dataset,
        "ranker_a": {"name": "bm25 k1=0.9 b=0.4", "ndcg@10": ndcg_a},
        "ranker_b": {"name": "bm25 k1=0.9 b=0", "ndcg@10": ndcg_b},
        "click_model": {"cascade": True, "p_click_relevant": args.p_click, "p_stop": args.p_stop},
        "curve": curve,
    }
    path = save("interleaving_sim", payload)
    print(f"{args.dataset}: A nDCG@10 {ndcg_a:.4f}, B nDCG@10 {ndcg_b:.4f}")
    print("| queries | decided | wins A | wins B | ties | win rate A | 95% CI |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for c in curve:
        if c["win_rate_a"] is None:
            continue
        print(
            f"| {c['queries']} | {c['decided']} | {c['wins_a']} | {c['wins_b']} | {c['ties']} | "
            f"{c['win_rate_a']:.3f} | {c['ci95_low']:.3f}-{c['ci95_high']:.3f} |"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
