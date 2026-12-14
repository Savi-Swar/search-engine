"""Retrieval metrics computed the way ``trec_eval`` computes them.

``ndcg_at_k`` matches ``trec_eval -m ndcg_cut.k``: gain is the graded
relevance, discount is ``log2(rank + 1)`` with ranks starting at 1, and the
ideal ranking uses every judged document for the query. Queries with no
positive judgement are skipped, as ``trec_eval -c`` does for nDCG.
``mrr_at_k`` matches ``trec_eval -c -M k -m recip_rank``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

Run = Mapping[str, Sequence[tuple[str, float]]]
Qrels = Mapping[str, Mapping[str, int]]


def ndcg_at_k(run: Run, qrels: Qrels, k: int = 10) -> float:
    total = 0.0
    n = 0
    for qid, judged in qrels.items():
        if not any(r > 0 for r in judged.values()):
            continue
        n += 1
        ranked = run.get(qid, [])
        dcg = 0.0
        for i, (doc, _) in enumerate(ranked[:k]):
            rel = judged.get(doc, 0)
            if rel > 0:
                dcg += rel / math.log2(i + 2)
        ideal = sorted((r for r in judged.values() if r > 0), reverse=True)[:k]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
        total += dcg / idcg if idcg > 0 else 0.0
    return total / n if n else 0.0


def ndcg_by_query(run: Run, qrels: Qrels, k: int = 10) -> dict[str, float]:
    """nDCG@k of each query ``ndcg_at_k`` counts; their mean is ``ndcg_at_k``."""
    return {
        qid: ndcg_at_k(run, {qid: judged}, k)
        for qid, judged in qrels.items()
        if any(r > 0 for r in judged.values())
    }


def recall_at_k(run: Run, qrels: Qrels, k: int = 100) -> float:
    total = 0.0
    n = 0
    for qid, judged in qrels.items():
        relevant = {d for d, r in judged.items() if r > 0}
        if not relevant:
            continue
        n += 1
        got = {doc for doc, _ in run.get(qid, [])[:k]}
        total += len(got & relevant) / len(relevant)
    return total / n if n else 0.0


def trec_order(hits: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """A query's hits in the order ``trec_eval`` ranks them: by score, highest
    first, and among equal scores by document id, highest first (it ignores the
    rank column of a run file)."""
    return sorted(hits, key=lambda h: (h[1], h[0]), reverse=True)


def mrr_at_k(run: Run, qrels: Qrels, k: int = 10, trec_ties: bool = False) -> float:
    """Mean reciprocal rank of the first relevant hit in the top ``k``, as
    ``trec_eval -c -M k -m recip_rank``: a query with no relevant hit there
    counts 0, and queries with no positive judgement are skipped.
    ``trec_ties`` re-sorts each query's hits with ``trec_order`` first."""
    total = 0.0
    n = 0
    for qid, judged in qrels.items():
        if not any(r > 0 for r in judged.values()):
            continue
        n += 1
        hits = run.get(qid, [])
        if trec_ties:
            hits = trec_order(hits)
        for i, (doc, _) in enumerate(hits[:k]):
            if judged.get(doc, 0) > 0:
                total += 1.0 / (i + 1)
                break
    return total / n if n else 0.0


def write_trec_run(run: Run, path: Path, tag: str = "ours") -> None:
    with path.open("w") as f:
        for qid, ranked in run.items():
            for i, (doc, score) in enumerate(ranked):
                f.write(f"{qid} Q0 {doc} {i + 1} {score:.6f} {tag}\n")


def read_trec_run(path: Path) -> dict[str, list[tuple[str, float]]]:
    run: dict[str, list[tuple[str, float]]] = {}
    with path.open() as f:
        for line in f:
            qid, _, doc, _rank, score, *_ = line.split()
            run.setdefault(qid, []).append((doc, float(score)))
    for ranked in run.values():
        ranked.sort(key=lambda x: -x[1])
    return run


def recall_at_k_ann(found: Sequence[Sequence[int]], truth: Sequence[Sequence[int]]) -> float:
    """ANN recall@k: mean fraction of the true k nearest found, k = len(truth[i])."""
    total = 0.0
    for got, true in zip(found, truth, strict=True):
        total += len(set(got) & set(true)) / len(true)
    return total / len(truth) if truth else 0.0
