"""Two ways a BM25 run ranks tied scores, and the hits a run keeps to re-sort them.

trec_eval ranks a run by score, highest first, and equal scores by document
id, highest first (``evaluation.trec_order``). Anserini's run files decide
the order before trec_eval sees them (``SearchCollection`` and
``ScoreTiesAdjusterReranker`` on its main branch, read on 2026-12-15):

- the searcher sorts by score, then by id as a string, lowest first;
- the reranker rounds each score to four decimals and, where a score is
  within 1e-4 of the one before it, subtracts 1e-6 times its place in the
  tie, all in 32-bit floats, without reordering anything;
- ``RunOutputWriter`` writes the score with ``%f`` (six decimals);
- trec_eval then sorts by the written score, so it keeps that order unless
  two written scores are still equal.

Lucene's BM25 (version 8 on) leaves ``(k1 + 1)`` out of the numerator, so its
scores are this engine's divided by ``k1 + 1``; the emulation divides before
rounding. It computes the division in 32-bit floats, as Lucene's score is
one, but not with Lucene's own operation order, so a score that sits at a
rounding boundary can land on the other side of it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from search_engine.evaluation import trec_order

TIE = np.float32(1e-4)
NUDGE = np.float32(1e-6)


def anserini_scores(hits: Sequence[tuple[str, float]], k1: float) -> list[tuple[str, float]]:
    """The hits as Anserini's run file would hold them: in its order (score,
    then id lowest first), each score on Lucene's scale, rounded and nudged
    as ``ScoreTiesAdjusterReranker`` does, then written with six decimals."""
    ranked = sorted(hits, key=lambda h: (-h[1], h[0]))
    scale = np.float32(k1 + 1.0)
    out: list[tuple[str, float]] = []
    prev = np.float32(0.0)
    dup = 0
    for i, (pid, score) in enumerate(ranked):
        x = np.float32(np.float32(score) / scale)
        # Java: (float) (Math.round(x * 1e4d) / 1e4d), Math.round being floor(v + 0.5)
        s = np.float32(math.floor(float(x) * 1e4 + 0.5) / 1e4)
        if i == 0 or np.float32(prev - s) > TIE:
            dup = 0
        else:
            dup += 1
            s = np.float32(s - np.float32(NUDGE * np.float32(dup)))
        prev = s
        out.append((pid, float(f"{float(s):.6f}")))
    return out


def anserini_order(hits: Sequence[tuple[str, float]], k1: float) -> list[tuple[str, float]]:
    """The order trec_eval ranks Anserini's run file of these hits in."""
    return trec_order(anserini_scores(hits, k1))


PID_PREFIX = "msmarco_passage_"


def short_score(score: float) -> float:
    """A 32-bit score as the shortest decimal that reads back to the same
    32-bit float: equal scores stay equal and the order is kept."""
    return float(str(np.float32(score)))


def short_pid(pid: str) -> str:
    """A passage id without the prefix every MS MARCO v2 id shares."""
    return pid.removeprefix(PID_PREFIX)


def kept_hits(hits: Sequence[tuple[str, float]], k: int, margin: float) -> list[tuple[str, float]]:
    """The hits a re-sort of the top ``k`` needs: the first ``k`` by score,
    and every other hit within ``margin`` of the ``k``-th score, so that any
    order by score and then id puts the same hits in the first ``k``."""
    ranked = sorted(hits, key=lambda h: (-h[1], h[0]))
    if len(ranked) <= k:
        return ranked
    floor = ranked[k - 1][1] - margin
    return [h for i, h in enumerate(ranked) if i < k or h[1] >= floor]
