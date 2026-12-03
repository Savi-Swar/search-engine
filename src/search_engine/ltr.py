"""Learning to rank from clicks.

Clicks are biased: people click what is shown high, whatever it is. The
pairs used here are the classic position-robust ones (Joachims, 2002): a
clicked result is preferred to every unclicked result shown *above* it
("skip-above"), since the user saw and passed over those. A linear model over
per-(query, document) features is fitted to those pairs with logistic loss on
feature differences (a RankNet with no hidden layer), by plain gradient
descent in numpy.

Features are computed for a candidate pool (the union of several first-stage
rankers' top lists), so the learned ranker reorders candidates the offline
ranker may not have shown first: that is how it can beat the ranker whose
results produced the clicks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

FEATURES = (
    "bm25",  # score, divided by the query's top score
    "bm25_rr",  # 1 / rank in the BM25 list (0 if absent)
    "bm25_b0_rr",  # 1 / rank with no length normalisation
    "dense",  # cosine similarity (0 if no dense ranker)
    "dense_rr",  # 1 / rank in the dense list
    "title_overlap",  # fraction of query terms in the title
    "log_len",  # log(1 + document length in words) / 10
)


@dataclass
class Candidate:
    doc_id: str
    features: np.ndarray


def reciprocal_ranks(ranked: Sequence[tuple[str, float]]) -> dict[str, float]:
    return {d: 1.0 / r for r, (d, _) in enumerate(ranked, 1)}


def candidates(
    query: str,
    lists: Mapping[str, Sequence[tuple[str, float]]],
    titles: Mapping[str, str],
    lengths: Mapping[str, int],
    pool: int = 50,
) -> list[Candidate]:
    """Feature vectors for the union of the top-``pool`` of every list in
    ``lists`` (keys ``bm25``, ``bm25_b0``, optionally ``dense``)."""
    bm25 = list(lists.get("bm25", []))[:pool]
    b0 = list(lists.get("bm25_b0", []))[:pool]
    dense = list(lists.get("dense", []))[:pool]
    top = bm25[0][1] if bm25 and bm25[0][1] > 0 else 1.0
    bm25_score = dict(bm25)
    dense_score = dict(dense)
    rr = {
        "bm25": reciprocal_ranks(bm25),
        "bm25_b0": reciprocal_ranks(b0),
        "dense": reciprocal_ranks(dense),
    }
    q_terms = {t for t in query.lower().split() if len(t) > 2}
    ids = list(dict.fromkeys([d for d, _ in bm25] + [d for d, _ in b0] + [d for d, _ in dense]))
    out = []
    for d in ids:
        t_terms = set(titles.get(d, "").lower().split())
        overlap = len(q_terms & t_terms) / len(q_terms) if q_terms else 0.0
        f = np.array(
            [
                bm25_score.get(d, 0.0) / top,
                rr["bm25"].get(d, 0.0),
                rr["bm25_b0"].get(d, 0.0),
                dense_score.get(d, 0.0),
                rr["dense"].get(d, 0.0),
                overlap,
                math.log1p(lengths.get(d, 0)) / 10,
            ],
            dtype=np.float64,
        )
        out.append(Candidate(d, f))
    return out


def skip_above_pairs(shown: Sequence[str], clicked: set[str]) -> list[tuple[str, str]]:
    """(preferred, other) pairs: each clicked result over every unclicked
    result ranked above it."""
    pairs = []
    for i, d in enumerate(shown):
        if d in clicked:
            pairs.extend((d, above) for above in shown[:i] if above not in clicked)
    return pairs


class LinearRanker:
    def __init__(self, weights: np.ndarray | None = None) -> None:
        self.w = np.zeros(len(FEATURES)) if weights is None else np.asarray(weights, float)

    def score(self, cands: Sequence[Candidate]) -> list[tuple[str, float]]:
        ranked = [(c.doc_id, float(c.features @ self.w)) for c in cands]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked

    def fit(
        self,
        diffs: np.ndarray,
        epochs: int = 200,
        lr: float = 0.5,
        l2: float = 1e-3,
    ) -> list[float]:
        """Logistic loss on ``diffs`` (rows: preferred minus other features).
        Returns the loss per epoch."""
        losses = []
        n = max(1, len(diffs))
        for _ in range(epochs):
            margin = diffs @ self.w
            p = 1.0 / (1.0 + np.exp(-margin))
            loss = float(np.mean(np.logaddexp(0.0, -margin)) + l2 * self.w @ self.w)
            grad = -(diffs.T @ (1.0 - p)) / n + 2 * l2 * self.w
            self.w -= lr * grad
            losses.append(loss)
        return losses


def pair_diffs(pairs: Sequence[tuple[str, str]], feats: Mapping[str, np.ndarray]) -> np.ndarray:
    rows = [feats[a] - feats[b] for a, b in pairs if a in feats and b in feats]
    return np.array(rows) if rows else np.zeros((0, len(FEATURES)))
