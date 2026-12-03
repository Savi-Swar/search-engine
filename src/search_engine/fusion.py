"""Hybrid fusion of ranked lists.

Two fusions, both evaluated in the README: reciprocal rank fusion (Cormack et
al. 2009, ``k = 60``) as the parameter-free baseline, and a convex combination
of min-max normalised scores with a single weight.
"""

from __future__ import annotations

from collections.abc import Sequence

Ranked = Sequence[tuple[str, float]]


def rrf(lists: Sequence[Ranked], k: int = 60, depth: int | None = None) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank(d))."""
    scores: dict[str, float] = {}
    for ranked in lists:
        for i, (doc, _) in enumerate(ranked[:depth] if depth else ranked):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def _minmax(ranked: Ranked) -> dict[str, float]:
    if not ranked:
        return {}
    vals = [s for _, s in ranked]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {d: 1.0 for d, _ in ranked}
    return {d: (s - lo) / (hi - lo) for d, s in ranked}


def convex(lexical: Ranked, dense: Ranked, alpha: float = 0.5) -> list[tuple[str, float]]:
    """alpha * minmax(lexical) + (1 - alpha) * minmax(dense); a document missing
    from one list contributes 0 from that list."""
    a, b = _minmax(lexical), _minmax(dense)
    docs = set(a) | set(b)
    fused = {d: alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0) for d in docs}
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
