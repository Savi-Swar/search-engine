"""Query rewriting by pseudo-relevance feedback (RM3).

RM3 (Abdul-Jaleel et al., 2004; the variant Anserini and Pyserini ship) runs
the query, treats the top ``fb_docs`` results as relevant, and builds a
relevance model: each term's probability in a feedback document, weighted by
that document's normalised score, summed over documents. The ``fb_terms``
most probable terms form an expansion that is interpolated with the original
query (``original_weight``), and the weighted query is run again with
:meth:`InvertedIndex.search_weighted`. Terms are the analyzer's stems, so the
expansion is in the index's own vocabulary.

On BEIR, RM3 is known to help some collections and hurt others;
``bench/beir_rm3.py`` measures it against our plain BM25 per dataset.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping

from search_engine import analyze


def relevance_model(
    feedback: list[tuple[str, float]],
    doc_terms: Callable[[str], list[str]],
    fb_terms: int,
) -> dict[str, float]:
    """P(term | relevance) over the feedback documents, top ``fb_terms``,
    renormalised to sum to 1."""
    total = sum(s for _, s in feedback)
    if total <= 0:
        return {}
    model: Counter[str] = Counter()
    for doc_id, score in feedback:
        terms = doc_terms(doc_id)
        if not terms:
            continue
        w = score / total
        for t, c in Counter(terms).items():
            if t.isdigit() or len(t) < 2:
                continue
            model[t] += w * c / len(terms)
    top = model.most_common(fb_terms)
    z = sum(v for _, v in top)
    return {t: v / z for t, v in top} if z else {}


def rm3_terms(
    query: str,
    feedback: list[tuple[str, float]],
    doc_terms: Callable[[str], list[str]],
    fb_terms: int = 10,
    original_weight: float = 0.5,
) -> list[tuple[str, float]]:
    """Weighted terms of the expanded query."""
    q = Counter(analyze(query))
    n = sum(q.values())
    if not n:
        return []
    weights: Counter[str] = Counter({t: original_weight * c / n for t, c in q.items()})
    for t, p in relevance_model(feedback, doc_terms, fb_terms).items():
        weights[t] += (1 - original_weight) * p
    return sorted(weights.items(), key=lambda x: (-x[1], x[0]))


class RM3:
    """Two-pass search over an :class:`InvertedIndex` (or anything with
    ``search`` and ``search_weighted``) and the texts it was built from."""

    def __init__(
        self,
        index,
        texts: Mapping[str, str],
        fb_docs: int = 10,
        fb_terms: int = 10,
        original_weight: float = 0.5,
    ) -> None:
        self.index = index
        self.texts = texts
        self.fb_docs = fb_docs
        self.fb_terms = fb_terms
        self.original_weight = original_weight
        self._cache: dict[str, list[str]] = {}

    def doc_terms(self, doc_id: str) -> list[str]:
        if doc_id not in self._cache:
            if len(self._cache) > 100_000:
                self._cache.clear()
            self._cache[doc_id] = analyze(self.texts.get(doc_id, ""))
        return self._cache[doc_id]

    def expand(self, query: str) -> list[tuple[str, float]]:
        feedback = self.index.search(query, self.fb_docs)
        return rm3_terms(query, feedback, self.doc_terms, self.fb_terms, self.original_weight)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        terms = self.expand(query)
        return self.index.search_weighted(terms, k) if terms else []
