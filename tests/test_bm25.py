import math

import pytest

from search_engine import InvertedIndex


def build(docs: dict[str, str], k1: float = 0.9, b: float = 0.4) -> InvertedIndex:
    ix = InvertedIndex(k1=k1, b=b)
    for d, t in docs.items():
        ix.add(d, t)
    ix.build()
    return ix


DOCS = {
    "d0": "the quick brown fox",
    "d1": "the quick quick dog",
    "d2": "a lazy dog sleeps all day long under the sun",
}


def test_counts() -> None:
    ix = build(DOCS)
    assert ix.num_docs == 3
    assert ix.num_terms == 11


def test_ranking_and_scores() -> None:
    ix = build(DOCS)
    hits = ix.search("quick dog", k=10)
    assert hits[0][0] == "d1"
    assert all(s > 0 and math.isfinite(s) for _, s in hits)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_matches_closed_form() -> None:
    ix = build(DOCS)
    ((doc, score),) = ix.search("fox", k=5)
    assert doc == "d0"
    idf = math.log(1 + 2.5 / 1.5)
    avg = 14 / 3
    norm = 0.9 * (1 - 0.4 + 0.4 * 3 / avg)
    assert score == pytest.approx(idf * 1.9 / (1 + norm), rel=1e-5)


def test_top_k_and_batch_agree() -> None:
    ix = build(DOCS)
    single = [ix.search(q, k=2) for q in ["quick", "dog", "sun"]]
    batch = ix.search_batch(["quick", "dog", "sun"], k=2)
    assert single == batch
    assert all(len(h) <= 2 for h in batch)


def test_unknown_term_and_lifecycle() -> None:
    ix = build(DOCS)
    assert ix.search("zebra") == []
    with pytest.raises(ValueError):
        ix.add("x", "too late")
    fresh = InvertedIndex()
    with pytest.raises(ValueError):
        fresh.search("quick")
