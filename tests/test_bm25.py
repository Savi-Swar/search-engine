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


def test_delete_and_global_stats():
    from search_engine import InvertedIndex

    docs = [
        ("a", "the quick brown fox"),
        ("b", "the quick quick dog"),
        ("c", "a lazy dog sleeps all day long under the sun"),
        ("d", "fox and dog play in the sun"),
    ]
    whole, s1, s2 = InvertedIndex(), InvertedIndex(), InvertedIndex()
    for i, (d, t) in enumerate(docs):
        whole.add(d, t)
        (s1 if i % 2 == 0 else s2).add(d, t)
    for ix in (whole, s1, s2):
        ix.build()
    q = "quick dog sun"
    df: dict[str, int] = {}
    for seg in (s1, s2):
        for t, n in seg.term_stats(q):
            df[t] = df.get(t, 0) + n
    stats = (s1.num_docs + s2.num_docs, s1.total_len + s2.total_len, df)
    merged = sorted(s1.search(q, 10, stats) + s2.search(q, 10, stats), key=lambda h: -h[1])
    expect = whole.search(q, 10)
    assert [d for d, _ in merged] == [d for d, _ in expect]
    for (_, a), (_, b) in zip(merged, expect, strict=True):
        assert abs(a - b) < 1e-5
    # without global stats the two segments disagree with the whole index
    assert s1.search(q, 10)[0][1] != expect[0][1]

    assert whole.contains("b") and not whole.contains("zz")
    assert whole.delete("b") and not whole.delete("b") and not whole.delete("zz")
    assert whole.is_deleted("b") and whole.num_deleted == 1
    assert "b" not in [d for d, _ in whole.search("quick", 10)]
    assert "b" not in [d for d, _ in whole.search_batch(["quick"], 10)[0]]


def test_rerunning_a_subset_keeps_the_committed_row_order():
    from search_engine.bench.beir_bm25 import merge_rows

    old = [{"dataset": d, "v": 0} for d in ("scifact", "nfcorpus", "fiqa")]
    new = [{"dataset": "touche", "v": 1}, {"dataset": "scifact", "v": 1}]
    merged = merge_rows(old, new)
    assert [r["dataset"] for r in merged] == ["scifact", "nfcorpus", "fiqa", "touche"]
    assert [r["v"] for r in merged] == [1, 0, 0, 1]


def test_documents_are_indexed_whole_with_no_length_cut() -> None:
    """BM25 sees every word of a document, however long (the SPLADE runs
    read only the first 256 or 512 tokens, so any cut favours BM25)."""
    filler = " ".join(f"word{i % 997}" for i in range(20_000))
    ix = InvertedIndex()
    ix.add("long", f"{filler} zebra")
    ix.add("short", "a short note about lions")
    ix.build()
    hits = ix.search("zebra")
    assert [h[0] for h in hits] == ["long"]
