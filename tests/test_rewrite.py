from search_engine import InvertedIndex, analyze
from search_engine.rewrite import RM3, relevance_model, rm3_terms

DOCS = {
    "d1": "sparse retrieval expands queries with learned term weights",
    "d2": "learned sparse retrieval uses term weights from a language model",
    "d3": "graph neural networks for molecules",
    "d4": "term weights learned for expansion in retrieval models",
}


def _index() -> InvertedIndex:
    ix = InvertedIndex()
    for i, t in DOCS.items():
        ix.add(i, t)
    ix.build()
    return ix


def test_relevance_model_sums_to_one_and_prefers_shared_terms() -> None:
    fb = [("d1", 2.0), ("d2", 1.0)]
    rm = relevance_model(fb, lambda d: analyze(DOCS[d]), fb_terms=5)
    assert abs(sum(rm.values()) - 1.0) < 1e-9 and len(rm) == 5
    top = max(rm, key=rm.get)
    assert top in {"spars", "retriev", "weight", "term", "learn"}
    assert relevance_model([], lambda d: [], 5) == {}


def test_rm3_terms_keep_the_original_query_weight() -> None:
    terms = dict(rm3_terms("sparse retrieval", [("d1", 1.0)], lambda d: analyze(DOCS[d]), 4, 0.5))
    assert abs(sum(terms.values()) - 1.0) < 1e-9
    assert terms["spars"] >= 0.25 and terms["retriev"] >= 0.25


def test_weighted_search_with_integer_weights_equals_plain_search() -> None:
    ix = _index()
    plain = ix.search("term weights weights", 4)
    weighted = ix.search_weighted([("term", 1.0), ("weight", 2.0)], 4)
    assert [d for d, _ in plain] == [d for d, _ in weighted]
    assert all(abs(a - b) < 1e-5 for (_, a), (_, b) in zip(plain, weighted, strict=True))


def test_rm3_expansion_finds_a_document_without_the_query_words() -> None:
    ix = _index()
    rm3 = RM3(ix, DOCS, fb_docs=2, fb_terms=8, original_weight=0.5)
    assert "d4" not in [d for d, _ in ix.search("sparse", 10)]
    assert "d4" in [d for d, _ in rm3.search("sparse", 10)]
    assert rm3.search("zzzz") == []
