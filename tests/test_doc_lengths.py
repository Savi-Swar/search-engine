from search_engine.bench.doc_lengths import summarize


def test_summary_counts_documents_a_length_would_cut() -> None:
    out = summarize([100, 129, 200, 257, 300])
    assert out["docs"] == 5 and out["median_tokens"] == 200 and out["p90_tokens"] == 257
    assert out["share_over_128"] == 0.8 and out["share_over_256"] == 0.4
