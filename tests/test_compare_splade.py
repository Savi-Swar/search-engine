import pytest

from search_engine.bench.compare_splade import compare


def payload(by_query: dict[str, dict[str, float]], q_len: int = 64) -> dict:
    return {
        "results": [
            {
                "dataset": name,
                "q_len": q_len,
                "ndcg@10": sum(per.values()) / len(per),
                "ndcg@10_by_query": per,
            }
            for name, per in by_query.items()
        ]
    }


def test_identical_runs_change_nothing() -> None:
    run = payload({"scifact": {"a": 0.5, "b": 0.2, "c": 0.9}})
    out = compare(run, run)
    assert out["mean_delta_points"] == 0 and out["mean_ci95_points"] == [0.0, 0.0]


def test_a_uniform_gain_is_reported_in_points_with_a_tight_interval() -> None:
    base = payload({"scifact": {"a": 0.5, "b": 0.2}, "nfcorpus": {"x": 0.1, "y": 0.3}})
    cand = payload({"scifact": {"a": 0.6, "b": 0.3}, "nfcorpus": {"x": 0.1, "y": 0.3}})
    out = compare(base, cand)
    sci = next(d for d in out["datasets"] if d["dataset"] == "scifact")
    assert sci["delta_points"] == pytest.approx(10.0)
    assert sci["ci95_points"] == pytest.approx([10.0, 10.0])
    assert (sci["queries_better"], sci["queries_worse"]) == (2, 0)
    assert out["mean_delta_points"] == pytest.approx(5.0)


def test_a_mixed_change_gets_an_interval_around_zero() -> None:
    base = payload({"d": {str(i): 0.5 for i in range(200)}})
    cand = payload({"d": {str(i): 0.5 + (0.1 if i % 2 else -0.1) for i in range(200)}})
    lo, hi = compare(base, cand)["mean_ci95_points"]
    assert lo < 0 < hi


def test_runs_over_different_queries_or_without_per_query_scores_are_refused() -> None:
    with pytest.raises(SystemExit, match="different queries"):
        compare(payload({"d": {"a": 0.1}}), payload({"d": {"b": 0.1}}))
    bare = {"results": [{"dataset": "d", "q_len": 64, "ndcg@10": 0.1}]}
    with pytest.raises(SystemExit, match="no per-query"):
        compare(bare, bare)
    with pytest.raises(SystemExit, match="no dataset in common"):
        compare(payload({"d": {"a": 0.1}}), payload({"e": {"a": 0.1}}))


def test_a_bm25_baseline_is_not_filtered_by_query_length() -> None:
    per = {"scifact": {"a": 0.5, "b": 0.2}}
    bm25 = {"ranker": "bm25", "results": [{**r, "q_len": None} for r in payload(per)["results"]]}
    cand = payload({"scifact": {"a": 0.7, "b": 0.2}})
    assert compare(bm25, cand)["mean_delta_points"] == pytest.approx(10.0)
    # the same rows without the marker are filtered out at q_len 64
    with pytest.raises(SystemExit):
        compare({"results": bm25["results"]}, cand)
