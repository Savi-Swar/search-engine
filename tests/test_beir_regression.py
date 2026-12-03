"""The headline BM25 claim, checked against the committed results.

Fails if any dataset in ``results/beir_bm25.json`` is more than one nDCG@10
point from its Pyserini reference, if a row lacks the Lucene-norms column or
its run metadata, or if the README's mean gap no longer matches the rows.
"""

import json
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_every_measured_dataset_is_within_one_point_of_lucene():
    ours = load("beir_bm25")
    ref = load("pyserini_bm25")
    rows = ours["results"]
    assert len(rows) >= 5  # the quarter's target names five datasets
    for r in rows:
        assert r["dataset"] in ref, f"{r['dataset']} has no Pyserini reference"
        gap = (r["ndcg@10"] - ref[r["dataset"]]["ndcg@10"]) * 100
        assert abs(gap) < 1.0, f"{r['dataset']}: {gap:+.2f} points"
        assert "ndcg@10_lucene_norms" in r
        assert r["num_queries"] == ref[r["dataset"]]["num_queries"]
        m = r["machine"]
        assert {"loadavg_at_start", "rayon_threads", "extension_build"} <= m.keys()
        assert m["extension_build"] != "debug"


def test_recorded_mean_gap_matches_rows():
    ours = load("beir_bm25")
    ref = load("pyserini_bm25")
    gaps = [(r["ndcg@10"] - ref[r["dataset"]]["ndcg@10"]) * 100 for r in ours["results"]]
    assert abs(statistics.mean(gaps) - ours["mean_delta_ndcg10_points"]) < 1e-9
