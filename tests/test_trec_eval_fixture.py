"""Our nDCG@10 against trec_eval on Pyserini's own SciFact run.

The fixture is Pyserini's BM25 run on SciFact (top 10 per query, enough for
nDCG@10), the BEIR test qrels, and the per-query and mean ``ndcg_cut_10`` that
``pyserini.eval.trec_eval -q -c -m ndcg_cut.10`` printed for it (four
decimals, trec_eval's own precision).
"""

import json
from pathlib import Path

from search_engine.evaluation import ndcg_at_k

FIXTURE = Path(__file__).parent / "fixtures" / "trec_eval_scifact_top10.json"


def test_ndcg_matches_trec_eval_per_query_and_mean():
    fx = json.loads(FIXTURE.read_text())
    run = {q: [(d, s) for d, s in hits] for q, hits in fx["run"].items()}
    qrels = fx["qrels"]
    expected = fx["trec_eval"]["ndcg_cut_10_per_query"]
    assert len(expected) == 300
    for q, value in expected.items():
        ours = ndcg_at_k({q: run[q]}, {q: qrels[q]}, 10)
        assert round(ours, 4) == value, (q, ours, value)
    assert round(ndcg_at_k(run, qrels, 10), 4) == fx["trec_eval"]["ndcg_cut_10_all"]
