"""The +7 row's scorer, on made-up rows."""

from __future__ import annotations

import json

import pytest

from search_engine.bench import rerank13_score as rs
from search_engine.bench.splade13 import ALL


def payloads(bm=0.40, fs=0.45, ce=0.50, n=4, sha="m" * 64):
    """BM25, first stage and reranked nDCG@10 per query: every query of every
    dataset at the given value, so each delta is exact."""
    qs = [f"q{i}" for i in range(n)]
    bm25 = {"ranker": "bm25", "results": []}
    rows = []
    for d in ALL:
        bm25["results"].append(
            {"dataset": d, "ndcg@10": bm, "ndcg@10_by_query": dict.fromkeys(qs, bm)}
        )
        rows.append(
            {
                "dataset": d,
                "ndcg@10": ce,
                "ndcg@10_by_query": dict.fromkeys(qs, ce),
                "first_stage_ndcg@10": fs,
                "first_stage_ndcg@10_by_query": dict.fromkeys(qs, fs),
                "model_sha256": sha,
                "pairs": 100 * n,
                "score_s": 1.0,
            }
        )
    reranks = [{"results": rows[:8]}, {"results": rows[8:11]}, {"results": rows[11:]}]
    splade13 = {"datasets": [{"dataset": d, "candidate_ndcg@10": fs} for d in ALL]}
    train = {"steps_done": rs.STEPS, "model_sha256": sha, "log": [{"step": 1, "loss": 2.0}]}
    return train, reranks, splade13, bm25


def by_id(claims):
    return {c["id"]: c for c in claims}


def test_values_from_exact_rows():
    claims, detail = rs.score(*payloads())
    c = by_id(claims)
    assert c["target"]["value"] == pytest.approx(10.0)
    assert c["over_first_stage"]["value"] == pytest.approx(5.0)
    assert c["arguana_vs_first"]["value"] == pytest.approx(5.0)
    assert c["datasets_above_bm25"]["value"] == 13
    assert c["first_stage_repeat"]["value"] == pytest.approx(0.0)
    assert c["one_model"]["value"] == 0 and c["steps_done"]["value"] == rs.STEPS
    assert detail["first_stage_mean13"] == pytest.approx(5.0)
    assert detail["pairs"] == 13 * 400 and detail["training"]["last_loss"] == 2.0
    assert rs.row_met(claims)


def test_the_row_turns_on_the_target_alone():
    claims, _ = rs.score(*payloads(ce=0.4699))  # +6.99
    assert not by_id(claims)["target"]["held"] and not rs.row_met(claims)
    claims, _ = rs.score(*payloads(ce=0.4700000001))
    assert by_id(claims)["target"]["held"] and rs.row_met(claims)


def test_a_row_from_another_model_or_short_training_voids_the_row():
    train, reranks, splade13, bm25 = payloads()
    reranks[1]["results"][0] = dict(reranks[1]["results"][0], model_sha256="x" * 64)
    claims, _ = rs.score(train, reranks, splade13, bm25)
    assert by_id(claims)["one_model"]["value"] == 1 and not rs.row_met(claims)
    train, reranks, splade13, bm25 = payloads()
    claims, _ = rs.score(dict(train, steps_done=rs.STEPS - 1), reranks, splade13, bm25)
    assert not by_id(claims)["steps_done"]["held"] and not rs.row_met(claims)
    claims, _ = rs.score({"steps_done": rs.STEPS}, reranks, splade13, bm25)
    assert by_id(claims)["one_model"]["value"] == 13  # no recorded sha: nothing matches


def test_a_first_stage_that_does_not_repeat_splade13_voids_the_row():
    train, reranks, splade13, bm25 = payloads()
    splade13["datasets"][3]["candidate_ndcg@10"] += 0.0031
    claims, _ = rs.score(train, reranks, splade13, bm25)
    assert by_id(claims)["first_stage_repeat"]["value"] == pytest.approx(0.0031)
    assert not rs.row_met(claims)


def test_every_dataset_exactly_once():
    train, reranks, splade13, bm25 = payloads()
    with pytest.raises(SystemExit, match="more than one file"):
        rs.score(train, [*reranks, {"results": reranks[2]["results"][:1]}], splade13, bm25)
    with pytest.raises(SystemExit, match="missing"):
        rs.score(train, reranks[:2], splade13, bm25)


def test_outcome_writes_and_keeps_prose(tmp_path):
    train, reranks, splade13, bm25 = payloads()
    files = dict(zip(rs.RERANK_FILES, reranks, strict=True))
    files |= {rs.TRAIN: train, rs.SPLADE13: splade13, rs.BM25_FILE: bm25}
    for name, payload in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    (tmp_path / "t_outcome.json").write_text(json.dumps({"reading": "kept", "held": -1}))
    out = rs.outcome("t", tmp_path)
    got = json.loads((tmp_path / "t_outcome.json").read_text())
    # +10 everywhere: over the high bound, under the big-dataset bounds, and
    # neither the Touche loss nor ArguAna's flat change the claims expect
    missed = ["mean13_high", "nq", "fever", "dbpedia", "touche", "arguana_vs_first"]
    assert got["reading"] == "kept" and got["missed"] == missed
    assert got["held"] == out["held"] == len(rs.CLAIMS) - len(missed) and got["row_met"] is True


def test_claims_match_the_prediction_once_it_exists():
    from search_engine.bench.util import RESULTS_DIR

    path = RESULTS_DIR / "rerank13_prediction.json"
    if not path.exists():
        pytest.skip("prediction not written yet")
    pred = json.loads(path.read_text())
    assert [(c["id"], c["op"], c["bound"]) for c in pred["claims"]] == [
        (cid, op, bound) for cid, _, op, bound in rs.CLAIMS
    ]
    assert pred["experiment"]["steps"] == rs.STEPS
