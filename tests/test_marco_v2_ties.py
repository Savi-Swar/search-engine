"""results/marco_v2_ties_prediction.json: every claim names an arm the run writes,
and the scorer reads each kind of claim as its definition says."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from search_engine.bench.marco_v2_outcome import arm_claim, score_ties

RESULTS = Path(__file__).resolve().parents[1] / "results"
R1000 = {"dev": 0.5735, "dev2": 0.5841}
ARMS = ("exact_trec", "exact_anserini", "lucene_trec", "lucene_anserini")


def prediction() -> dict[str, Any]:
    return json.loads((RESULTS / "marco_v2_ties_prediction.json").read_text())


def fake_run(rr: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "arms": {
            a: {s: {"rr100": rr[a][s], "r100": 0.34, "r1000": R1000[s]} for s in ("dev", "dev2")}
            for a in ARMS
        }
    }


def test_every_claim_names_an_arm_a_set_and_a_kind() -> None:
    pred = prediction()
    kinds = set()
    for c in pred["claims"]:
        arm, name, kind = arm_claim(c["id"])
        assert arm in ARMS and name in ("dev", "dev2") and arm in pred["arms"], c["id"]
        kinds.add(kind)
        assert 0 < c["p"] < 1
    assert kinds == {"mrr100", "above", "shift", "r1000"}
    full = json.loads((RESULTS / "marco_v2_full.json").read_text())["retrieval"]
    first = {c["id"]: c for c in pred["claims"]}
    assert first["exact_trec_dev_mrr100"]["is"] == full["dev"]["rr100"]
    assert first["exact_trec_dev2_mrr100"]["is"] == full["dev2"]["rr100"]


def test_the_scorer_reads_each_kind_of_claim() -> None:
    pred = prediction()
    full = json.loads((RESULTS / "marco_v2_full.json").read_text())["retrieval"]
    rr = {
        "exact_trec": {"dev": full["dev"]["rr100"], "dev2": full["dev2"]["rr100"]},
        "exact_anserini": {"dev": 0.0716, "dev2": full["dev2"]["rr100"]},
        "lucene_trec": {"dev": full["dev"]["rr100"] - 0.0003, "dev2": 0.0790},
        "lucene_anserini": {"dev": 0.0719, "dev2": 0.0790},
    }
    held = {c["id"]: c["held"] for c in score_ties(pred, fake_run(rr))}
    assert held["exact_trec_dev_mrr100"] and held["exact_trec_dev2_mrr100"]
    assert held["exact_anserini_dev_above"] and not held["exact_anserini_dev2_above"]  # equal
    assert held["exact_anserini_dev_mrr100"] and not held["exact_anserini_dev2_mrr100"]
    assert held["lucene_trec_dev_shift"] and not held["lucene_trec_dev2_shift"]
    assert held["lucene_anserini_dev_mrr100"] and not held["lucene_anserini_dev2_mrr100"]
    assert held["lucene_trec_dev_r1000"] and held["lucene_anserini_dev2_r1000"]
