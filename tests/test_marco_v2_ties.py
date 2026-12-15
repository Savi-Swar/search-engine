"""results/marco_v2_ties_prediction.json: every claim names an arm the run writes,
and the scorer reads each kind of claim as its definition says."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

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


# --- the harness's arms on a stand-in index whose hits are known ---------------------

# three equal scores near 20 on Lucene's scale: Anserini's nudges collide in 32-bit
# floats with k1 = 0.9 (order a, c, b) and not with k1 = 0 (b, a, c); trec_eval puts
# the highest id first (c, b, a). "d" ties with them within the hit margin.
EXACT = [("a", 38.0), ("b", 38.0), ("c", 38.0), ("d", 37.995), ("e", 30.0)]
LUCENE = [("b", 40.0), ("a", 38.0), ("c", 38.0), ("d", 37.995), ("e", 30.0)]


class StandIn:
    """What score_arms uses of an index: the norms switch and search_batch."""

    def __init__(self) -> None:
        self.lucene_norms = False

    def search_batch(self, texts: list[str], k: int) -> list[list[tuple[str, float]]]:
        return [list(LUCENE if self.lucene_norms else EXACT) for _ in texts]


def stand_in_arms(k1: float = 0.9) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from argparse import Namespace

    from search_engine.bench.marco_v2_scale import score_arms

    judged = {"q": {"b"}}
    searched = {name: (["q"], judged, [list(EXACT)]) for name in ("dev", "dev2")}
    texts = {name: ["query"] for name in ("dev", "dev2")}
    args = Namespace(k1=k1, keep_hits=1, hit_margin=0.01)
    return score_arms(StandIn(), searched, texts, args, {"phases": {}})


def test_the_arms_switch_the_norms_on_and_use_the_runs_k1() -> None:
    means, per_query, _hits = stand_in_arms()
    rr = {arm: means[arm]["dev"]["rr100"] for arm in means}
    assert rr == pytest.approx(
        {"exact_trec": 1 / 2, "exact_anserini": 1 / 3, "lucene_trec": 1.0, "lucene_anserini": 1.0}
    )
    assert per_query["exact_anserini"]["dev2"]["rr100"] == pytest.approx([1 / 3])
    # with k1 = 0 the same hits would rank "b" first in Anserini's order
    assert stand_in_arms(k1=0.0)[0]["exact_anserini"]["dev"]["rr100"] == pytest.approx(1.0)


def test_the_kept_hits_hold_the_near_ties_past_k_under_each_norm() -> None:
    _means, _per_query, hits = stand_in_arms()
    assert hits["exact"]["dev"]["pid"] == [["a", "b", "c", "d"]]  # k = 1, margin 0.01
    assert hits["lucene"]["dev"]["pid"] == [["b"]]
    assert hits["exact"]["dev"]["score"] == [[38.0, 38.0, 38.0, 37.995]]


def stand_in_raw() -> dict[str, Any]:
    _means, per_query, hits = stand_in_arms()
    return {"arms": per_query, "hits": hits}


def test_resort_check_counts_a_query_whose_kept_hits_do_not_re_sort_to_its_value() -> None:
    from search_engine.bench.marco_v2_outcome import resort_check

    raw = stand_in_raw()
    assert resort_check(raw, 0.9)["exact"]["dev"] == {"queries": 1, "same_reciprocal_rank": 1}
    # reversing the ids keeps this tie's ranks (the judged passage stays third), so
    # move one kept score instead: "b" falls out of the tie and "a" re-sorts first
    raw["hits"]["exact"]["dev"]["score"][0][1] = 37.991
    assert resort_check(raw, 0.9)["exact"]["dev"] == {"queries": 1, "same_reciprocal_rank": 0}


def test_ties_outcome_compares_every_recorded_size_and_needs_a_finished_run() -> None:
    import copy

    from search_engine.bench.marco_v2_outcome import ties_outcome

    run = json.loads((RESULTS / "marco_v2_ties.json").read_text())
    raw = stand_in_raw()
    assert all(ties_outcome(prediction(), run, raw)["same_index_sizes_as_full_run"].values())
    changed = copy.deepcopy(run)
    section = next(iter(changed["index"]["sections"]))
    changed["index"]["sections"][section] += 1
    sizes = ties_outcome(prediction(), changed, raw)["same_index_sizes_as_full_run"]
    assert sizes["sections"] is False and sizes["file_bytes"] is True
    unfinished = {**run, "phase": "parts"}
    with pytest.raises(ValueError, match="did not finish"):
        ties_outcome(prediction(), unfinished, raw)
