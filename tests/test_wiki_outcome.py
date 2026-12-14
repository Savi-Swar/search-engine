"""bench/wiki_outcome: scoring the Wikipedia run against its prediction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from search_engine.bench import wiki_outcome
from search_engine.bench.wiki_outcome import GIB, claim_held, next_size, outcome, score, values


def a_run() -> dict:
    parts = [
        {"part": i, "docs": 500, "peak_rss_bytes": int(p * GIB), "peak_is_part": True}
        for i, p in enumerate((0.5, 0.55, 0.6))
    ] + [{"part": 3, "docs": 20, "peak_rss_bytes": int(0.9 * GIB), "peak_is_part": True}]
    return {
        "phase": "done",
        "limit": None,
        "machine": {"cpu": "a CPU"},
        "parts": parts,
        "index": {"docs": 1520, "postings": 80_000, "file_bytes": 3_000_000_000},
        "build_summary": {
            "part_peak_rss_bytes": int(0.9 * GIB),
            "merge_anon_peak_bytes": 2 * GIB,
            "peak_rss_bytes": 5 * GIB,
            "add_build_save_s": 700.0,
        },
        "retrieval": {"questions": 3610, "top20": 0.6301, "top100": 0.7700},
        "query_time": {"k10": {"mean_ms_median": 12.5}},
    }


PREDICTION = {
    "claims": [
        {"id": "passages", "is": 1520, "p": 0.9},
        {"id": "file_gb", "low": 2.6, "high": 3.3, "p": 0.8},
        {"id": "growth", "high": 1.25, "p": 0.7},
        {"id": "merge_anon_gib", "high": 3.0, "p": 0.8},
        {"id": "top20", "reference": 0.6294, "tolerance": 0.01, "p": 0.75},
        {"id": "top100", "reference": 0.7825, "tolerance": 0.01, "p": 0.75},
    ],
    "next_size_rule": {"passages": 50_000_000, "merge_anon_limit_gib": 8.0},
}


def test_values_are_read_from_the_runs_own_fields() -> None:
    v = values(a_run())
    assert v["whole"] is True
    assert (v["passages"], v["questions"], v["postings"]) == (1520, 3610, 80_000)
    assert v["file_gb"] == 3.0 and v["build_s"] == 700.0 and v["query_ms_k10"] == 12.5
    assert v["part_peak_gib"] == pytest.approx(0.9) and v["merge_anon_gib"] == 2.0
    assert v["build_peak_gib"] == 5.0
    # growth leaves the short last part out: 0.6 over 0.5, not 0.9 over 0.5
    assert v["growth"] == pytest.approx(1.2)


def test_memory_values_are_none_where_the_run_could_not_measure_them() -> None:
    run = a_run()
    run["parts"][1]["peak_is_part"] = False
    run["build_summary"]["merge_anon_peak_bytes"] = None
    v = values(run)
    assert v["part_peak_gib"] is None and v["build_peak_gib"] is None
    assert v["growth"] is None and v["merge_anon_gib"] is None
    held = {c["id"]: c["held"] for c in score(PREDICTION, run)}
    assert held["growth"] is None and held["merge_anon_gib"] is None
    assert next_size(PREDICTION["next_size_rule"], run) == {"passages": 50_000_000, "go": None}


def test_a_run_with_a_limit_or_an_earlier_phase_is_not_whole() -> None:
    for change in ({"limit": 1000}, {"phase": "retrieval"}):
        run = {**a_run(), **change}
        assert values(run)["whole"] is False
        with pytest.raises(ValueError, match="not whole"):
            outcome(PREDICTION, run)


def test_each_kind_of_claim_holds_at_its_edge_and_not_past_it() -> None:
    assert claim_held({"is": 3}, 3) is True and claim_held({"is": 3}, 4) is False
    ref = {"reference": 0.5, "tolerance": 0.25}
    assert claim_held(ref, 0.75) is True and claim_held(ref, 0.25) is True
    assert claim_held(ref, 0.76) is False and claim_held(ref, 0.24) is False
    band = {"low": 1.0, "high": 2.0}
    assert claim_held(band, 1.0) is True and claim_held(band, 2.0) is True
    assert claim_held(band, 0.99) is False and claim_held(band, 2.01) is False
    assert claim_held({"high": 2.0}, -5.0) is True and claim_held({"low": 1.0}, 9e9) is True
    assert claim_held(band, None) is None and claim_held({"is": 3}, None) is None


def test_the_outcome_counts_what_held_and_names_what_missed() -> None:
    out = outcome(PREDICTION, a_run())
    assert (out["held"], out["of"]) == (5, 6)
    assert out["missed"] == ["top100"] and out["not_scored"] == []  # 0.7700 is 0.0125 away
    assert [c["value"] for c in out["claims"]][:2] == [1520, 3.0]
    assert out["cpu"] == "a CPU"
    assert out["values"] == values(a_run())


def test_the_next_size_scales_the_merges_memory_by_passages() -> None:
    rule = PREDICTION["next_size_rule"]
    n = next_size(rule, a_run())
    per_doc = 2 * GIB / 1520
    assert n["merge_anon_bytes_per_doc"] == per_doc
    assert n["estimated_merge_anon_gib"] == pytest.approx(per_doc * 50_000_000 / GIB)
    assert n["go"] is False and n["merge_anon_limit_gib"] == 8.0
    small = copy.deepcopy(a_run())
    small["build_summary"]["merge_anon_peak_bytes"] = 100 * 1520  # 100 bytes a passage
    n = next_size(rule, small)
    assert n["estimated_merge_anon_gib"] == pytest.approx(5e9 / GIB) and n["go"] is True
    # at the limit exactly it goes
    assert next_size({"passages": 1520, "merge_anon_limit_gib": 2.0}, a_run())["go"] is True


def test_the_computed_keys_are_the_outcomes_keys() -> None:
    assert set(outcome(PREDICTION, a_run())) == set(wiki_outcome.COMPUTED)


def test_the_committed_prediction_can_be_scored_by_this_module() -> None:
    path = Path(__file__).resolve().parent.parent / "results" / "wiki_scale_prediction.json"
    prediction = json.loads(path.read_text())
    known = set(values(a_run())) - {"whole"}
    ids = [c["id"] for c in prediction["claims"]]
    assert set(ids) == known and len(ids) == len(known)
    for c in prediction["claims"]:
        assert 0 < c["p"] < 1
        assert sum(k in c for k in ("is", "reference")) + bool({"low", "high"} & set(c)) == 1
    ref = prediction["reference"]
    by_id = {c["id"]: c for c in prediction["claims"]}
    assert by_id["top20"]["reference"] == ref["top20"] == 0.6294
    assert by_id["top100"]["reference"] == ref["top100"] == 0.7825
    assert by_id["passages"]["is"] == 21_015_324
    assert set(prediction["next_size_rule"]) == {"passages", "merge_anon_limit_gib"}
    # every claim's definition is written down
    defined = {k.strip() for key in prediction["definitions"] for k in key.split(",")}
    assert defined == known
    score(prediction, a_run())  # no claim asks for a value the run does not have
