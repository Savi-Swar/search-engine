"""bench/parts_build: scoring the build in parts against its plan."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from search_engine.bench import parts_build
from search_engine.bench.parts_build import GIB, growth, outcome, quality_same, score, values

RESULTS = Path(__file__).resolve().parent.parent / "results"
PLAN = json.loads((RESULTS / "parts_build_plan.json").read_text())
Q = {"queries": 2, "depth": 1000, "mrr@10": 0.5, "mrr@10_trec_ties": 0.5, "ndcg@10": 0.4}
Q["recall@1000"] = 0.9


def made_up(docs: int = 4000) -> dict[str, dict]:
    """One corpus's three runs: a parts build at half the one build's peak."""
    quality = {"exact_lengths": dict(Q), "lucene_norms": {**Q, "mrr@10": 0.6}}
    index = {"docs": docs, "postings": 10 * docs, "file_bytes": 1000}
    part = {"docs": 1500, "peak_rss_bytes": GIB // 2, "peak_is_part": True}
    return {
        "one": {
            "phase": "done",
            "build_summary": {"peak_rss_bytes": 2 * GIB, "add_build_save_s": 100.0},
        },
        "parts": {
            "phase": "done",
            "machine": {"cpu": "made up"},
            "index": dict(index),
            "same_as": {"identical": True},
            "quality": copy.deepcopy(quality),
            "parts": [
                dict(part),
                {**part, "peak_rss_bytes": GIB // 2 + GIB // 16},
                {**part, "docs": 1000, "peak_rss_bytes": 3 * GIB},
            ],
            "build_summary": {
                "part_peak_rss_bytes": GIB // 2 + GIB // 16,
                "merge_anon_peak_bytes": GIB // 4,
                "peak_rss_bytes": GIB,
                "add_build_save_s": 110.0,
                "parts_bytes": 1200,
            },
        },
        "committed": {"index": dict(index), "quality": copy.deepcopy(quality)},
    }


def test_values_of_a_made_up_check() -> None:
    assert values(**made_up()) == {
        "whole": True,
        "identical": True,
        "quality_same": True,
        "part_peak_gib": 0.5625,
        "merge_anon_gib": 0.25,
        "peak_over_one_build": 0.5,
        "growth": 1.125,  # the short last part is left out
        "time_over_one_build": 1.1,
        "parts_over_file": 1.2,
    }


def test_a_run_that_is_not_whole_or_of_another_corpus_says_so() -> None:
    for change in (
        lambda r: r["parts"].update(phase="merge"),
        lambda r: r["one"].update(phase="save"),
        lambda r: r["parts"]["index"].update(docs=3999),
        lambda r: r["committed"]["index"].update(postings=1),
    ):
        runs = made_up()
        change(runs)
        assert values(**runs)["whole"] is False


def test_growth_needs_two_full_parts_with_their_own_peaks() -> None:
    part = {"docs": 10, "peak_rss_bytes": 100, "peak_is_part": True}
    assert growth([]) is None
    assert growth([part, {**part, "docs": 3}]) is None
    assert growth([part, {**part, "peak_rss_bytes": 90}, {**part, "peak_rss_bytes": 150}]) == 1.5
    assert growth([part, {**part, "peak_rss_bytes": 80}]) == 0.8
    # where the peak cannot be reset (not Linux) it is the process's, not the part's
    assert growth([part, {**part, "peak_is_part": False}]) is None


def test_quality_same_reads_every_number_under_both_norms() -> None:
    runs = made_up()
    assert quality_same(runs["parts"], runs["committed"]) is True
    for norms in ("exact_lengths", "lucene_norms"):
        for key in parts_build.QUALITY:
            changed = made_up()
            changed["parts"]["quality"][norms][key] += 1e-9 if "@" in key else 1
            assert quality_same(changed["parts"], changed["committed"]) is False, (norms, key)
    # seconds are not compared, and a run without quality is not scored
    runs["parts"]["quality"]["exact_lengths"]["batch_seconds"] = 3.0
    assert quality_same(runs["parts"], runs["committed"]) is True
    del runs["parts"]["quality"]
    assert quality_same(runs["parts"], runs["committed"]) is None


def test_score_holds_at_a_bound_and_misses_just_past_it() -> None:
    runs = {"nq": made_up(), "msmarco": made_up()}
    plan = {
        "claims": [
            {"id": "identical_nq", "is": True},
            {"id": "growth_nq", "high": 1.125},
            {"id": "growth_msmarco", "high": 1.124},
            {"id": "merge_anon_gib_msmarco", "high": 0.25},
            {"id": "peak_over_one_build_nq", "high": 0.49},
            {"id": "quality_same_msmarco", "is": True},
        ]
    }
    runs["msmarco"]["parts"]["quality"]["lucene_norms"]["ndcg@10"] = 0.41
    got = {c["id"]: (c["value"], c["held"]) for c in score(plan, runs)}
    assert got == {
        "identical_nq": (True, True),
        "growth_nq": (1.125, True),
        "growth_msmarco": (1.125, False),
        "merge_anon_gib_msmarco": (0.25, True),
        "peak_over_one_build_nq": (0.5, False),
        "quality_same_msmarco": (False, False),
    }
    # a value that could not be measured is not scored, whichever kind of claim
    runs["nq"]["parts"]["build_summary"]["merge_anon_peak_bytes"] = None
    del runs["nq"]["parts"]["quality"]
    plan = {
        "claims": [{"id": "merge_anon_gib_nq", "high": 9}, {"id": "quality_same_nq", "is": True}]
    }
    assert [c["held"] for c in score(plan, runs)] == [None, None]
    # a file that differs misses its claim
    runs["nq"]["parts"]["same_as"]["identical"] = False
    assert score({"claims": [{"id": "identical_nq", "is": True}]}, runs)[0]["held"] is False


def rule(**kw: float) -> dict:
    return {"passages": 40_000, "growth_at_most": 1.25, "merge_anon_limit_gib": 8.0, **kw}


def wiki(runs: dict, **kw: float) -> dict:
    plan = {"claims": PLAN["claims"], "wiki_rule": rule(**kw)}
    return outcome(plan, runs)["wiki_run"]


def test_the_wiki_rule_scales_the_merge_by_the_costlier_corpus() -> None:
    runs = {"nq": made_up(), "msmarco": made_up(docs=8000)}
    w = wiki(runs)
    # GIB / 4 over 4,000 documents is the larger a document; times 40,000 passages
    assert w["merge_anon_bytes_per_doc"] == {"nq": GIB / 16000, "msmarco": GIB / 32000}
    assert w["estimated_merge_anon_gib"] == 2.5
    assert w["checks"] == {"identical": True, "growth_within": True, "merge_fits": True}
    assert w["go"] is True and w["passages"] == 40_000
    # each check alone stops the run
    assert wiki(runs, merge_anon_limit_gib=2.5)["go"] is True
    assert wiki(runs, merge_anon_limit_gib=2.49)["checks"]["merge_fits"] is False
    assert wiki(runs, merge_anon_limit_gib=2.49)["go"] is False
    assert wiki(runs, growth_at_most=1.125)["go"] is True
    assert wiki(runs, growth_at_most=1.12)["checks"]["growth_within"] is False
    differs = copy.deepcopy(runs)
    differs["msmarco"]["parts"]["same_as"]["identical"] = False
    assert wiki(differs)["checks"]["identical"] is False and wiki(differs)["go"] is False
    # an unmeasured value leaves the rule unanswered
    blind = copy.deepcopy(runs)
    blind["nq"]["parts"]["build_summary"]["merge_anon_peak_bytes"] = None
    assert wiki(blind)["estimated_merge_anon_gib"] is None and wiki(blind)["go"] is None
    blind = copy.deepcopy(runs)
    blind["msmarco"]["parts"]["parts"][1]["peak_is_part"] = False
    assert wiki(blind)["checks"]["growth_within"] is None and wiki(blind)["go"] is None


def test_outcome_counts_and_names_its_files() -> None:
    runs = {"nq": made_up(), "msmarco": made_up()}
    out = outcome(PLAN, runs)
    assert out["of"] == len(PLAN["claims"]) == 16
    assert out["held"] + len(out["missed"]) + len(out["not_scored"]) == 16
    assert out["cpu"] == {"nq": "made up", "msmarco": "made up"}
    assert out["runs"]["msmarco"] == {
        "one": "results/parts_one_msmarco.json",
        "convert": "results/parts_convert_msmarco.json",
        "parts": "results/parts_build_msmarco.json",
        "committed": "results/index_scale_msmarco.json",
    }
    assert out["plan"] == "results/parts_build_plan.json"


def test_the_plan_claims_every_value_on_both_corpora_and_states_its_bounds() -> None:
    keys = set(values(**made_up())) - {"whole"}
    ids = [c["id"] for c in PLAN["claims"]]
    assert sorted(ids) == sorted(f"{k}_{ds}" for k in keys for ds in parts_build.DATASETS)
    for c in PLAN["claims"]:
        assert ("is" in c) != ("high" in c) and 0.5 < c["p"] < 1, c["id"]
        if "high" in c:
            # the bound is in the claim's words, and my own guess is inside it
            assert f"{c['high']:g}" in c["claim"] and c["expect"] < c["high"], c["id"]
    assert PLAN["wiki_rule"]["passages"] == parts_build.WIKI_PASSAGES
    for word in ("1.25", "8 GiB", "21,015,324", "500,000"):
        assert word in PLAN["wiki_rule"]["rule"]
    assert PLAN["commands"]["nq"] == "scripts/parts-build-check.sh nq 500000"
    assert PLAN["commands"]["msmarco"] == "scripts/parts-build-check.sh msmarco 1000000"


def test_the_check_script_runs_the_three_steps_the_plan_defines() -> None:
    text = (RESULTS.parent / "scripts" / "parts-build-check.sh").read_text()
    one = 'search_engine.bench.index_scale "$ds" --out "parts_one_$ds$tag"'
    convert = 'search_engine.bench.packed_ab convert "$idx/parts_one_$ds$tag.idx"'
    build = 'search_engine.bench.index_scale "$ds" --out "parts_build_$ds$tag"'
    assert text.index(one) < text.index(convert) < text.index(build)
    assert '--part-docs "$part" --same-as "$idx/parts_one_$ds$tag.v3.idx"' in text
    # no tag, no suffix (the plan's commands); a tag is joined with an underscore
    assert "tag=${4:+_$4}" in text
    assert text.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in text


def test_the_cli_writes_the_outcome_and_keeps_its_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(parts_build, "RESULTS_DIR", tmp_path)
    (tmp_path / "parts_build_plan.json").write_text(json.dumps(PLAN))
    for ds in parts_build.DATASETS:
        runs = made_up()
        (tmp_path / f"parts_one_{ds}.json").write_text(json.dumps(runs["one"]))
        (tmp_path / f"parts_build_{ds}.json").write_text(json.dumps(runs["parts"]))
        (tmp_path / f"index_scale_{ds}.json").write_text(json.dumps(runs["committed"]))
    (tmp_path / "parts_build_outcome.json").write_text(json.dumps({"reading": "kept", "of": 0}))
    monkeypatch.setattr("sys.argv", ["parts_build", "outcome"])
    parts_build.main()
    out = json.loads((tmp_path / "parts_build_outcome.json").read_text())
    assert out["reading"] == "kept" and out["of"] == 16
    assert out == {**outcome(PLAN, parts_build.committed_runs()), "reading": "kept"}
    assert "of 16 held" in capsys.readouterr().out


RERUN_PLAN = json.loads((RESULTS / "parts_build_rerun_plan.json").read_text())


def first_run_shape(runs: dict) -> dict:
    """The made-up runs as the first runner runs recorded them: Linux memory
    readings on each part, and the part's file size overwritten."""
    out = copy.deepcopy(runs)
    for p in out["parts"]["parts"]:
        p.update(anon_bytes=5, file_bytes=7)
    return out


def test_part_sizes_written_over_are_not_scored() -> None:
    first = first_run_shape(made_up())
    assert parts_build.part_sizes_known(first["parts"]["parts"]) is False
    assert values(**first)["parts_over_file"] is None
    claim = {"claims": [{"id": "parts_over_file_nq", "high": 9}]}
    assert score(claim, {"nq": first})[0]["held"] is None
    # with the renamed reading beside it, or with no Linux readings at all, the size is the file's
    fixed = first_run_shape(made_up())
    for p in fixed["parts"]["parts"]:
        p["rss_file_bytes"] = 7
    assert values(**fixed)["parts_over_file"] == 1.2
    assert parts_build.part_sizes_known(made_up()["parts"]["parts"]) is True
    # one part without the renamed reading is enough to refuse the sum
    del fixed["parts"]["parts"][2]["rss_file_bytes"]
    assert values(**fixed)["parts_over_file"] is None


def test_the_rerun_plan_repeats_the_frozen_bounds_and_scores_only_the_unmeasured() -> None:
    frozen = {c["id"]: c for c in PLAN["claims"]}
    assert [c["id"] for c in RERUN_PLAN["claims"]] == [
        "parts_over_file_nq",
        "parts_over_file_msmarco",
    ]
    for c in RERUN_PLAN["claims"]:
        assert c == frozen[c["id"]]
    for ds in parts_build.DATASETS:
        assert RERUN_PLAN["commands"][ds] == PLAN["commands"][ds] + " 0 rerun"
    assert RERUN_PLAN["addendum_to"].startswith("results/parts_build_plan.json")


def test_outcome_with_a_rerun_scores_it_apart_and_shows_both_runs() -> None:
    first = {ds: first_run_shape(made_up()) for ds in parts_build.DATASETS}
    again = {ds: made_up() for ds in parts_build.DATASETS}
    again["msmarco"]["parts"]["build_summary"]["parts_bytes"] = 1351
    again["nq"]["parts"]["build_summary"]["add_build_save_s"] = 140.0
    out = outcome(PLAN, first, RERUN_PLAN, again)
    assert (
        "parts_over_file_nq" in out["not_scored"] and "parts_over_file_msmarco" in out["not_scored"]
    )
    r = out["rerun"]
    assert [(c["id"], c["value"], c["held"]) for c in r["claims"]] == [
        ("parts_over_file_nq", 1.2, True),
        ("parts_over_file_msmarco", 1.351, False),
    ]
    assert (r["held"], r["missed"], r["of"]) == (1, ["parts_over_file_msmarco"], 2)
    assert r["plan"] == "results/parts_build_rerun_plan.json"
    assert r["runs"]["nq"]["parts"] == "results/parts_build_nq_rerun.json"
    v = r["values"]["nq"]
    assert (v["first"]["time_over_one_build"], v["rerun"]["time_over_one_build"]) == (1.1, 1.4)
    assert (v["first"]["parts_over_file"], v["rerun"]["parts_over_file"]) == (None, 1.2)
    # the first runs' own scoring is what it was without the rerun
    alone = outcome(PLAN, first)
    assert "rerun" not in alone and {k: out[k] for k in alone} == alone
