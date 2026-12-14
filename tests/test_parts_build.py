"""bench/parts_build: scoring the build in parts against its plan."""

from __future__ import annotations

import copy
import itertools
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
    # growth must be within the factor on both corpora, not on one of them
    for ds in runs:
        grew = copy.deepcopy(runs)
        grew[ds]["parts"]["parts"][1]["peak_rss_bytes"] = GIB  # twice the first part's
        assert wiki(grew)["checks"]["growth_within"] is False, ds
        assert wiki(grew)["go"] is False, ds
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
    # the 21M rule on the rerun's values, beside the first runs' (which decide)
    again["nq"]["parts"]["build_summary"]["merge_anon_peak_bytes"] = GIB // 2
    out = outcome(PLAN, first, RERUN_PLAN, again)
    docs = again["nq"]["parts"]["index"]["docs"]
    w = out["rerun"]["wiki_run"]
    assert w["merge_anon_bytes_per_doc"]["nq"] == GIB / 2 / docs
    assert w["estimated_merge_anon_gib"] == PLAN["wiki_rule"]["passages"] / 2 / docs
    assert out["wiki_run"]["merge_anon_bytes_per_doc"]["nq"] == GIB / 4 / docs
    assert out["wiki_run"] == wiki_decision_of(first)
    # the first runs' own scoring is what it was without the rerun
    alone = outcome(PLAN, first)
    assert "rerun" not in alone and {k: out[k] for k in alone} == alone


def wiki_decision_of(runs: dict) -> dict:
    return parts_build.wiki_decision(PLAN, runs, score(PLAN, runs))


# ------------------------------------------------- the committed runs and outcome


def committed(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def gib(b: float) -> str:
    return f"{b / GIB:.2f}"


WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 7: "seven"}
OF_TWO = {0: "neither", 1: "one", 2: "both"}
RUN_NAMES = {
    ("nq", "first"): "NQ's first run",
    ("nq", "rerun"): "the NQ rerun",
    ("msmarco", "first"): "MS MARCO's first run",
    ("msmarco", "rerun"): "the MS MARCO rerun",
}


def full_parts(parts: dict) -> list[dict]:
    """The parts as large as the first: a short last part is left out."""
    return [p for p in parts["parts"] if p["docs"] == parts["parts"][0]["docs"]]


def last_over_second(parts: dict) -> float:
    full = full_parts(parts)
    return full[-1]["peak_rss_bytes"] / full[1]["peak_rss_bytes"]


def last_is_largest(parts: dict) -> bool:
    peaks = [p["peak_rss_bytes"] for p in full_parts(parts)]
    return peaks.index(max(peaks)) == len(peaks) - 1


def merge_added(parts: dict) -> int:
    """The merge's sampled anonymous peak over what was already held when
    the last part had been saved and dropped, in bytes."""
    return parts["phases"]["merge"]["sampled_peak_anon_bytes"] - parts["parts"][-1]["anon_bytes"]


def steps_down(parts: dict) -> tuple[int, int]:
    """How many steps from one full part's peak to the next go down, of how many."""
    peaks = [p["peak_rss_bytes"] for p in full_parts(parts)]
    return sum(b < a for a, b in itertools.pairwise(peaks)), len(peaks) - 1


def side(value: float, guess: float) -> str:
    assert value != guess
    return "under" if value < guess else "over"


def sides(first: float, rerun: float, guess: float) -> str:
    a, b = side(first, guess), side(rerun, guess)
    return f"{a} it in both runs" if a == b else f"{a} it in the first run and {b} it in the rerun"


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number,
    built from the run files, the plan and the scored outcome."""
    out = committed("parts_build_outcome")
    runs = {
        (ds, tag): (committed(f"parts_one_{ds}{tag}"), committed(f"parts_build_{ds}{tag}"))
        for ds in parts_build.DATASETS
        for tag in ("", "_rerun")
    }
    v = out["rerun"]["values"]

    def pair(ds: str, key: str, fmt: str = ".3f") -> str:
        return f"{v[ds]['first'][key]:{fmt}} and {v[ds]['rerun'][key]:{fmt}}"

    def both(ds: str, read) -> str:
        return f"{read(*runs[ds, ''])} and {read(*runs[ds, '_rerun'])}"

    def docs(ds: str) -> str:
        p = runs[ds, ""][1]
        n, parts, each = p["index"]["docs"], p["build_summary"]["parts"], p["parts"][0]["docs"]
        return f"{n:,} passages in {parts} parts of {each:,}"

    def seconds(ds: str) -> str:
        return both(
            ds,
            lambda a, b: (
                f"{b['build_summary']['add_build_save_s']:.1f} against "
                f"{a['build_summary']['add_build_save_s']:.1f} s"
            ),
        )

    def merge_peak(_one: dict, parts: dict) -> str:
        return gib(parts["build_summary"]["merge_peak_rss_bytes"])

    def merge_s(_one: dict, parts: dict) -> str:
        return f"{parts['build_summary']['merge_s']:.1f}"

    nq, ms = runs["nq", ""][1], runs["msmarco", ""][1]
    cpus = [parts["machine"]["cpu"] for _one, parts in runs.values()]
    rule, w = PLAN["wiki_rule"], out["wiki_run"]
    per_doc = w["merge_anon_bytes_per_doc"]
    largest_growth = max(c["value"] for c in out["claims"] if c["id"].startswith("growth_"))
    wr = out["rerun"]["wiki_run"]
    builds = {(ds, "rerun" if tag else "first"): parts for (ds, tag), (_one, parts) in runs.items()}
    n_runs = WORDS[len(builds)]

    def ratio(_one: dict, parts: dict) -> str:
        return f"{last_over_second(parts):.3f}"

    def held_after(ds: str, i: int) -> str:
        return both(ds, lambda _one, parts: gib(full_parts(parts)[i]["anon_bytes"]))

    def last_largest(ds: str) -> str:
        return OF_TWO[sum(last_is_largest(b) for (d, _), b in builds.items() if d == ds)]

    guess = {c["id"]: c.get("expect") for c in PLAN["claims"]}

    def against(key: str, ds: str) -> str:
        return sides(v[ds]["first"][key], v[ds]["rerun"][key], guess[f"{key}_{ds}"])

    def guessed(key: str) -> float:
        assert guess[f"{key}_nq"] == guess[f"{key}_msmarco"]
        return guess[f"{key}_nq"]

    down = {k: steps_down(b) for k, b in builds.items()}

    def added(ds: str, run: str) -> str:
        return f"{merge_added(builds[ds, run]) / 2**20:.2f}"

    def on_disk(ds: str) -> str:
        return side(v[ds]["rerun"]["parts_over_file"], guessed("parts_over_file"))

    every = {k: v[k[0]][k[1]] for k in builds}
    quicker = sum(x["time_over_one_build"] < 1 for x in every.values())
    grew_more = [k for k, x in every.items() if x["growth"] > guessed("growth")]
    grew_less = [k for k in every if k not in grew_more]
    less = "; ".join(f"{RUN_NAMES[k]}, at {every[k]['growth']:.4f}, is under it" for k in grew_less)
    bound = {c["high"] for c in PLAN["claims"] if c["id"].startswith("growth_")}
    assert len(bound) == 1
    return {
        "reading": [
            f"NQ's {docs('nq')} and MS MARCO's {docs('msmarco')}",
            f"({nq['index']['file_bytes']:,} bytes for NQ, "
            f"{ms['index']['file_bytes']:,} for MS MARCO)",
            f"on the {nq['quality']['exact_lengths']['queries']:,} NQ test queries and the "
            f"{ms['quality']['exact_lengths']['queries']:,} MS MARCO dev queries",
            f"{pair('nq', 'part_peak_gib', '.2f')} GiB on NQ and "
            f"{pair('msmarco', 'part_peak_gib', '.2f')} GiB on MS MARCO",
            f"{pair('nq', 'merge_anon_gib', '.2f')} GiB of anonymous memory on NQ and "
            f"{pair('msmarco', 'merge_anon_gib', '.2f')} GiB on MS MARCO",
            f"{both('nq', merge_peak)} GiB on NQ and {both('msmarco', merge_peak)} GiB on MS MARCO",
            f"{pair('nq', 'peak_over_one_build')} of the one-go build's on NQ "
            f"({both('nq', lambda a, b: gib(a['build_summary']['peak_rss_bytes']))} GiB in one go) "
            f"and {pair('msmarco', 'peak_over_one_build')} on MS MARCO "
            f"({both('msmarco', lambda a, b: gib(a['build_summary']['peak_rss_bytes']))} GiB)",
            f"{pair('nq', 'growth')} times the first part's on NQ and "
            f"{pair('msmarco', 'growth')} on MS MARCO.",
            f"On NQ the last full part's peak was {both('nq', ratio)} of the second's; on "
            f"MS MARCO it was {both('msmarco', ratio)} times the second's, and the last full "
            f"part had the largest peak in {last_largest('msmarco')} of MS MARCO's runs and in "
            f"{last_largest('nq')} of NQ's. So the peaks rise part by part on MS MARCO and are "
            "level after the second part on NQ.",
            "The anonymous memory still held after a part was saved and dropped rose as well: "
            f"{held_after('nq', 0)} GiB after the first part and {held_after('nq', -1)} GiB "
            f"after the last full one on NQ, {held_after('msmarco', 0)} GiB after the first and "
            f"{held_after('msmarco', -1)} GiB after the last full one on MS MARCO.",
            f"{pair('nq', 'time_over_one_build')} of the one-go build's time on NQ "
            f"({seconds('nq')}) and {pair('msmarco', 'time_over_one_build')} on MS MARCO "
            f"({seconds('msmarco')})",
            f"{both('nq', merge_s)} s on NQ and {both('msmarco', merge_s)} s on MS MARCO",
            f"{v['nq']['rerun']['parts_over_file']:.3f} of the merged file's size on NQ and "
            f"{v['msmarco']['rerun']['parts_over_file']:.3f} on MS MARCO",
            f"(NQ on {both('nq', lambda a, b: b['machine']['cpu'])}; MS MARCO on "
            f"{both('msmarco', lambda a, b: b['machine']['cpu'])})",
            "SHA-256",  # a name, not a measurement
            "so the merge itself needs less than those figures say",
            f"Machines: {WORDS[len(set(cpus))]} CPU models over the {WORDS[len(cpus)]} runs",
            f"It was no slower in any of the {WORDS[len(cpus)]} runs.",
        ],
        "decisions": [
            f"The {rule['passages']:,}-passage run goes ahead on a standard runner, "
            f"{nq['parts'][0]['docs']:,} passages a part",
            f"at most {largest_growth:.3f} against the rule's {rule['growth_at_most']:.2f}",
            f"{per_doc['nq']:.0f} bytes a passage on NQ and {per_doc['msmarco']:.0f} on MS MARCO",
            f"{w['estimated_merge_anon_gib']:.2f} GiB against the rule's "
            f"{rule['merge_anon_limit_gib']:.0f} GiB",
            "On the reruns' values, which the rule does not read, it is "
            f"{wr['merge_anon_bytes_per_doc']['nq']:.0f} bytes a passage on NQ and "
            f"{wr['merge_anon_bytes_per_doc']['msmarco']:.0f} on MS MARCO, and "
            f"{wr['estimated_merge_anon_gib']:.2f} GiB.",
        ],
        "addendum": [
            f"{WORDS[down['msmarco', 'first'][0]]} of the {WORDS[down['msmarco', 'first'][1]]} "
            "steps from one full part's peak to the next is down in MS MARCO's first run and "
            f"{WORDS[down['msmarco', 'rerun'][0]]} in the rerun",
            f"{added('nq', 'first')} and {added('nq', 'rerun')} MiB on NQ, "
            f"{added('msmarco', 'first')} and {added('msmarco', 'rerun')} MiB on MS MARCO",
            f"on the NQ rerun the merge added {merge_added(builds['nq', 'rerun']) // 1024} KiB",
            "2026-12-14, from the verifier's second read",  # a date and a name
            "the 21M rule",
        ],
        "against_my_expectations": [
            f"Time: I guessed {guessed('time_over_one_build'):.1f} times one build's time on "
            "both corpora, for packing each part and decoding it again in the merge. It came "
            f"in under one build's time in {WORDS[quicker]} of the {n_runs} runs. I have not "
            "measured why; the one-go build's add phase working in a much larger heap is my "
            "guess, not a finding.",
            f"Growth: I guessed {guessed('growth'):.1f} on both corpora. It was over that in "
            f"{WORDS[len(grew_more)]} of the {n_runs} runs ({pair('nq', 'growth')} on NQ, "
            f"{pair('msmarco', 'growth')} on MS MARCO; {less}), inside the bound of "
            f"{bound.pop():.2f}.",
            "Memory and disk against my guesses: a part's peak was "
            f"{against('part_peak_gib', 'nq')} on NQ (guess {guess['part_peak_gib_nq']:.1f} GiB) "
            f"and {against('part_peak_gib', 'msmarco')} on MS MARCO "
            f"({guess['part_peak_gib_msmarco']:.1f} GiB); the merge's anonymous memory "
            f"{against('merge_anon_gib', 'nq')} on NQ ({guess['merge_anon_gib_nq']:.1f} GiB) and "
            f"{against('merge_anon_gib', 'msmarco')} on MS MARCO "
            f"({guess['merge_anon_gib_msmarco']:.1f} GiB); the peak against one build "
            f"{against('peak_over_one_build', 'nq')} on NQ "
            f"({guess['peak_over_one_build_nq']:.1f}) and "
            f"{against('peak_over_one_build', 'msmarco')} on MS MARCO "
            f"({guess['peak_over_one_build_msmarco']:.1f}); the part files' size, measured on "
            f"the reruns only, {on_disk('nq')} it on NQ and {on_disk('msmarco')} it on "
            f"MS MARCO ({guessed('parts_over_file'):.1f} on both).",
        ],
        "corrections": [
            f"every part's file size read {nq['parts'][0]['file_bytes']:,} bytes, the "
            f"{nq['parts'][-1]['docs']:,}-passage last part included",
        ],
    }


def test_the_committed_outcome_is_recomputed_from_the_runs() -> None:
    out = committed("parts_build_outcome")
    again = outcome(
        PLAN, parts_build.committed_runs(), RERUN_PLAN, parts_build.committed_runs("_rerun")
    )
    for key, value in again.items():
        assert out[key] == value, key
    assert (out["held"], out["of"], out["missed"]) == (14, 16, [])
    assert out["not_scored"] == ["parts_over_file_nq", "parts_over_file_msmarco"]
    r = out["rerun"]
    assert (r["held"], r["of"], r["missed"], r["not_scored"]) == (2, 2, [], [])
    assert out["wiki_run"]["go"] is True
    # every run is whole, of the predicted command, on a release build on a runner
    for ds, part_docs in (("nq", 500_000), ("msmarco", 1_000_000)):
        for tag in ("", "_rerun"):
            one, parts = committed(f"parts_one_{ds}{tag}"), committed(f"parts_build_{ds}{tag}")
            assert values(one=one, parts=parts, committed=committed(f"index_scale_{ds}"))["whole"]
            assert parts["argv"][:6] == [
                ds,
                "--out",
                f"parts_build_{ds}{tag}",
                "--limit",
                "0",
                "--part-docs",
            ]
            assert parts["argv"][6] == str(part_docs) and parts["argv"][-1] == "--drop-index"
            assert one["argv"] == [
                ds,
                "--out",
                f"parts_one_{ds}{tag}",
                "--limit",
                "0",
                "--no-quality",
                "--drop-zip",
            ]
            for run in (one, parts):
                assert run["machine"]["extension_build"] == "release"
                assert run["where"] == "GitHub Actions ubuntu-latest"
                assert run["machine"]["cpu"] == one["machine"]["cpu"]  # one runner a check
            # the first runs carry the collision's signature, the reruns the fix
            assert parts_build.part_sizes_known(parts["parts"]) is (tag == "_rerun")
            assert all(p["peak_is_part"] for p in parts["parts"])
            assert parts["phases"]["merge"]["peak_is_phase"] is True


def test_the_figures_in_the_outcomes_prose_come_from_the_runs() -> None:
    import re

    out = committed("parts_build_outcome")
    for key, fragments in outcome_fragments().items():
        value = out[key]
        text = " ".join(value.values() if isinstance(value, dict) else value)
        spans = []
        for fragment in fragments:
            assert text.count(fragment) == 1, fragment
            at = text.index(fragment)
            spans.append((at, at + len(fragment)))
        loose = [
            text[max(0, m.start() - 30) : m.end() + 10]
            for m in re.finditer(r"(?<![A-Za-z@])\d[\d,]*(?:\.\d+)?", text)
            if not any(a <= m.start() and m.end() <= b for a, b in spans)
        ]
        assert loose == [], key
    # what the sentences say beyond their numbers
    v = out["rerun"]["values"]
    for ds in parts_build.DATASETS:
        for run in ("first", "rerun"):
            x = v[ds][run]
            assert x["identical"] is True and x["quality_same"] is True
            assert x["time_over_one_build"] < 1  # "no slower in any of the four runs"
    # the sentences about the parts' peaks and the memory held between parts
    builds = {
        (ds, tag): committed(f"parts_build_{ds}{tag}")
        for ds in parts_build.DATASETS
        for tag in ("", "_rerun")
    }
    for (ds, _tag), b in builds.items():
        full = full_parts(b)
        assert full[-1]["anon_bytes"] > full[0]["anon_bytes"]  # "rose as well"
        assert 0 <= merge_added(b) < b["phases"]["merge"]["sampled_peak_anon_bytes"]  # "less"
        if ds == "msmarco":  # "rise part by part"; the addendum says it is not strict
            assert last_over_second(b) > 1.05 and last_is_largest(b)
        else:  # "level after the second part"
            assert 0.97 < last_over_second(b) < 1 and not last_is_largest(b)
    # the pushes the order of events names, against the runs' own clocks
    pushed = out["pushed"]
    events = " ".join(out["order_of_events"])
    for tag, key in (("", "plan"), ("_rerun", "rerun_plan")):
        assert events.count(pushed[key][11:]) == 1  # the time of day, as written there
        for ds in parts_build.DATASETS:
            for kind in ("one", "convert", "build"):
                made = committed(f"parts_{kind}_{ds}{tag}")["generated_at"]
                assert made.replace("+00:00", "Z") > pushed[key], (kind, ds, tag)
    assert pushed["plan"] < pushed["rerun_plan"]
    first_nq = committed("parts_build_nq")["parts"]
    assert len({p["file_bytes"] for p in first_nq}) == 1 and len(first_nq) == 6


def test_the_readmes_words_about_the_parts_build_are_what_the_outcome_says() -> None:
    """Counts written as words, which the README's number check does not see."""
    readme = (RESULTS.parent / "README.md").read_text()
    out = committed("parts_build_outcome")
    v = out["rerun"]["values"]
    runs = [v[ds][run] for ds in parts_build.DATASETS for run in ("first", "rerun")]
    builds = {
        ds: [committed(f"parts_build_{ds}{tag}") for tag in ("", "_rerun")]
        for ds in parts_build.DATASETS
    }
    said = {
        "and each corpus was run twice.": all(len(v[ds]) == 2 for ds in parts_build.DATASETS),
        "held and none missed.": out["missed"] == [],
        "The other two, the part files' size on disk,": out["not_scored"]
        == ["parts_over_file_nq", "parts_over_file_msmarco"],
        "The merged file equals the one-build file in every run.": all(
            r["identical"] is True for r in runs
        ),
        "and takes no more time (": all(r["time_over_one_build"] <= 1 for r in runs),
        "with its bound unchanged:": [(c["id"], c["high"]) for c in RERUN_PLAN["claims"]]
        == [(c["id"], c["high"]) for c in PLAN["claims"] if c["id"].startswith("parts_over_file")],
        "On NQ the peaks are level after the second part;": all(
            last_over_second(b) < 1 and not last_is_largest(b) for b in builds["nq"]
        ),
        "on MS MARCO they rise over the parts,": all(
            last_over_second(b) > 1 and last_is_largest(b) for b in builds["msmarco"]
        ),
        "and the memory still held after a part is dropped rises with them.": all(
            full_parts(b)[-1]["anon_bytes"] > full_parts(b)[0]["anon_bytes"]
            for b in builds["msmarco"]
        ),
        "A part's peak grows little as parts go by:": all(
            1 < r["growth"] < PLAN["wiki_rule"]["growth_at_most"] for r in runs
        ),
        "What holds it is not known yet.": any("what holds the memory" in x for x in out["limits"]),
        "was pushed before the first run,": all(
            committed(f"parts_{kind}_{ds}")["generated_at"].replace("+00:00", "Z")
            > out["pushed"]["plan"]
            for ds in parts_build.DATASETS
            for kind in ("one", "convert", "build")
        ),
        "on the first runs, which the rule reads, and": out["wiki_run"]
        == parts_build.wiki_decision(PLAN, parts_build.committed_runs(), out["claims"]),
    }
    for sentence, true in said.items():
        assert readme.count(sentence) == 1, sentence
        assert true, sentence
    assert out["rerun"]["missed"] == [] and out["rerun"]["held"] == out["rerun"]["of"]
