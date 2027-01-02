"""The +7 row's scored run (sessions A to C): results/rerank13_outcome.json,
its prose, the README's comparisons and the committed raw lists."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from search_engine.bench import rerank13_score as rs
from search_engine.bench.splade13 import ALL
from search_engine.bench.util import RESULTS_DIR

ROOT = RESULTS_DIR.parent
# sha256 (first 40 digits) as tagged at rerank13-pin, before any scored session
FROZEN = {
    "results/rerank13_prediction.json": "4341f3b5dad084f66a2c1915d781908ba08d8d89",
    "results/rerank13_prediction_addendum.json": "0a321e5462de25e6ef57b7ce2192e5643ef7cbec",
    "src/search_engine/bench/rerank13_score.py": "c59924233e57dd5c3883e64f1b357a586a2a57ad",
}


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def readme_section() -> str:
    text = (ROOT / "README.md").read_text()
    start = text.index("### Reranking SPLADE's top 100 with our own cross-encoder")
    return text[start : text.index("\n### ", start + 1)]


@pytest.mark.parametrize("path", FROZEN)
def test_the_frozen_files_are_the_pinned_ones(path) -> None:
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest()[:40] == FROZEN[path]


def test_the_outcome_command_rescores_the_committed_files(tmp_path) -> None:
    names = [rs.TRAIN, *rs.RERANK_FILES, rs.SPLADE13, rs.BM25_FILE, "rerank13_outcome"]
    for n in names:
        shutil.copy(RESULTS_DIR / f"{n}.json", tmp_path / f"{n}.json")
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.rerank13_score",
            "outcome",
            "rerank13",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "16 of 17 held; missed ['target']; row met: False" in out.stdout
    got = json.loads((tmp_path / "rerank13_outcome.json").read_text())
    want = {k: v for k, v in load("rerank13_outcome").items() if k != "generated_at"}
    assert got == want


def outcome_fragments(o: dict) -> dict[str, str]:
    """The outcome prose's numbers, each rebuilt from the outcome's values."""
    d = {r["dataset"]: r for r in o["datasets"]}
    lo, hi = o["mean13_ci95"]
    exp = load("rerank13_prediction")["expected"]
    each = exp["per_dataset_points"]
    gain = {n: r["delta_points"] - r["first_stage_delta_points"] for n, r in d.items()}
    ahead = [n for n in d if d[n]["delta_points"] > 0]
    clear = [n for n in d if d[n]["ci95_points"][0] > 0]
    below = [n for n in d if d[n]["ci95_points"][1] < 0]
    assert below == ["arguana", "touche2020"]
    assert set(ahead) - set(clear) == {"scifact"}
    assert [n for n in d if gain[n] < 0] == ["arguana", "quora"]
    assert max(each, key=lambda n: abs(d[n]["delta_points"] - each[n])) == "arguana"
    without_nq = (o["mean13"] * 13 - d["nq"]["delta_points"]) / 12
    hours = load(rs.TRAIN)["train_s"] / 3600
    return {
        "mean": f"+{o['mean13']:.2f} nDCG@10 points on the mean over 13 BEIR datasets "
        f"(paired bootstrap 95% interval +{lo:.2f} to +{hi:.2f}), against +{rs.TARGET}",
        "high_under_target": "whole interval is below 7.0" if hi < rs.TARGET else "MISSING",
        "over_first": f"adds +{o['mean13'] - o['first_stage_mean13']:.2f} points on the mean and "
        f"improves {sum(g > 0 for g in gain.values())} of 13 datasets",
        "lowers": f"lowers Quora by {-gain['quora']:.2f} and ArguAna by {-gain['arguana']:.2f}",
        "arguana_share": f"takes {-gain['arguana'] / 13:.2f} points off the mean, more than the "
        f"{rs.TARGET - o['mean13']:.2f} the target was missed by",
        "ahead": f"{len(ahead)} of 13 datasets are ahead: {len(clear)} have an interval above zero "
        "and SciFact's includes zero",
        "below": f"ArguAna ({d['arguana']['delta_points']:.2f}) and Touche-2020 "
        f"({d['touche2020']['delta_points']:.2f}) are below BM25",
        "nq": f"NQ, at +{d['nq']['delta_points']:.2f}, carries much of the mean: without it the "
        f"other twelve average +{without_nq:.2f}",
        "expected": f"expected a mean of +{exp['mean13_points']} and gave the target a "
        f"{exp['chance_target_met']} chance; the mean came in at +{o['mean13']:.2f}",
        "arguana": f"ArguAna: {each['arguana']} expected, "
        f"{d['arguana']['delta_points']:.2f} measured",
        "touche": f"{each['touche2020']} expected, {d['touche2020']['delta_points']:.2f} measured",
        "steps": f"{o['training']['steps_done']:,} steps in {hours:.2f} h",
    }


def test_the_outcome_s_prose_numbers_follow_from_its_values() -> None:
    o = load("rerank13_outcome")
    prose = " ".join(o[k] for k in rs.PROSE)
    for key, frag in outcome_fragments(o).items():
        assert frag in prose, key
    assert (o["held"], o["of"], o["missed"], o["row_met"]) == (16, 17, ["target"], False)
    # the target's shortfall is less than ArguAna's share of the mean
    a = next(r for r in o["datasets"] if r["dataset"] == "arguana")
    assert (a["first_stage_delta_points"] - a["delta_points"]) / 13 > rs.TARGET - o["mean13"] > 0
    assert max(r["first_stage_repeat"] for r in o["datasets"]) <= 0.0005


def test_the_bm25_baseline_is_within_0_012_points_of_the_corrected_analyzer_s() -> None:
    now = {r["dataset"]: r["ndcg@10"] for r in load("beir_bm25")["results"]}
    o = load("rerank13_outcome")
    gap = max(abs(now[r["dataset"]] - r["baseline_ndcg@10"]) * 100 for r in o["datasets"])
    assert 0.011 < gap <= 0.012
    assert "by at most 0.012 points" in o["limits"]


def test_the_prediction_was_written_before_the_first_scored_session() -> None:
    written = [
        load(n)["written_at"] for n in ("rerank13_prediction", "rerank13_prediction_addendum")
    ]
    train = load(rs.TRAIN)
    started = datetime.fromisoformat(train["generated_at"]) - timedelta(seconds=train["train_s"])
    assert all(datetime.fromisoformat(w) < started for w in written)
    assert "The prediction, pushed before any scored session ran" in readme_section()


def test_the_readme_says_what_the_outcome_says() -> None:
    o = load("rerank13_outcome")
    text = readme_section()
    d = {r["dataset"]: r for r in o["datasets"]}
    assert not o["row_met"]
    assert o["mean13_ci95"][1] < rs.TARGET
    assert "**The target is missed:" in text and "The whole interval is under 7.0" in text
    lower = [n for n in d if d[n]["delta_points"] < d[n]["first_stage_delta_points"]]
    assert lower == ["arguana", "quora"]
    assert "It lowers Quora by 1.5 points and ArguAna by 18.1." in text
    assert d["scifact"]["ci95_points"][0] < 0 < d["scifact"]["ci95_points"][1]
    assert "though SciFact's interval includes zero" in text
    assert [n for n in d if d[n]["delta_points"] < 0] == ["arguana", "touche2020"]
    assert "ArguAna and Touché-2020 are below it" in text
    assert o["missed"] == ["target"] and "the target is the one that missed" in text
    rule = load("rerank13_prediction")["decision_rule"]
    assert "the next run trains a larger cross-encoder" in rule
    assert "no fusion with the first stage is tuned on these test sets" in rule
    assert "the next run is a larger cross-encoder on the same recipe and data" in text


@pytest.mark.parametrize("name", rs.RERANK_FILES)
def test_the_raw_lists_are_the_rows_queries_ranked_by_score(name) -> None:
    """Ids and scores only; every query once, best score first, no document
    twice, and as many pairs as the row counts."""
    rows = {r["dataset"]: r for r in load(name)["results"]}
    raw = json.loads(gzip.decompress((RESULTS_DIR / f"{name}_raw.json.gz").read_bytes()))
    assert set(raw) == set(rows) <= set(ALL)
    for dataset, lists in raw.items():
        r = rows[dataset]
        assert set(lists) == set(r["ndcg@10_by_query"]), dataset
        assert sum(len(hits) for hits in lists.values()) == r["pairs"], dataset
        for hits in lists.values():
            scores = [s for _, s in hits]
            assert scores == sorted(scores, reverse=True)
            assert len({i for i, _ in hits}) == len(hits) <= r["depth"]
            assert all(isinstance(i, str) and " " not in i for i, _ in hits)
