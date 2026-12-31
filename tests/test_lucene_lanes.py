"""The lane 1/2 scorer against Lucene: frozen rules, job args, validity, claims."""

import copy
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from search_engine.bench import lucene_ab
from search_engine.bench import lucene_lanes as L

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 40


def test_the_frozen_prediction_matches_the_scorer():
    pred = json.loads((ROOT / "results/lucene_lanes_prediction.json").read_text())
    L.check_prediction(pred)
    assert [c["id"] for c in pred["claims"]] == list(L.CLAIMS)
    assert {c["id"]: c["p"] for c in pred["claims"]} == L.CLAIMS


@pytest.mark.parametrize("job", list(L.JOBS))
def test_args_line_is_the_planned_config(job):
    a = lucene_ab.parser().parse_args(["run", *shlex.split(L.args_line(job))])
    got = vars(a)
    for key, want in L.config(job).items():
        assert got[key] == want, key
    assert got["out"] == f"lucene_lanes_{job}"


def run(job: str, **over) -> dict:
    """A counting job file that holds every claim (values from inside each band)."""
    r = {
        "phase": "done",
        "config": {**L.config(job), "out": f"lucene_lanes_{job}", "work": "/mnt/lab/w"},
        "commit": HEAD,
        "commit_dirty": False,
        "queries": L.QUERIES[job],
        "machine": {"cpu": "AMD EPYC 7763 64-Core Processor"},
        "input": {"docs": L.DOCS[job]},
        "paired": {"rounds": 3, "mean_ratio": 1.10, "p99_ratio": 0.95},
        "blocks": {"rounds": 3, "mean_ratio": 1.12, "p99_ratio": 0.96},
        "build_summary": {
            "A1": {"median_s": 217.0},
            "O1": {"median_s": 258.0},
            "A4": {"median_s": 106.0},
            "O4": {"median_s": 113.0},
        },
        "avgdl": {
            "lucene": {"max_doc": L.DOCS[job], "doc_count": L.DOCS[job]},
            "ours_docs": L.DOCS[job],
            "flagged_built": 100,
            "cleared_by_avgdl": 86,
            "token_attributed": 14,
            "unexplained": 0,
        },
        "quality": {
            "lucene_norms": {"mrr@10": 0.18357057579478794},
            "exact": {"mrr@10": 0.1841972529221814},
        },
    }
    if job == "v2_50m":
        r["paired"] = {"rounds": 3, "mean_ratio": 0.80, "p99_ratio": 0.60}
        r["blocks"] = {"rounds": 3, "mean_ratio": 0.81, "p99_ratio": 0.58}
        r["build_summary"] = {"A4": {"median_s": 600.0}, "O4": {"median_s": 500.0}}
        del r["quality"]
    for path, value in over.items():
        node = r
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return r


def held(out: dict) -> dict:
    return {c["id"]: c["held"] for c in out["claims"]}


BASE = {
    "target:msmarco": False,
    "target:v2_50m": False,
    "target_build:msmarco": False,
    **{c: True for c in L.CLAIMS if not c.startswith("target")},
}


def test_the_base_runs_hold_every_band_and_miss_every_target():
    out = L.score({"msmarco": run("msmarco"), "v2_50m": run("v2_50m")}, HEAD)
    assert held(out) == BASE
    assert out["called"] == len(L.CLAIMS) and out["not_called"] == []
    assert out["targets_met"] == {
        "target:msmarco": False,
        "target:v2_50m": False,
        "target_build:msmarco": False,
    }


FLIPS = [
    # (job, overrides, claim that flips alone)
    ("msmarco", {"paired.mean_ratio": 0.849, "blocks.mean_ratio": 0.86}, "band:mean:msmarco"),
    ("msmarco", {"blocks.mean_ratio": 1.301, "paired.mean_ratio": 1.29}, "band:mean:msmarco"),
    ("msmarco", {"paired.p99_ratio": 1.151}, "band:p99:msmarco"),
    ("msmarco", {"blocks.p99_ratio": 0.749}, "band:p99:msmarco"),
    ("msmarco", {"build_summary.A4": {"median_s": 113.0 * 1.201}}, "band:build4:msmarco"),
    ("msmarco", {"build_summary.A1": {"median_s": 258.0 * 1.001}}, "band:build1:msmarco"),
    ("msmarco", {"avgdl.unexplained": 1}, "unexplained:msmarco"),
    ("msmarco", {"avgdl.cleared_by_avgdl": 69}, "avgdl_clears:msmarco"),
    (
        "msmarco",
        {"quality.lucene_norms": {"mrr@10": 0.18357057579478794 + 0.0000501}},
        "quality:msmarco",
    ),
    ("msmarco", {"quality.exact": {"mrr@10": 0.1841972529221814 - 0.0000501}}, "quality:msmarco"),
    ("msmarco", {"blocks.mean_ratio": 1.151}, "designs_agree"),
    ("msmarco", {"avgdl.ours_docs": L.DOCS["msmarco"] - 1}, "docs"),
    ("msmarco", {"input.docs": L.DOCS["msmarco"] + 1}, "docs"),
    ("v2_50m", {"paired.mean_ratio": 0.599, "blocks.mean_ratio": 0.62}, "band:mean:v2_50m"),
    ("v2_50m", {"blocks.p99_ratio": 1.101}, "band:p99:v2_50m"),
    ("v2_50m", {"build_summary.O4": {"median_s": 600.0 / 1.501}}, "band:build4:v2_50m"),
    ("v2_50m", {"avgdl.unexplained": 2}, "unexplained:v2_50m"),
    ("v2_50m", {"avgdl.lucene": {"max_doc": L.DOCS["v2_50m"], "doc_count": 1}}, "docs"),
]


@pytest.mark.parametrize(("job", "over", "flips"), FLIPS)
def test_each_claim_fails_alone_just_past_its_bound(job, over, flips):
    runs = {"msmarco": run("msmarco"), "v2_50m": run("v2_50m")}
    runs[job] = run(job, **over)
    got = held(L.score(runs, HEAD))
    want = dict(BASE)
    want[flips] = not want[flips]
    assert got == want


def test_targets_hold_only_with_all_four_ratios_at_1_2():
    all_in = {
        "paired.mean_ratio": 1.2,
        "paired.p99_ratio": 1.2,
        "blocks.mean_ratio": 1.2,
        "blocks.p99_ratio": 1.2,
    }
    out = L.score({"msmarco": run("msmarco", **all_in), "v2_50m": run("v2_50m")}, HEAD)
    assert held(out)["target:msmarco"] is True
    for k in all_in:
        one = {**all_in, k: 1.199}
        out = L.score({"msmarco": run("msmarco", **one), "v2_50m": run("v2_50m")}, HEAD)
        assert held(out)["target:msmarco"] is False, k
    fast = run("msmarco", **{"build_summary.A4": {"median_s": 113.0 * 1.5}})
    assert held(L.score({"msmarco": fast, "v2_50m": run("v2_50m")}, HEAD))["target_build:msmarco"]


@pytest.mark.parametrize(
    ("over", "problem"),
    [
        ({"phase": "blocks"}, "phase"),
        ({"config.rounds": 2}, "config rounds"),
        ({"config.cpu": None}, "config cpu"),
        ({"commit": "b" * 40}, "commit"),
        ({"commit_dirty": True}, "commit_dirty"),
        ({"queries": 6979}, "queries"),
        ({"blocks.rounds": 2}, "blocks rounds"),
        ({"machine": {}}, "no CPU model"),
    ],
)
def test_a_job_that_does_not_count_is_not_called(over, problem):
    bad = run("msmarco", **over)
    p = L.problems("msmarco", bad, HEAD)
    assert any(x.startswith(problem) for x in p), p
    out = L.score({"msmarco": bad, "v2_50m": run("v2_50m")}, HEAD)
    calls = held(out)
    assert all(calls[c] is None for c in L.CLAIMS if c.endswith(":msmarco"))
    assert calls["designs_agree"] is None and calls["docs"] is None
    assert out["targets_met"]["target:msmarco"] is False
    assert calls["band:mean:v2_50m"] is True


def test_no_avgdl_phase_and_no_file_do_not_count():
    r = run("v2_50m")
    del r["avgdl"]
    assert "no avgdl phase" in L.problems("v2_50m", r, HEAD)
    assert L.problems("v2_50m", None, HEAD) == ["no file"]


def test_cleared_head_must_be_a_full_sha():
    with pytest.raises(SystemExit):
        L.score({}, "abc123")


def test_a_changed_prediction_is_refused():
    pred = json.loads((ROOT / "results/lucene_lanes_prediction.json").read_text())
    for key, value in [("target_latency", 1.1), ("claims", {**L.CLAIMS, "docs": 0.5})]:
        bad = copy.deepcopy(pred)
        bad["rules"][key] = value
        with pytest.raises(SystemExit):
            L.check_prediction(bad)


def test_the_outcome_command_runs_and_keeps_prose(tmp_path):
    for job in L.JOBS:
        (tmp_path / f"lucene_lanes_{job}.json").write_text(json.dumps(run(job)))
    (tmp_path / "lucene_lanes_outcome.json").write_text(json.dumps({"reading": "kept"}))
    pred = ROOT / "results/lucene_lanes_prediction.json"
    cmd = [sys.executable, "-m", "search_engine.bench.lucene_lanes", "outcome"]
    cmd += ["--cleared-head", HEAD, "--results-dir", str(tmp_path), "--prediction", str(pred)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "13 of 16 called claims held" in p.stdout
    out = json.loads((tmp_path / "lucene_lanes_outcome.json").read_text())
    assert out["reading"] == "kept" and out["cleared_head"] == HEAD
