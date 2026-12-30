"""The scored HNSW-against-hnswlib row: the frozen rules, job validity, every
claim just inside and just past its bound, and the outcome command."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from search_engine.bench import hnsw_x86_eq as e

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "results" / "hnsw_x86_eq_prediction.json"
HEAD = "a" * 40
EPYC = "AMD EPYC 9V74 80-Core Processor"
XEON = "Intel(R) Xeon(R) 6975P-C"
SEVEN = "AMD EPYC 7763 64-Core Processor"


def make_job(cpu: str, scored: float, base: float = 1.0, *, gap: float = 0.001) -> dict:
    """A job whose every claim ef has the given ratio for each arm."""

    def arm(name: str, ratio: float) -> dict:
        return {
            "requested": name,
            "recall_matched": [
                {"ef": ef, "recall": 0.9, "hnswlib_us": ratio, "ours_us": 1.0, "ratio": ratio}
                for ef in e.CLAIM_EFS
            ],
            "points": [
                {"ef": ef, "recall@10_ours": 0.95 + gap, "recall@10_hnswlib": 0.95} for ef in e.EFS
            ],
        }

    return {
        "setup": dict(e.SETUP) | {"commit": HEAD, "commit_dirty": False},
        "machine": {"cpu": cpu},
        "workers": [arm(e.BASE, base), arm(e.SCORED, scored)],
    }


def held(out: dict, cid: str) -> bool | None:
    (c,) = [c for c in out["claims"] if c["id"] == cid]
    return c["held"]


def test_the_prediction_is_the_modules_rules():
    pred = json.loads(PRED.read_text())
    e.check_prediction(pred)
    assert pred["rules"]["claims"]["row"] == round(e.row_chance(), 2) == 0.21
    for key in ("claim_efs", "at_or_above", "scored_arm"):
        bad = copy.deepcopy(pred)
        bad["rules"][key] = "changed"
        with pytest.raises(SystemExit, match=key):
            e.check_prediction(bad)


def test_the_row_chance_is_the_product_over_drawn_models():
    # one model in the pool: four draws are that model, chance its own
    pool, p = e.POOL_COUNTS, e.P_AT_OR_ABOVE
    try:
        e.POOL_COUNTS = {EPYC: 1}
        assert e.row_chance() == pytest.approx(p[EPYC])
        e.POOL_COUNTS = {EPYC: 1, XEON: 1}
        # all four EPYC or all four Xeon: 1/16 each; any mix: both models
        want = (p[EPYC] + p[XEON]) / 16 + (14 / 16) * p[EPYC] * p[XEON]
        assert e.row_chance() == pytest.approx(want)
    finally:
        e.POOL_COUNTS = pool


def test_the_job_script_runs_the_modules_arguments():
    script = (ROOT / "scripts" / "hnsw-x86-eq-job.sh").read_text()
    assert "python -m search_engine.bench.hnsw_x86_eq args" in script
    # a lock re-resolved on a runner would dirty uv.lock, a tracked file
    assert "uv sync --frozen -q" in script and "uv sync -q" not in script
    assert '--name "$NAME"' in script and 'NAME="hnsw_x86_eq_$N"' in script
    assert "1 | 2 | 3 | 4)" in script and e.JOBS == (1, 2, 3, 4)
    got = subprocess.run(
        [sys.executable, "-m", "search_engine.bench.hnsw_x86_eq", "args"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert got == [
        "--kernels", "best,best-pf8-hp", "--efs", "10,14,20,28,40,56,80,113,160,226",
        "--blocks", "5", "--pq-rounds", "2",
    ]  # fmt: skip


def test_a_job_score_is_the_geometric_mean_over_the_claim_efs():
    job = make_job(EPYC, 1.0)
    for m, r in zip(job["workers"][1]["recall_matched"], [1, 2, 4, 1, 1, 1, 1], strict=True):
        m["ratio"] = float(r)
    assert e.job_score(job, e.SCORED) == pytest.approx(math.exp(math.log(8) / 7))
    del job["workers"][1]["recall_matched"][3]  # ef 40 unmatched
    assert e.job_score(job, e.SCORED) is None
    assert "best-pf8-hp: not every claim ef matched" in e.job_problems(job, HEAD)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda j: j["setup"].update(commit="b" * 40), "commit"),
        (lambda j: j["setup"].update(commit_dirty=True), "commit_dirty"),
        (lambda j: j["setup"].update(commit_dirty=None), "commit_dirty"),
        (lambda j: j["setup"].update(commit=None), "commit"),
        (lambda j: j["setup"].pop("commit"), "commit"),
        (lambda j: j["setup"].update(efs=[10, 20]), "setup efs"),
        (lambda j: j["setup"].update(pq_rounds=1), "setup pq_rounds"),
        (lambda j: j["workers"].reverse(), "arms"),
        (lambda j: j["workers"].pop(), "arms"),
        (lambda j: j["machine"].pop("cpu"), "no CPU model"),
    ],
)
def test_a_job_off_the_plan_does_not_count(change, problem):
    job = make_job(EPYC, 1.3)
    assert e.job_problems(job, HEAD) == []
    change(job)
    assert any(p.startswith(problem) for p in e.job_problems(job, HEAD))


def test_models_are_scored_by_the_median_of_their_jobs():
    jobs = {1: make_job(EPYC, 1.2), 2: make_job(EPYC, 0.9), 3: make_job(EPYC, 1.1),
            4: make_job(XEON, 1.0)}  # fmt: skip
    out = e.score(jobs, HEAD)
    assert out["by_model"][EPYC][e.SCORED] == pytest.approx(1.1)
    assert out["by_model"][EPYC]["jobs"] == [1, 2, 3]
    assert held(out, f"at_or_above:{EPYC}") is True
    assert held(out, f"at_or_above:{XEON}") is True  # exactly 1.00 is at or above
    assert held(out, "row") is True and out["row_decision"]["met"] is True


def test_the_row_misses_when_any_model_is_below():
    jobs = {1: make_job(EPYC, 1.3), 2: make_job(EPYC, 1.3), 3: make_job(SEVEN, 1.2),
            4: make_job(XEON, 0.999)}  # fmt: skip
    out = e.score(jobs, HEAD)
    assert held(out, f"at_or_above:{XEON}") is False
    assert held(out, "row") is False and out["row_decision"]["met"] is False
    (c,) = [c for c in out["claims"] if c["id"] == f"at_or_above:{SEVEN}"]
    assert c["p"] == e.P_AT_OR_ABOVE[SEVEN]
    other = e.score({n: make_job("Some New CPU", 1.1) for n in e.JOBS}, HEAD)
    (c,) = [c for c in other["claims"] if c["id"] == "at_or_above:Some New CPU"]
    assert c["p"] == e.P_OTHER_MODEL


@pytest.mark.parametrize(
    ("cpu", "value", "want"),
    [(EPYC, 1.12, True), (EPYC, 1.1199, False), (EPYC, 1.50, True), (EPYC, 1.5001, False),
     (XEON, 0.85, True), (XEON, 0.8499, False), (XEON, 1.05, True), (XEON, 1.0501, False)],
)  # fmt: skip
def test_bands_hold_inside_and_miss_just_past(cpu, value, want):
    out = e.score({n: make_job(cpu, value) for n in e.JOBS}, HEAD)
    assert held(out, f"band:{cpu}") is want
    other = XEON if cpu == EPYC else EPYC
    assert held(out, f"band:{other}") is None  # not drawn: not called
    assert f"band:{other}" in out["not_called"]


def test_hp_gain_needs_every_job():
    jobs = {n: make_job(EPYC, 1.3, 1.2) for n in e.JOBS}
    assert held(e.score(jobs, HEAD), "hp_gain") is True
    jobs[4] = make_job(EPYC, 1.2, 1.2)  # level counts
    assert held(e.score(jobs, HEAD), "hp_gain") is True
    jobs[4] = make_job(EPYC, 1.1999, 1.2)
    assert held(e.score(jobs, HEAD), "hp_gain") is False


def test_recall_allows_three_thousandths_below_hnswlib():
    jobs = {n: make_job(EPYC, 1.3, gap=-0.003) for n in e.JOBS}
    assert held(e.score(jobs, HEAD), "recall") is True
    jobs[2] = make_job(EPYC, 1.3, gap=-0.0031)
    assert held(e.score(jobs, HEAD), "recall") is False
    jobs[2] = make_job(EPYC, 1.3, gap=0.01)
    jobs[2]["workers"][1]["points"].pop()  # an ef without a recall pair
    assert held(e.score(jobs, HEAD), "recall") is False


def test_fewer_than_three_counting_jobs_call_nothing():
    jobs = {1: make_job(EPYC, 1.3), 2: make_job(EPYC, 1.3), 3: make_job(EPYC, 1.3), 4: None}
    out = e.score(jobs, HEAD)
    assert out["counting_jobs"] == [1, 2, 3] and out["called"] > 0
    jobs[3]["setup"]["commit"] = "c" * 40
    out = e.score(jobs, HEAD)
    assert out["called"] == 0 and out["row_decision"] == {"met": None, "enough_jobs": False}
    assert out["jobs"]["4"]["problems"] == ["no file"]
    with pytest.raises(SystemExit, match="40-character"):
        e.score(jobs, "abc")


def test_a_model_claims_its_scored_arms_median():
    # base arm unlike the scored one, so reading the wrong arm shows
    jobs = {1: make_job(EPYC, 1.2, 0.5), 2: make_job(EPYC, 1.4, 0.7), 3: make_job(EPYC, 1.3, 0.6),
            4: make_job(XEON, 1.05, 2.0)}  # fmt: skip
    out = e.score(jobs, HEAD)
    for cpu, want in ((EPYC, 1.3), (XEON, 1.05)):
        (c,) = [c for c in out["claims"] if c["id"] == f"at_or_above:{cpu}"]
        assert c["value"] == pytest.approx(want) == out["by_model"][cpu][e.SCORED]
    assert held(out, f"at_or_above:{XEON}") is True


def test_recall_fails_when_one_ef_is_past_the_slack():
    # one ef 0.004 below hnswlib, every other 0.02 above: the mean gap is
    # positive, but the claim is at every ef
    jobs = {n: make_job(EPYC, 1.3, gap=0.02) for n in e.JOBS}
    jobs[3]["workers"][1]["points"][4]["recall@10_ours"] = 0.95 - 0.004
    out = e.score(jobs, HEAD)
    assert out["jobs"]["3"]["recall_gap_min"] == pytest.approx(-0.004)
    assert held(out, "recall") is False


def test_the_bench_records_every_planned_setup_key(tmp_path):
    from search_engine.bench import hnsw_x86_ab as ab

    vectors = tmp_path / "v.npy"
    vectors.write_bytes(b"not read as vectors here")
    plan = subprocess.run(
        [sys.executable, "-m", "search_engine.bench.hnsw_x86_eq", "args"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    args = ab.parser().parse_args(["--vectors", str(vectors), "--name", "x", *plan])
    setup = ab.setup_record(args, e.SETUP["n"], e.SETUP["dim"], e.SETUP["queries"])
    missing = set(e.SETUP) | {"commit", "commit_dirty"}
    assert missing <= set(setup), missing - set(setup)
    assert {k: setup[k] for k in e.SETUP} == e.SETUP
    assert isinstance(setup["commit_dirty"], bool)
    assert not [p for p in e.job_problems({"setup": setup}, setup["commit"])
                if p.startswith(("setup ", "commit "))]  # fmt: skip


def test_the_outcome_command_scores_the_files_and_keeps_prose(tmp_path):
    for n in e.JOBS:
        cpu = XEON if n == 4 else EPYC
        (tmp_path / f"hnsw_x86_eq_{n}.json").write_text(json.dumps(make_job(cpu, 1.25)))
    (tmp_path / "hnsw_x86_eq_outcome.json").write_text(json.dumps({"reading": "kept"}))
    cmd = [sys.executable, "-m", "search_engine.bench.hnsw_x86_eq", "outcome",
           "--cleared-head", HEAD, "--results-dir", str(tmp_path),
           "--prediction", str(PRED)]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "row {'met': True" in r.stdout
    out = json.loads((tmp_path / "hnsw_x86_eq_outcome.json").read_text())
    assert out["reading"] == "kept" and out["cleared_head"] == HEAD
    assert held(out, f"band:{XEON}") is False  # 1.25 is past the Xeon band
    assert held(out, f"band:{EPYC}") is True


SCORED_JOBS = {
    # sha256 of the four scored jobs' files as downloaded from offload runs
    # 52657905849, 52657950094, 52657992981 and 52658036141 (2026-12-30)
    1: "417ae602b116a193",
    2: "db5cf9f1758e3d48",
    3: "db308ecca4d51407",
    4: "bcdf05f36f93b797",
}
CLEARED = "fccaa2c417cbcfa6c492e4f3cc9dafbbc7aa72eb"


def test_the_committed_outcome_is_the_scored_jobs_rescored(tmp_path):
    import hashlib
    import shutil

    results = Path(e.__file__).resolve().parents[3] / "results"
    for n, prefix in SCORED_JOBS.items():
        f = results / f"hnsw_x86_eq_{n}.json"
        assert hashlib.sha256(f.read_bytes()).hexdigest().startswith(prefix)
        shutil.copy(f, tmp_path / f.name)
    out = e.outcome(tmp_path, results / "hnsw_x86_eq_prediction.json", CLEARED)
    committed = json.loads((results / "hnsw_x86_eq_outcome.json").read_text())
    assert out == committed
    assert (out["held"], out["called"], out["row_decision"]["met"]) == (6, 8, False)
