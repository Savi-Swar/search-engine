"""The push script, run for real against a stub ``kaggle``: a scored rerank13
session pushes only as the prediction plans it, with the plan's cap."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    "scripts/kaggle-answer-eval.sh",
    "scripts/kaggle_rerank13.py",
    "src/search_engine/pins.py",
    "results/rerank13_prediction.json",
    "results/rerank13_prediction_addendum.json",
)
SPLADE = "saviturswarup1/search-engine-splade-v4"
TRAIN_KERNEL = "saviturswarup1/search-engine-rerank13-train"


def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A repository holding the committed files, pushed to a local 'origin'
    branch so the script's 'is it on GitHub' check passes; stubs for ``uv``
    (runs this interpreter) and ``kaggle`` (records each push, never sends)."""
    base = tmp_path_factory.mktemp("push")
    remote, work, stubs = base / "remote.git", base / "work", base / "stubs"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work.mkdir()
    _git(work, "init", "-q")
    for f in FILES:
        (work / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, work / f)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "plan")
    _git(work, "remote", "add", "origin", str(remote))
    _git(work, "push", "-q", "origin", "HEAD:refs/heads/claude/rerank13")
    _git(work, "fetch", "-q", "origin")
    # uncommitted edits to the plan: the script must read the plan at the
    # pushed commit, never the working tree
    pred_path = work / "results/rerank13_prediction.json"
    pred = json.loads(pred_path.read_text())
    pred["time_plan"]["sessions"]["A"]["cap_s"] = 1
    pred_path.write_text(json.dumps(pred))
    add_path = work / "results/rerank13_prediction_addendum.json"
    add = json.loads(add_path.read_text())
    add["sessions"]["C"]["cap_s"] = 1
    add_path.write_text(json.dumps(add))
    stubs.mkdir()
    _exe(
        stubs / "uv",
        "#!/bin/sh\n"
        '[ "$1" = run ] && shift\n[ "$1" = --no-sync ] && shift\n[ "$1" = python ] && shift\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    _exe(
        stubs / "kaggle",
        "#!/bin/sh\n"
        'n=$(ls "$KAGGLE_STUB_REC" | wc -l | tr -d " ")\n'
        'echo "$@" > "$KAGGLE_STUB_REC/call$n.args"\n'
        'cp "$4/run.py" "$KAGGLE_STUB_REC/call$n.run.py"\n'
        'cp "$4/kernel-metadata.json" "$KAGGLE_STUB_REC/call$n.meta.json"\n'
        'echo "Kernel version 1 successfully pushed."\n',
    )
    return work, stubs, _git(work, "rev-parse", "HEAD")


def push(repo, tmp_path, **env):
    work, stubs, sha = repo
    rec = tmp_path / "rec"
    rec.mkdir()
    full = {
        "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "TMPDIR": str(tmp_path),
        "KAGGLE_STUB_REC": str(rec),
        "KIND": "rerank13",
        "DATASET": SPLADE,
        **env,
    }
    r = subprocess.run(
        ["bash", "scripts/kaggle-answer-eval.sh", "push", sha],
        cwd=work,
        env=full,
        capture_output=True,
        text=True,
    )
    calls = sorted(rec.glob("*.args"))
    return r, calls, rec


SESSION_C = {
    "PHASE": "big",
    "SESSION": "C",
    "RERANKER_KERNEL": TRAIN_KERNEL,
    "EVAL": "fever+climate-fever",
    "RESULT": "rerank13_c",
    "STEPS": "25000",
    "SLICES": "--slice-docs 200000",
}
SESSION_A = {
    "PHASE": "train",
    "SESSION": "A",
    "EVAL": "scifact nfcorpus arguana scidocs fiqa trec-covid quora touche2020",
    "RESULT": "rerank13_a",
    "STEPS": "25000",
    "SLICES": "--slice-docs 200000",
}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"SESSION": None}, "needs SESSION=A, B or C"),
        ({"EVAL": "fever"}, "eval 'fever', planned 'fever+climate-fever'"),
        ({"CAP_S": "11880"}, "CAP_S 11880, planned 15120"),
        ({"STEPS": "300"}, "steps 300, planned 25000"),
        ({"SLICES": None}, "slices '', planned '--slice-docs 200000'"),
        ({"SESSION": "B"}, "planned 'nq dbpedia-entity hotpotqa'"),
    ],
)
def test_a_push_that_differs_from_the_plan_is_refused_before_kaggle(
    repo, tmp_path, change, message
):
    env = {k: v for k, v in (SESSION_C | change).items() if v is not None}
    r, calls, _ = push(repo, tmp_path, **env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert message in r.stderr
    assert calls == []  # kaggle never ran


def _pushed(rec: Path) -> tuple[str, dict]:
    (run,) = rec.glob("*.run.py")
    (meta,) = rec.glob("*.meta.json")
    return run.read_text(), json.loads(meta.read_text())


def test_session_c_pushes_with_the_addendums_cap(repo, tmp_path):
    r, calls, rec = push(repo, tmp_path, **SESSION_C)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(calls) == 1 and calls[0].read_text().split()[:3] == ["kernels", "push", "-p"]
    run, meta = _pushed(rec)
    assert 'CAP_S = int("15120")' in run
    assert 'STEPS = int("25000")' in run
    assert 'PHASE = "big"' in run
    assert 'EVAL = "fever+climate-fever".split()' in run
    assert 'RESULT = "rerank13_c"' in run
    assert 'SLICES = "--slice-docs 200000"' in run
    assert f'SHA = "{repo[2]}"' in run
    assert meta["id"] == "saviturswarup1/search-engine-rerank13-big"
    assert meta["dataset_sources"] == [SPLADE] and meta["kernel_sources"] == [TRAIN_KERNEL]
    assert meta["is_private"] is True and meta["enable_gpu"] is True


def test_session_a_pushes_with_its_own_cap(repo, tmp_path):
    r, _, rec = push(repo, tmp_path, **SESSION_A)
    assert r.returncode == 0, r.stdout + r.stderr
    run, meta = _pushed(rec)
    assert 'CAP_S = int("10800")' in run
    assert 'PHASE = "train"' in run and 'RESULT = "rerank13_a"' in run
    assert meta["id"] == "saviturswarup1/search-engine-rerank13-train"
    assert meta["kernel_sources"] == []


def test_a_matching_hand_cap_is_accepted(repo, tmp_path):
    r, _, rec = push(repo, tmp_path, **SESSION_C, CAP_S="15120")
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'CAP_S = int("15120")' in _pushed(rec)[0]


XL = {"PHASE": "xlprobe", "BASE": "google/electra-base-discriminator", "STEPS": "1500",
      "RESULT": "rerank_xl_probe", "CAP_S": "9000", "DATASET": ""}  # fmt: skip


def test_the_unscored_xl_probe_pushes_its_base_and_cap_without_a_plan(repo, tmp_path):
    r, _, rec = push(repo, tmp_path, **XL)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "session" not in r.stdout  # no plan read: it is unscored
    run, meta = _pushed(rec)
    assert 'PHASE = "xlprobe"' in run and 'CAP_S = int("9000")' in run
    assert 'BASE = "google/electra-base-discriminator"' in run
    assert 'STEPS = int("1500")' in run and 'RESULT = "rerank_xl_probe"' in run
    assert meta["id"] == "saviturswarup1/search-engine-rerank13-xlprobe"
    assert meta["dataset_sources"] == [] and meta["kernel_sources"] == []
    assert meta["is_private"] is True and meta["enable_gpu"] is True


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"BASE": None}, "PHASE=xlprobe needs BASE"),
        ({"CAP_S": None}, "PHASE=xlprobe needs CAP_S > 0"),
        ({"CAP_S": "0"}, "PHASE=xlprobe needs CAP_S > 0"),
        ({"BASE": "bert-large-uncased"}, "is not a pinned repo"),
    ],
)
def test_the_xl_probe_is_refused_without_a_pinned_base_or_a_cap(repo, tmp_path, change, message):
    env = {k: v for k, v in (XL | change).items() if v is not None}
    r, calls, _ = push(repo, tmp_path, **env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert message in r.stderr
    assert calls == []
