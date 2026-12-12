"""The answer-v2 Kaggle kernel's checks and the negatives CLI it calls."""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def kernel():
    spec = importlib.util.spec_from_file_location(
        "kaggle_answer_v2", ROOT / "scripts" / "kaggle_answer_v2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_pilot(repo: Path, answered: int, total: int = 200, sentences: int = 1) -> None:
    (repo / "results").mkdir(parents=True, exist_ok=True)
    recs = [
        {"abstained": i >= answered, "sentences": [{"text": "s"}] * sentences} for i in range(total)
    ]
    (repo / "results" / "pilot.json").write_text(json.dumps({"answers": {"single": recs}}))


@pytest.mark.parametrize(
    ("answered", "total", "sentences", "ok"),
    [
        (190, 200, 1, True),
        (100, 200, 1, True),
        (99, 200, 1, False),
        (200, 150, 1, False),
        (180, 200, 0, False),
    ],
)
def test_the_pilot_stops_the_session_on_a_broken_pipeline(tmp_path, answered, total, sentences, ok):
    k = kernel()
    k.REPO = str(tmp_path)
    write_pilot(tmp_path, answered, total, sentences)
    assert (k.pilot_ok("pilot") is None) is ok


def test_the_kernel_refuses_an_unwritten_phase_before_any_setup():
    k = kernel()
    for phase in ("__V2_PHASE__", "judges", ""):
        k.PHASE = phase
        with pytest.raises(SystemExit, match="only questions and answers"):
            k.main()


def test_the_driver_needs_a_phase_for_answer_v2():
    for env in ({}, {"PHASE": "judges"}):
        r = subprocess.run(
            ["bash", "scripts/kaggle-answer-eval.sh", "push"],
            cwd=ROOT,
            env={"PATH": "/usr/bin:/bin", "KIND": "answer-v2", **env},
            capture_output=True,
            text=True,
        )
        assert r.returncode == 2 and "needs PHASE=questions or PHASE=answers" in r.stderr


def test_negatives_cli_reads_v2_answer_files_and_refuses_anything_else(tmp_path, monkeypatch):
    import search_engine.bench.answer_eval as ae
    import search_engine.bench.answer_v2_negatives as an
    import search_engine.bench.util as util

    ids = [f"p{i:02d}" for i in range(20)]
    titles = {d: f"T{d}" for d in ids}
    texts = {d: f"text {d}" for d in ids}

    class Index:
        def search(self, q, k):
            i = ids.index(q.split()[0][1:])
            return [(ids[(i + j) % len(ids)], 1.0) for j in range(k)]

    def rec(qid, shown, cites):
        return {"id": qid, "retrieved": shown, "sentences": [{"text": qid, "citations": cites}]}

    def put(name, layer, answers):
        (tmp_path / f"{name}.json").write_text(json.dumps({"layer": layer, "answers": answers}))

    put("v2a", "v2", {"single": [rec("q0", ["p00", "p01"], ["p00"])]})
    put(
        "v2b",
        "v2",
        {
            "single_new": [rec("s0", ["p05", "p06"], ["p06"])],
            "multihop": [rec("m0", ["p10"], ["p10"])],
            "out_of_corpus": [rec("o0", ["p15"], ["p15"])],
        },
    )
    put("v1", "v1", {"single": []})
    put("dup", "v2", {"single": []})
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ae, "load_corpus", lambda n: (titles, texts))
    monkeypatch.setattr(ae, "build_index", lambda *a: Index())
    out = tmp_path / "n" / "negatives.json.gz"

    def run(*names):
        monkeypatch.setattr(sys, "argv", ["x", "--answers", *names, "--out", str(out)])
        an.main()

    run("v2a", "v2b")
    first = out.read_bytes()
    neg = json.loads(gzip.decompress(first))
    assert neg["final_sentences"] == 3 and set(neg["answers_files"]) == {"v2a", "v2b"}
    assert {i["set"] for i in neg["items"]} == {"single", "single_new", "multihop"}
    run("v2a", "v2b")
    assert out.read_bytes() == first
    with pytest.raises(SystemExit, match="not v2"):
        run("v1", "v2b")
    with pytest.raises(SystemExit, match="two answer files"):
        run("v2a", "dup", "v2b")
    with pytest.raises(SystemExit, match="no answers for"):
        run("v2a")
