"""The answer-v2 Kaggle kernel's checks and the negatives CLI it calls."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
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
        (199, 199, 1, False),
        (200, 201, 1, False),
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
    for phase in ("__V2_PHASE__", "outcome", ""):
        k.PHASE = phase
        with pytest.raises(SystemExit, match="only questions, answers, judges"):
            k.main()


def test_the_driver_needs_a_phase_for_answer_v2():
    for env in ({}, {"PHASE": "outcome"}):
        r = subprocess.run(
            ["bash", "scripts/kaggle-answer-eval.sh", "push"],
            cwd=ROOT,
            env={"PATH": "/usr/bin:/bin", "KIND": "answer-v2", **env},
            capture_output=True,
            text=True,
        )
        assert (
            r.returncode == 2 and "needs PHASE=questions, PHASE=answers or PHASE=judges" in r.stderr
        )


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


QUESTIONS = {
    "single": ["q0", "q1"],
    "single_new": ["s0"],
    "multihop": ["m0"],
    "out_of_corpus": ["o0"],
}


def frozen_top(kind: str, qid: str) -> list[str]:
    return [f"{qid}-{j}" for j in range(5)]


def session(
    tmp_path,
    monkeypatch,
    *,
    inputs=True,
    questions=True,
    same_bytes=True,
    records=200,
    drift=None,
    raw=None,
    planner=False,
):
    """The kernel with a recording ``sh``: each drafting command writes a
    result file whose searches return the frozen top-5, unless ``drift``
    names a run whose first record's search differs."""
    import gzip

    k = kernel()
    k.REPO = str(tmp_path)
    k.OUT = str(tmp_path / "out")
    k.SHA = "abc"
    (tmp_path / "out").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "eval" / "answers").mkdir(parents=True)
    if questions:
        for p in k.NEW_SETS:
            (tmp_path / p).write_text("{}\n")
    frozen = {
        "k": 5,
        "sets": {
            kind: [{"id": q, "passages": [{"doc_id": d} for d in frozen_top(kind, q)]} for q in qs]
            for kind, qs in QUESTIONS.items()
        },
    }
    if inputs:
        with gzip.open(tmp_path / k.INPUTS, "wt") as f:
            json.dump(frozen, f)
    calls: list[str] = []
    raw = raw or {}
    noplan_name = k.NOPLAN

    def sh(cmd, cwd=None, env=None, check=True):
        calls.append(cmd)
        if "--out " not in cmd:
            return 0
        name = cmd.split("--out ")[1].split()[0]
        if "answer_v2_judge" in cmd:
            (tmp_path / "results" / f"{name}.json").write_text("{}")
            return 0
        layer = cmd.split("--layer ")[1].split()[0]
        kinds = (
            cmd.split("--sets ")[1].split(" --")[0].split() if "--sets " in cmd else list(QUESTIONS)
        )
        answers = {}
        for kind in kinds:
            qids = QUESTIONS[kind] * (records // 2 if kind == "single" else 1)
            answers[kind] = [
                {
                    "id": q,
                    "question": f"{q}?",
                    "abstained": False,
                    "sentences": [{"text": "s"}],
                    "raw": raw.get(q, f"draft {q}") if name == noplan_name else f"draft {q}",
                    "queries": [f"{q}?"],
                    "query_hits": [{"query": f"{q}?", "k": 5, "ids": frozen_top(kind, q)}],
                }
                for q in qids
            ]
        if drift == name:
            first = next(iter(answers.values()))[0]
            first["query_hits"][0]["ids"] = first["query_hits"][0]["ids"][::-1]
        if planner and name == noplan_name:
            for recs in answers.values():
                recs[0]["queries"] = ["sub a", "sub b"]
        payload = {"layer": layer, "answers": answers}
        if "--max-hops " in cmd:
            payload["max_hops"] = int(cmd.split("--max-hops ")[1].split()[0])
        (tmp_path / "results" / f"{name}.json").write_text(json.dumps(payload))
        return 0

    monkeypatch.setattr(k, "sh", sh)
    monkeypatch.setattr(k.filecmp, "cmp", lambda a, b, shallow=True: same_bytes)
    return k, calls


def drafting(calls: list[str]) -> list[str]:
    return [c for c in calls if "--layer" in c]


def test_the_answers_session_runs_pilot_then_rest_then_v1_all_unjudged(tmp_path, monkeypatch):
    k, calls = session(tmp_path, monkeypatch)
    k.phase_answers({})
    assert "--export-inputs /tmp/inputs_check.json.gz" in calls[0]
    runs = drafting(calls)
    assert len(runs) == 3 and len(calls) == 4  # no negatives here: a runner builds them
    pilot, rest, v1 = runs
    assert "--layer v2" in pilot and "--sets single " in pilot and f"--out {k.PILOT}" in pilot
    assert "--layer v2" in rest and "--sets single_new multihop out_of_corpus" in rest
    assert "--layer v1" in v1 and "--sets" not in v1 and f"--out {k.V1}" in v1
    assert all("--judge none" in c and f"--model {k.QWEN}" in c for c in runs)
    assert sorted(os.listdir(tmp_path / "out")) == sorted(
        [f"{n}.json" for n in (k.PILOT, k.REST, k.V1)]
        + ["inputs_answer_v2.json.gz"]
        + [os.path.basename(p) for p in k.NEW_SETS]
    )


def test_a_byte_mismatch_stops_before_any_drafting(tmp_path, monkeypatch):
    k, calls = session(tmp_path, monkeypatch, same_bytes=False)
    with pytest.raises(SystemExit, match="differ from the committed"):
        k.phase_answers({})
    assert drafting(calls) == []


@pytest.mark.parametrize("missing", ["inputs", "questions"])
def test_the_answers_session_needs_committed_questions_and_inputs(tmp_path, monkeypatch, missing):
    k, calls = session(tmp_path, monkeypatch, **{missing: False})
    with pytest.raises(SystemExit, match="run and commit PHASE=questions first"):
        k.phase_answers({})
    assert calls == []


def test_a_failing_pilot_drafts_nothing_more(tmp_path, monkeypatch):
    k, calls = session(tmp_path, monkeypatch, records=198)
    with pytest.raises(SystemExit, match="pilot failed: 198 records"):
        k.phase_answers({})
    assert len(drafting(calls)) == 1


@pytest.mark.parametrize("run", ["PILOT", "REST", "V1"])
def test_a_search_that_differs_from_the_frozen_top_5_stops_the_session(tmp_path, monkeypatch, run):
    k, calls = session(tmp_path, monkeypatch, drift=getattr(kernel(), run))
    with pytest.raises(SystemExit, match="differ from the frozen inputs"):
        k.phase_answers({})
    assert len(drafting(calls)) == ["PILOT", "REST", "V1"].index(run) + 1


def test_retrieval_check_rules(tmp_path, monkeypatch):
    k, _ = session(tmp_path, monkeypatch)

    def check(layer, record):
        (tmp_path / "results" / "r.json").write_text(
            json.dumps({"layer": layer, "answers": {"single": [record]}})
        )
        return k.retrieval_mismatches("r")

    ok = frozen_top("single", "q0")
    base = {"id": "q0", "question": "q0?", "queries": ["q0?"]}
    hit = {"query": "q0?", "k": 5, "ids": ok}
    assert check("v1", {**base, "query_hits": [hit]}) == []
    assert check("v1", {**base, "query_hits": []}) != []  # v1 must have searched the question
    assert check("v2", {**base, "query_hits": []}) != []  # so must v2 with no sub-query
    sub = {**base, "queries": ["a", "b"], "query_hits": [{"query": "a", "k": 5, "ids": ["x"]}]}
    assert check("v2", sub) == []  # sub-queries are not frozen
    assert check("v2", {**sub, "query_hits": [{**hit, "ids": ok[::-1]}]}) != []
    assert check("v1", {**base, "query_hits": [{**hit, "k": 4, "ids": ok[:4]}]}) != []
    # Only the third id differs.
    third = [*ok[:2], "elsewhere", *ok[3:]]
    assert check("v1", {**base, "query_hits": [{**hit, "ids": third}]}) != []
    # A v1 record must have searched its question even if its queries say otherwise.
    assert check("v1", {**base, "queries": ["other"], "query_hits": []}) != []
    assert check("v2", {**base, "queries": ["other"], "query_hits": []}) == []
    # Same five ids, but asked for six: not the frozen search.
    assert check("v1", {**base, "query_hits": [{**hit, "k": 6}]}) != []


def test_the_questions_session_refuses_existing_question_files(tmp_path, monkeypatch):
    k, calls = session(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="generated once"):
        k.phase_questions({})
    assert calls == []
    k2, calls2 = session(tmp_path / "fresh", monkeypatch, questions=False, inputs=False)
    k2.phase_questions({})
    assert [c.split("answer_eval_v2 ")[1] for c in calls2] == [
        f"--generate --model {k2.QWEN}",
        "--export-inputs",
    ]


def test_setup_refuses_a_model_at_another_digest(monkeypatch):
    k = kernel()
    k.QWEN, k.QWEN_DIGEST = "m", "pinned"
    k.LLAMA, k.LLAMA_DIGEST = "j", "pinned-j"
    k.PHASE = "answers"
    for name in ("sh", "fetch_arxiv", "ollama_serve"):
        monkeypatch.setattr(k, name, lambda *a, **kw: 0)
    monkeypatch.setattr(k, "tags", lambda: {"m": "other"})
    with pytest.raises(SystemExit, match="digest other != pinned pinned"):
        k.setup()
    monkeypatch.setattr(k, "tags", lambda: {"m": "pinned"})
    assert k.setup() == {"m": "pinned"}  # the answers phase pulls only the drafting model
    k.PHASE = "judges"
    monkeypatch.setattr(k, "tags", lambda: {"m": "pinned", "j": "other"})
    with pytest.raises(SystemExit, match="j digest other != pinned pinned-j"):
        k.setup()
    monkeypatch.setattr(k, "tags", lambda: {"m": "pinned", "j": "pinned-j"})
    assert k.setup() == {"m": "pinned", "j": "pinned-j"}


def test_outputs_never_include_the_frozen_prediction(tmp_path, monkeypatch):
    """Session 1 copied results/answer_v2_1000_prediction.json into its output
    through a glob, and fetch's glob would have copied it back over the frozen
    file. Both now name the three answer files."""
    k, _ = session(tmp_path, monkeypatch)
    (tmp_path / "results" / "answer_v2_1000_prediction.json").write_text("{}")
    for name in k.OUTPUTS:
        (tmp_path / "results" / f"{name}.json").write_text("{}")
    k.collect()
    out = set(os.listdir(tmp_path / "out"))
    assert "answer_v2_1000_prediction.json" not in out
    assert {f"{n}.json" for n in k.OUTPUTS} <= out
    assert len(k.OUTPUTS) == 7
    driver = (ROOT / "scripts" / "kaggle-answer-eval.sh").read_text()
    fetched = set(re.findall(r'"\$DIR"/out/(answer_v2_1000_\w+\.json)', driver))
    assert fetched == {f"{n}.json" for n in k.OUTPUTS}
    assert "answer_v2_1000_*" not in driver


def judges_session(tmp_path, monkeypatch, *, negatives=True, **kw):
    """Session 3 at a commit with session 2's answers and the negatives."""
    k, calls = session(tmp_path, monkeypatch, **kw)
    for name, layer, sets in (
        (k.PILOT, "v2", "--sets single"),
        (k.REST, "v2", "--sets single_new multihop out_of_corpus"),
        (k.V1, "v1", ""),
    ):
        k.sh(f"answer_eval_v2 --layer {layer} {sets} --out {name}")
    calls.clear()
    if negatives:
        (tmp_path / "eval" / "answer_v2").mkdir(parents=True)
        (tmp_path / k.NEGATIVES).write_bytes(b"neg")
    return k, calls


def test_the_judges_session_drafts_the_ablation_then_runs_qwen_then_llama(tmp_path, monkeypatch):
    k, calls = judges_session(tmp_path, monkeypatch)
    k.phase_judges({})
    assert "--export-inputs /tmp/inputs_check.json.gz" in calls[0]
    (ablation,) = drafting(calls)
    assert "--layer v2" in ablation and "--max-hops 1" in ablation and "--sets single " in ablation
    assert "--judge none" in ablation and f"--out {k.NOPLAN}" in ablation
    judges = [c for c in calls if "answer_v2_judge" in c]
    answers = f"--answers {k.V1} {k.PILOT} {k.REST} {k.NOPLAN} "
    assert judges == [
        f"uv run --no-sync python -m search_engine.bench.answer_v2_judge --judge {k.QWEN} "
        f"{answers}--out {k.JUDGED['qwen']}",
        f"uv run --no-sync python -m search_engine.bench.answer_v2_judge --judge {k.LLAMA} "
        f"{answers}--out {k.JUDGED['llama']}",
    ]
    # Each judge leaves the GPU before the next one loads.
    assert calls.index(f"ollama stop {k.QWEN}") < calls.index(judges[1])
    record = json.loads((tmp_path / "results" / f"{k.NOPLAN_DRAFTS}.json").read_text())
    assert (record["questions"], record["equal"]) == (200, 200)
    assert {f"{n}.json" for n in k.OUTPUTS} <= set(os.listdir(tmp_path / "out"))


def test_draft_equality_counts_each_question(tmp_path, monkeypatch):
    k, _ = judges_session(tmp_path, monkeypatch, raw={"q0": "something else"})
    k.phase_judges({})
    record = json.loads((tmp_path / "results" / f"{k.NOPLAN_DRAFTS}.json").read_text())
    assert (record["questions"], record["equal"]) == (200, 100)  # the harness repeats q0, q1
    assert {p["id"] for p in record["per_question"] if not p["equal"]} == {"q0"}


@pytest.mark.parametrize("missing", ["negatives", "answers"])
def test_the_judges_session_needs_committed_answers_and_negatives(tmp_path, monkeypatch, missing):
    k, calls = judges_session(tmp_path, monkeypatch, negatives=missing != "negatives")
    if missing == "answers":
        (tmp_path / "results" / f"{k.REST}.json").unlink()
    with pytest.raises(SystemExit, match="commit the answers and negatives first"):
        k.phase_judges({})
    assert calls == []


def test_the_judges_session_runs_once(tmp_path, monkeypatch):
    k, calls = judges_session(tmp_path, monkeypatch)
    (tmp_path / "results" / f"{k.JUDGED['llama']}.json").write_text("{}")
    with pytest.raises(SystemExit, match="session 3 runs once"):
        k.phase_judges({})
    assert calls == []


def test_a_planned_ablation_record_stops_before_any_judging(tmp_path, monkeypatch):
    k, calls = judges_session(tmp_path, monkeypatch, planner=True)
    with pytest.raises(SystemExit, match="is not planner-off"):
        k.phase_judges({})
    assert not any("answer_v2_judge" in c for c in calls)


def test_an_ablation_search_off_the_frozen_top_5_stops_before_any_judging(tmp_path, monkeypatch):
    k, calls = judges_session(tmp_path, monkeypatch, drift=kernel().NOPLAN)
    with pytest.raises(SystemExit, match="differ from the frozen inputs"):
        k.phase_judges({})
    assert not any("answer_v2_judge" in c for c in calls)


def test_planner_off_needs_max_hops_1_and_the_question_as_only_query(tmp_path, monkeypatch):
    k, _ = judges_session(tmp_path, monkeypatch)
    path = tmp_path / "results" / "r.json"
    one = {"question": "q?", "queries": ["q?"], "id": "q0"}
    path.write_text(json.dumps({"max_hops": 1, "answers": {"single": [one]}}))
    assert k.planner_off("r") == []
    path.write_text(json.dumps({"answers": {"single": [one]}}))
    assert k.planner_off("r") == ["max_hops None, not 1"]
    two = {**one, "queries": ["a", "b"]}
    path.write_text(json.dumps({"max_hops": 1, "answers": {"single": [two]}}))
    assert k.planner_off("r") == ["single/q0: queries ['a', 'b']"]
