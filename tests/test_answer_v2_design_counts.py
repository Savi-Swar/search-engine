"""The counts in DESIGN.md's 2026-12-13 addendum hold on the committed question files."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = ROOT / "eval" / "answers"
LABEL = re.compile(r"\babstract\s+[ab]\b", re.I)
HABIT = re.compile(r"\b(this paper|the authors|abstract)\b", re.I)


def questions(name: str) -> list[str]:
    lines = (ANSWERS / name).read_text().splitlines()
    return [json.loads(x)["question"] for x in lines if x.strip()]


def count(pattern: re.Pattern, name: str) -> int:
    return sum(bool(pattern.search(q)) for q in questions(name))


def addendum() -> str:
    text = (ROOT / "DESIGN.md").read_text()
    return text.split("**Addendum, 2026-12-13", 1)[1].split("\n## ", 1)[0]


def test_the_multihop_label_split_is_140_and_110():
    import hashlib

    digest = hashlib.sha256((ANSWERS / "questions_multihop.jsonl").read_bytes()).hexdigest()
    assert f"(sha256 `{digest}`, as committed in session 1)" in addendum()
    assert count(LABEL, "questions_multihop.jsonl") == 140
    assert len(questions("questions_multihop.jsonl")) == 250
    a = addendum()
    assert "140 of the 250" in a and "110 do not" in a
    assert r"`\babstract\s+[ab]\b`" in a


def test_the_phrasing_counts_in_the_addendum():
    assert count(HABIT, "questions_single_new.jsonl") == 23
    assert count(HABIT, "questions_out_of_corpus.jsonl") == 2
    assert count(HABIT, "questions.jsonl") == 7
    a = addendum()
    assert "23 of the 400" in a and "2 of the 150" in a and "7 of the existing 200" in a
    assert r"`\b(this paper|the authors|abstract)\b`" in a


RESULTS = ROOT / "results"


def after_session_2() -> str:
    text = (ROOT / "DESIGN.md").read_text()
    return text.split("**Addendum, 2026-12-13, after session 2", 1)[1].split("\n## ", 1)[0]


def records(name: str) -> list[dict]:
    payload = json.loads((RESULTS / f"{name}.json").read_text())
    return [r for rs in payload["answers"].values() for r in rs]


def test_every_v2_question_was_rewritten_and_v1_read_the_frozen_top5():
    import gzip

    v2 = records("answer_v2_1000_v2_single") + records("answer_v2_1000_v2_rest")
    assert len(v2) == 1000
    assert all(1 <= len(r["queries"]) <= 2 for r in v2)
    assert not any(r["question"] in r["queries"] for r in v2)
    assert not any(h["query"] == r["question"] for r in v2 for h in r["query_hits"])
    with gzip.open(ANSWERS / "inputs_answer_v2.json.gz") as f:
        frozen = json.load(f)
    want = {
        row["question"]: [p["doc_id"] for p in row["passages"]]
        for rows in frozen["sets"].values()
        for row in rows
    }
    v1 = records("answer_v2_1000_v1")
    own = [(r, h) for r in v1 for h in r["query_hits"] if h["query"] == r["question"]]
    assert len(v1) == 1000 and len(own) == 1000
    assert all(h["ids"] == want[r["question"]] and h["k"] == 5 for r, h in own)
    a = after_session_2()
    assert "In all 1,000 v2 records" in a and "1 or 2 sub-queries" in a
    assert "v1's 1,000 searches for the question" in a


def test_the_ablation_is_declared_outside_the_claims():
    a = after_session_2()
    assert "`results/answer_v2_1000_v2_noplan_single.json`" in a
    assert "`max_hops = 1`" in a and "existing 200 questions only" in a
    assert "It is an ablation only." in a
    assert "does not enter the headline's pass/fail" in a
    prediction = json.loads((RESULTS / "answer_v2_1000_prediction.json").read_text())
    assert len(prediction["claims"]) == 12 and "twelve claims" in a
