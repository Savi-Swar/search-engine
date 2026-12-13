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
