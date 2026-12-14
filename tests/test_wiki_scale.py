"""bench/wiki_scale: the DPR Wikipedia run, on a made-up passage file."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest
from test_dpr import write_tsv

from search_engine.bench import wiki_scale
from search_engine.bench.wiki_scale import accuracy, first_answer_ranks, texts_of


def passages(n: int = 900) -> list[tuple[str, str, str]]:
    """(id, text, title): every passage mentions its number; a few hold an answer."""
    rows = []
    for i in range(1, n + 1):
        text = f"passage number{i} filler words here about topic{i % 7}"
        if i == 400:
            text += " the capital of Freedonia is Fredville , founded in 1901"
        if i in (10, 650):
            text += " the river Zub runs through Zubtown"
        rows.append((str(i), text, f"Title{i % 50}"))
    return rows


QUESTIONS = (
    "what is the capital of freedonia\t['Fredville']\n"
    "which river runs through zubtown\t['the Nile', 'river Zub']\n"
    "who wrote number77\t['nobody at all']\n"
)


def test_first_answer_ranks_and_accuracy() -> None:
    texts = {"a": "Paris is in France.", "b": "Lyon is in France", "c": "nothing"}
    hits = [["c", "b", "a"], ["c"], [], ["a", "c"]]
    answers = [["Paris"], ["France"], ["x"], ["in france ."]]
    ranks = first_answer_ranks(hits, answers, texts)
    assert ranks == [3, 0, 0, 1]
    assert accuracy(ranks, (1, 2, 3)) == {"top1": 0.25, "top2": 0.25, "top3": 0.5}
    assert accuracy([], (20,)) == {"top20": 0.0}
    # the match is on the text given, and a hit with no text is an error
    with pytest.raises(KeyError):
        first_answer_ranks([["zz"]], [["x"]], texts)
    with pytest.raises(ValueError):
        first_answer_ranks(hits, answers[:2], texts)


def test_texts_of_returns_the_body_of_the_wanted_passages(tmp_path: Path) -> None:
    path = tmp_path / "p.tsv.gz"
    write_tsv(path, passages(30))
    got = texts_of(path, {"3", "29", "404"})
    assert set(got) == {"3", "29"} and got["3"].startswith("passage number3 ")
    assert "Title" not in got["29"]
    assert texts_of(path, {"3", "29"}, limit=10) == {"3": got["3"]}


def test_a_whole_run_on_a_made_up_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gz, qa, results = tmp_path / "p.tsv.gz", tmp_path / "q.csv", tmp_path / "results"
    write_tsv(gz, passages())
    qa.write_text(QUESTIONS, encoding="utf-8")
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.setenv("OUT", str(tmp_path / "kept"))
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(wiki_scale, "machine", lambda: {"cpu": "test"})
    argv = ["wiki_scale", "--out", "toy_wiki", "--passages", str(gz), "--questions", str(qa)]
    argv += ["--index-dir", str(tmp_path / "idx"), "--part-docs", "400", "--rounds", "2"]
    argv += ["--time-k", "10", "--drop-index", "--drop-corpus"]
    monkeypatch.setattr(sys, "argv", argv)
    wiki_scale.main()
    out = json.loads((results / "toy_wiki.json").read_text())
    assert json.loads((tmp_path / "kept" / "toy_wiki.json").read_text()) == out
    assert out["phase"] == "done" and out["part_docs"] == 400
    assert [p["docs"] for p in out["parts"]] == [400, 400, 100]
    ix = out["index"]
    assert (ix["docs"], ix["is_packed"]) == (900, True)
    assert out["merge"]["docs"] == 900 and out["build_summary"]["parts"] == 3
    assert out["loaded"] == {"is_mapped": True, "is_packed": True, "heap_bytes": 0}
    assert set(out["phases"]) == {"parts", "merge", "load", "search", "texts", "match"}
    r = out["retrieval"]
    assert (r["questions"], r["depth"]) == (3, 100)
    # question 1 is answered by passage 400 and question 2 by 10 or 650; 3 by none
    assert (r["top100"], r["top20"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert r["top1"] <= r["top5"] <= r["top20"]
    with gzip.open(results / "toy_wiki_raw.json.gz", "rt") as f:
        raw = json.load(f)
    ranks = raw["first_answer_rank"]
    assert len(ranks) == 3 and ranks[0] >= 1 and ranks[1] >= 1 and ranks[2] == 0
    assert raw["top_hit"][2] == "77"  # the title and the text are both indexed, by id
    assert out["query_time"]["k10"]["queries"] == 3 and "k100" not in out["query_time"]
    assert out["corpus"]["passages_gz_bytes"] == gz.stat().st_size
    # a file the caller passed is never deleted; the index was asked to be
    assert gz.exists() and not (tmp_path / "idx" / "toy_wiki.idx").exists()
    assert "900 passages" in capsys.readouterr().out


def test_the_title_is_searched_but_not_matched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gz, qa, results = tmp_path / "p.tsv.gz", tmp_path / "q.csv", tmp_path / "results"
    rows = [(str(i), f"body text number{i}", "Plain") for i in range(1, 40)]
    rows[4] = ("5", "body text about a town", "Quuxville")
    write_tsv(gz, rows)
    # the answer is in the title only: found by the search, not counted as an answer
    qa.write_text("where is quuxville\t['Quuxville']\n", encoding="utf-8")
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(wiki_scale, "machine", lambda: {"cpu": "test"})
    argv = ["wiki_scale", "--out", "t", "--passages", str(gz), "--questions", str(qa)]
    argv += ["--index-dir", str(tmp_path / "idx"), "--part-docs", "25", "--time-queries", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    wiki_scale.main()
    out = json.loads((results / "t.json").read_text())
    with gzip.open(results / "t_raw.json.gz", "rt") as f:
        raw = json.load(f)
    assert raw["top_hit"] == ["5"] and raw["first_answer_rank"] == [0]
    assert out["retrieval"]["top100"] == 0.0
    assert (tmp_path / "idx" / "t.idx").exists()


def test_a_question_with_fewer_hits_than_the_depth_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gz, qa, results = tmp_path / "p.tsv.gz", tmp_path / "q.csv", tmp_path / "results"
    rows = [(str(i), f"body text number{i}", "Plain") for i in range(1, 151)]
    write_tsv(gz, rows)
    # "body text" is in all 150 passages, so that question fills its 100; "number7" is in one
    qa.write_text("body text\t['nothing']\nnumber7\t['number7']\n", encoding="utf-8")
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(wiki_scale, "machine", lambda: {"cpu": "test"})
    argv = ["wiki_scale", "--out", "t", "--passages", str(gz), "--questions", str(qa)]
    argv += ["--index-dir", str(tmp_path / "idx"), "--part-docs", "60", "--time-queries", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    wiki_scale.main()
    r = json.loads((results / "t.json").read_text())["retrieval"]
    assert (r["questions"], r["depth"], r["questions_with_fewer_hits"]) == (2, 100, 1)
