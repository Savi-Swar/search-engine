"""bench/freshness_explore.py: its pieces, one small run end to end over HTTP,
and the numbers DESIGN.md's freshness plan quotes, rebuilt from the committed
exploration files."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from search_engine import analyze
from search_engine.bench import freshness_explore as fx

ROOT = Path(__file__).resolve().parents[1]


def test_a_token_is_one_term_and_unique() -> None:
    toks = [fx.token(a, s) for a in range(3) for s in (0, 7, 123456)]
    assert len(set(toks)) == len(toks)
    for t in toks:
        assert analyze(t) == [t]
    assert analyze(f"Some abstract text. {fx.token(1, 42)}")[-1] == fx.token(1, 42)


def test_arms_parse_and_refuse_unknown_policies() -> None:
    arms = fx.parse_arms("a:each:none:0,b:interval:merge8", 50.0)
    assert [(a.name, a.policy, a.merge, a.search_rate) for a in arms] == [
        ("a", "each", "none", 0.0),
        ("b", "interval", "merge8", 50.0),
    ]
    with pytest.raises(ValueError):
        fx.parse_arms("c:sometimes:none", 1.0)
    with pytest.raises(ValueError):
        fx.parse_arms("c:each:always", 1.0)


def test_windows_and_bins() -> None:
    assert fx.overlaps(1.0, 2.0, [(1.5, 3.0)])
    assert not fx.overlaps(1.0, 2.0, [(2.0, 3.0)])
    done = [[0.0, 1.0, 1.01, 200], [0.0, 12.0, 12.1, 200], [0.0, 13.0, 13.2, 200]]
    states = [{"t": 1.0, "segments": 2}, {"t": 11.0, "segments": 5}, {"t": 15.0, "segments": 4}]
    bins = fx.by_bins(done, states, 20.0)
    assert [b["segments_max"] for b in bins] == [2, 5]
    assert bins[0]["ms"]["n"] == 1 and bins[1]["ms"]["n"] == 2
    assert bins[1]["ms"]["max"] == pytest.approx(200.0)


def write_docs(path: Path, n: int) -> None:
    rng = random.Random(3)
    words = [f"w{i}" for i in range(400)] + ["graph", "neural", "search", "index", "query"]
    with path.open("w") as f:
        for i in range(n):
            text = " ".join(rng.choice(words) for _ in range(30))
            f.write(
                json.dumps({"_id": f"d{i}", "title": f"title {i} {words[i % 5]}", "text": text})
            )
            f.write("\n")


def test_a_small_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 500)
    r = fx.main(
        [
            "run",
            "--docs",
            str(docs),
            "--base",
            "300",
            "--preload",
            "50",
            "--seconds",
            "3",
            "--write-rate",
            "10",
            "--search-rate",
            "10",
            "--refresh-interval",
            "0.25",
            "--drain",
            "15",
            "--queries",
            "50",
            "--warm",
            "5",
            "--arms",
            "idle:each:none:0,interval:interval:merge8",
            "--work-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--out",
            "fresh_test_explore",
        ]
    )
    assert r is not None and r["phase"] == "done" and r["kind"] == "exploration, not scored"
    idle, interval = r["arms"]
    for a in (idle, interval):
        assert a["docs"] == 30 and a["docs_seen"] == 30, a["errors"]
        assert a["errors"] == {}
        assert a["visible_s"]["over_60s"] == 0
        assert len(a["raw"]["docs"]) == 30
    # each write refreshed in its own request: one refresh (and segment) per write
    assert idle["events"]["refreshes"] == 30 and idle["events"]["merges"] == 0
    assert idle["search_ms"]["n_scheduled"] == 0
    # the crawler's rule: a merge once more than 8 segments sit on the base
    assert interval["events"]["merges"] >= 1
    assert all(m["segments_before"] > fx.MAX_SEGMENTS for m in interval["events"]["merge_list"])
    assert interval["search_ms"]["n_ok"] > 0
    saved = json.loads((tmp_path / "results" / "fresh_test_explore.json").read_text())
    assert saved["phase"] == "done"
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())


def test_out_must_name_an_exploration() -> None:
    with pytest.raises(SystemExit):
        fx.main(["run", "--out", "freshness"])
