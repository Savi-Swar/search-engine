import random
from pathlib import Path

from search_engine.clicks import ClickLog, team_draft


def test_team_draft_alternates_and_dedups():
    rng = random.Random(0)
    a = ["x", "y", "z", "w"]
    b = ["y", "q", "x", "r"]
    docs, teams = team_draft(a, b, 4, rng)
    assert len(docs) == 4 and len(set(docs)) == 4 and len(teams) == 4
    assert teams.count("a") == 2 and teams.count("b") == 2
    # each team's picks appear in that team's own order
    for team, ranking in (("a", a), ("b", b)):
        picks = [d for d, t in zip(docs, teams, strict=True) if t == team]
        assert picks == sorted(picks, key=ranking.index)
    # short rankings: stop when both are exhausted, no duplicates
    docs, teams = team_draft(["x"], ["x", "y"], 5, rng)
    assert docs == ["x", "y"] or docs == ["x", "y"]
    assert len(teams) == 2


def test_click_log_evaluation(tmp_path: Path):
    log = ClickLog(tmp_path / "clicks.jsonl")
    q1 = log.log_impression("q one", "bm25", "hybrid", ["d1", "d2", "d3"], ["a", "b", "a"])
    q2 = log.log_impression("q two", "bm25", "hybrid", ["d4", "d5"], ["b", "a"])
    q3 = log.log_impression("q three", "bm25", "hybrid", ["d6", "d7"], ["a", "b"])
    log.log_click(q1, "d1", 1)  # a
    log.log_click(q1, "d3", 3)  # a
    log.log_click(q1, "d2", 2)  # b  -> a wins 2-1
    log.log_click(q2, "d4", 1)  # b wins
    log.log_click(q3, "d6", 1)
    log.log_click(q3, "d7", 2)  # tie
    log.log_click("unknown", "d9")  # ignored
    r = log.evaluate()
    assert (r.queries, r.decided, r.wins_a, r.wins_b, r.ties, r.clicks) == (3, 2, 1, 1, 1, 6)
    assert r.win_rate_a == 0.5 and r.ci95_low == 0.0 and r.ci95_high == 1.0
    assert log.evaluate("bm25", "other").queries == 0
    assert ClickLog(tmp_path / "missing.jsonl").evaluate().win_rate_a is None
