import json
import random
from collections import Counter
from pathlib import Path

import pytest

from search_engine import Autocomplete
from search_engine.bench.autocomplete_demo import (
    Openings,
    entries_read,
    largest_range,
    over_rounds,
    sample_titles,
    summarise,
    time_one,
)
from search_engine.bench.query_understanding import time_prefixes


def lines(n: int, empty_every: int = 0) -> list[str]:
    def title(i: int) -> str:
        return "" if empty_every and i % empty_every == 0 else f"t{i}"

    return [json.dumps({"_id": str(i), "title": title(i)}) for i in range(n)]


def test_sample_is_seeded_distinct_and_skips_empty_titles():
    a, read = sample_titles(lines(500, empty_every=5), 50, random.Random(1))
    b, _ = sample_titles(lines(500, empty_every=5), 50, random.Random(1))
    c, _ = sample_titles(lines(500, empty_every=5), 50, random.Random(2))
    assert read == 500
    assert a == b and a != c
    assert len(a) == 50 and len(set(a)) == 50
    assert not any(int(t[1:]) % 5 == 0 for t in a)


def test_sample_returns_everything_when_the_file_is_small():
    got, read = sample_titles(lines(7), 50, random.Random(0))
    assert read == 7 and got == [f"t{i}" for i in range(7)]


def test_sample_is_close_to_uniform():
    # 100 titles, 10 kept, 3,000 draws: each title is kept about 300 times.
    counts: Counter[str] = Counter()
    rng = random.Random(7)
    for _ in range(3000):
        counts.update(sample_titles(lines(100), 10, rng)[0])
    assert len(counts) == 100
    assert min(counts.values()) > 220 and max(counts.values()) < 380


def test_time_prefixes_reports_every_length_and_is_seeded():
    ac = Autocomplete(precomputed_k=10)
    titles = ["attention is all you need", "deep residual learning", "adam"]
    for t in titles:
        ac.add(t, 1)
    ac.build()
    a = time_prefixes(ac, titles, 40, random.Random(5))
    b = time_prefixes(ac, titles, 40, random.Random(5))
    assert list(a) == [f"prefix_len_{n}" for n in range(1, 9)]
    for key in a:
        assert a[key]["queries"] == b[key]["queries"] <= 40
        assert a[key]["mean_results"] == b[key]["mean_results"]
        assert a[key]["latency_ms"]["n"] == a[key]["queries"]
    # "adam" is too short for a prefix of 5 or more, so some draws are skipped.
    assert a["prefix_len_8"]["queries"] < 40


class Recording:
    """An autocomplete table that remembers what it was asked."""

    def __init__(self, ac: Autocomplete) -> None:
        self.ac = ac
        self.asked: list[str] = []
        self.block_max: list[bool] = []

    def complete(self, prefix: str, k: int = 10, block_max: bool = True):
        self.asked.append(prefix)
        self.block_max.append(block_max)
        return self.ac.complete(prefix, k, block_max)


def table(titles: list[str]) -> Autocomplete:
    ac = Autocomplete(precomputed_k=10)
    for t in titles:
        ac.add(t, 1)
    ac.build()
    return ac


TITLES = [
    "  Attention Is All You Need",
    "deep residual learning",
    "Adam: a method",
    "on the origin",
]


def test_at_start_every_string_is_the_start_of_a_title_and_has_a_completion():
    rec = Recording(table(TITLES))
    out = time_prefixes(rec, TITLES, 60, random.Random(5), at_start=True)
    entries = [t.strip().lower() for t in TITLES]
    assert rec.asked and all(any(e.startswith(p) for e in entries) for p in rec.asked)
    assert {len(p) for p in rec.asked} == set(range(1, 9))
    for n in range(1, 9):
        assert out[f"prefix_len_{n}"]["queries"] == 60  # no title is shorter than 8
        assert out[f"prefix_len_{n}"]["mean_results"] >= 1


def test_by_default_the_strings_come_from_anywhere_in_a_title():
    rec = Recording(table(TITLES))
    out = time_prefixes(rec, TITLES, 60, random.Random(5))
    entries = [t.strip().lower() for t in TITLES]
    inside = [p for p in rec.asked if not any(e.startswith(p) for e in entries)]
    assert len(inside) > len(rec.asked) / 2  # most are not the start of any title
    assert out["prefix_len_8"]["mean_results"] < 1  # and many match nothing


def test_scan_reads_whole_ranges_from_three_characters_on_and_changes_no_answer():
    plain, scanned = Recording(table(TITLES)), Recording(table(TITLES))
    a = time_prefixes(plain, TITLES, 60, random.Random(5), at_start=True)
    b = time_prefixes(scanned, TITLES, 60, random.Random(5), at_start=True, scan=True)
    assert plain.asked == scanned.asked  # the same strings in both modes
    assert all(plain.block_max)
    assert [m for p, m in zip(scanned.asked, scanned.block_max, strict=True) if len(p) < 3]
    assert all(m == (len(p) < 3) for p, m in zip(scanned.asked, scanned.block_max, strict=True))
    for key in a:
        assert a[key]["mean_results"] == b[key]["mean_results"]


def test_openings_count_titles_as_the_table_normalises_them():
    op = Openings((3, 4))
    for t in ["On the origin", "  on the edge ", "ON a ring", "one", "of", "onE"]:
        op.add(t)
    assert op.counts[3] == {"on ": 3, "one": 2}
    assert op.counts[4] == {"on t": 2, "on a": 1}


def test_entries_read_needs_the_scan_to_read_the_range_and_block_maxima_less():
    titles = [f"the {i:04d}" for i in range(3000)]
    ac = table(titles)
    got = entries_read(ac, "the", 3000)
    assert got["scan"] == 3000 and 0 < got["block_max"] < 3000

    class Broken:
        """A table whose block_max switch does nothing: both ways scan."""

        last_entries_read = 0

        def complete(self, prefix: str, k: int = 10, block_max: bool = True) -> list:
            found = ac.complete(prefix, k, False)
            self.last_entries_read = ac.last_entries_read
            return found

    with pytest.raises(SystemExit, match="entries read"):
        entries_read(Broken(), "the", 3000)
    with pytest.raises(SystemExit, match="range 2999"):
        entries_read(ac, "the", 2999)  # a scan that read more than the range


def test_largest_range_reads_sizes_from_the_table_and_proves_the_winner():
    titles = [f"on the {i}" for i in range(6)] + [f"a new {i}" for i in range(4)] + ["zeta"]
    op = Openings((3,))
    for t in titles:
        op.add(t)
    got = largest_range(table(titles), op.counts[3], candidates=2)
    assert (got["prefix"], got["range_entries"]) == ("on ", 6)
    assert [c["prefix"] for c in got["candidates"]] == ["on ", "a n"]
    assert got["most_titles_of_an_opening_not_looked_up"] == 1
    assert got["proved_largest"] is True


def test_largest_range_does_not_claim_a_proof_it_does_not_have():
    # "dup" opens 5 titles but they are one entry; "abc" opens 4 distinct ones.
    # Looking up only the most common opening finds a range of 1, which does
    # not rule out the opening with 4 titles that was not looked up.
    titles = ["dup title"] * 5 + [f"abc {i}" for i in range(4)]
    op = Openings((3,))
    for t in titles:
        op.add(t)
    ac = table(titles)
    one = largest_range(ac, op.counts[3], candidates=1)
    assert (one["prefix"], one["range_entries"]) == ("dup", 1)
    assert one["most_titles_of_an_opening_not_looked_up"] == 4
    assert one["proved_largest"] is False
    two = largest_range(ac, op.counts[3], candidates=2)
    assert (two["prefix"], two["range_entries"], two["proved_largest"]) == ("abc", 4, True)


def test_time_one_times_the_prefix_it_is_given():
    rec = Recording(table(TITLES))
    lat = time_one(rec, "on ", 25)
    assert rec.asked == ["on "] * 25 and all(rec.block_max)
    time_one(rec, "on ", 3, block_max=False)
    assert rec.block_max[25:] == [False] * 3
    assert lat["n"] == 25 and 0 < lat["p50"] <= lat["p99"] <= lat["max"]


def test_over_rounds_takes_the_median_and_the_range_of_each_percentile():
    def r(p99: float) -> dict:
        return {"p50": p99 / 4, "p90": p99 / 2, "p99": p99, "max": p99 * 2, "n": 10}

    got = over_rounds([r(0.9), r(0.1), r(0.5), r(0.3), r(0.7)])
    assert got["latency_ms"] == {"p50": 0.125, "p90": 0.25, "p99": 0.5, "max": 1.0}
    assert got["across_rounds"]["p99"] == {"min": 0.1, "max": 0.9}
    assert got["across_rounds"]["p50"] == {"min": 0.025, "max": 0.225}
    assert got["per_round"]["p99"] == [0.9, 0.1, 0.5, 0.3, 0.7]


def test_summarise_keeps_the_counts_and_summarises_the_latencies():
    def round_(p99: float) -> dict:
        lat = {"p50": p99 / 4, "p90": p99 / 2, "p99": p99, "max": p99 * 2, "n": 7}
        return {"prefix_len_3": {"queries": 7, "mean_results": 2.5, "latency_ms": lat}}

    got = summarise([round_(0.2), round_(0.6), round_(0.4)])
    assert list(got) == ["prefix_len_3"]
    assert (got["prefix_len_3"]["queries"], got["prefix_len_3"]["mean_results"]) == (7, 2.5)
    assert got["prefix_len_3"]["latency_ms"]["p99"] == 0.4
    assert got["prefix_len_3"]["across_rounds"]["max"] == {"min": 0.4, "max": 1.2}


def test_main_alternates_the_arms_and_records_the_machine_at_both_ends(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """The whole bench on a small table: arms take turns, the machine is read
    before and after the timing, and a change of power source is flagged."""
    import sys

    from search_engine.bench import autocomplete_demo, util

    titles = [f"the {i:04d} paper" for i in range(3000)] + [f"on the {i}" for i in range(600)]
    ac = table(titles)
    ac.save(str(tmp_path / "autocomplete.bin"))
    with (tmp_path / "docs.jsonl").open("w") as f:
        for i, t in enumerate(titles):
            f.write(json.dumps({"_id": str(i), "title": t}) + "\n")
    states = iter(
        [
            {"power_source": "AC Power", "at": "before"},
            {"power_source": "Battery Power", "at": "after"},
        ]
    )
    monkeypatch.setattr(util, "machine", lambda: next(states))
    saved = {}

    def save(name: str, payload: dict) -> Path:
        saved[name] = payload
        return tmp_path / f"{name}.json"

    monkeypatch.setattr(util, "save", save)
    busy = iter([0.4, 2.0, 0.7])
    monkeypatch.setattr(util, "cpu_busy", lambda: next(busy))
    argv = ["autocomplete_demo", "--dir", str(tmp_path), "--titles", "200", "--prefixes", "5"]
    argv += ["--reps", "2", "--rounds", "3", "--name", "t"]
    monkeypatch.setattr(sys, "argv", argv)
    autocomplete_demo.main()
    got = saved["t"]
    assert got["arm_order"] == ["block maxima first", "scan first", "block maxima first"]
    assert (got["machine"]["at"], got["machine_after"]["at"]) == ("before", "after")
    assert got["power_source_changed"] is True
    assert got["cpu_busy_before_each_round"] == [0.4, 2.0, 0.7]
    worst = got["worst_case"]["prefix_len_3"]
    assert worst["prefix"] == "the" and worst["range_entries"] == 3000
    assert worst["entries_read"]["scan"] == 3000 > worst["entries_read"]["block_max"]
    assert len(worst["per_round"]["p99"]) == len(worst["scan"]["per_round"]["p99"]) == 3
    assert len(got["title_prefixes"]["prefix_len_3"]["per_round"]["p50"]) == 3
