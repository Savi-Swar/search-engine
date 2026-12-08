import json
import random
from collections import Counter

from search_engine import Autocomplete
from search_engine.bench.autocomplete_demo import median_round, sample_titles, spread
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


def test_spread_and_median_round():
    def r(p99: float) -> dict:
        return {"prefix_len_3": {"latency_ms": {"p50": p99 / 4, "p90": p99 / 2, "p99": p99}}}

    rounds = [r(0.9), r(0.1), r(0.5), r(0.3), r(0.7)]
    assert median_round(rounds) == 2
    assert spread(rounds, "prefix_len_3")["p99"] == {"min": 0.1, "max": 0.9}
    assert spread(rounds, "prefix_len_3")["p50"] == {"min": 0.025, "max": 0.225}
