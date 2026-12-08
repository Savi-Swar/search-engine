"""Autocomplete latency on the demo corpus (2M arXiv titles), not on 100k.

    uv run python -m search_engine.bench.autocomplete_demo --dir data/demo

``query_understanding`` measures the table over the titles of 100,000
abstracts. A prefix of three or more characters is answered by a range scan,
and the range grows with the corpus, so this measures the table the public
demo serves: ``<dir>/autocomplete.bin`` as ``build_demo`` wrote it, loaded with
``Autocomplete.load`` the way the server loads it. Three things are timed:

- ``title_prefixes``: the first 1 to 8 characters of titles from a seeded
  reservoir sample of ``--titles`` titles of ``<dir>/docs.jsonl``. This is
  what someone typing a title sends, and a common opening ("on the ...") is
  drawn as often as titles begin with it.
- ``substrings``: 1 to 8 characters cut at a random position of the same
  titles, the way ``query_understanding`` cuts them for the 100k table. Most
  of these are not the start of any title and match little or nothing, so
  they are here for the like-for-like comparison with that table only.
- ``worst_case``: for 3, 4 and 5 characters, the prefix with the largest range
  in the table, timed ``--reps`` times. A scan costs time in proportion to its
  range, so this is the slowest lookup of that length the table can be asked
  for, whatever the sample. The candidates are the most common openings of
  all titles in ``docs.jsonl``; their exact range sizes are read from the
  table (``complete`` with ``k`` = every entry), and ``proved_largest`` says
  that the largest of them is at least as large as the title count of the
  most common opening that was not looked up (a range is never larger than
  its title count: the table merges duplicate titles).

The whole measurement runs ``--rounds`` times over the same strings. Each
percentile reported is the median of its values over the rounds, and
``across_rounds`` has the lowest and highest: the noise floor. In-process Rust
latency, single thread, no HTTP. Writes ``results/autocomplete_demo.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

QUANTILES = ("p50", "p90", "p99", "max")
WORST_LENGTHS = (3, 4, 5)


def sample_titles(
    lines: Iterable[str],
    k: int,
    rng: random.Random,
    each: Callable[[str], None] | None = None,
) -> tuple[list[str], int]:
    """A uniform sample of ``k`` non-empty titles from JSONL ``lines``
    (reservoir sampling, one pass), and how many lines were read. With ``k``
    titles or fewer, all of them in file order. ``each`` is called with every
    non-empty title, sampled or not."""
    kept: list[str] = []
    seen = 0
    read = 0
    for line in lines:
        read += 1
        title = json.loads(line).get("title", "")
        if not title.strip():
            continue
        if each is not None:
            each(title)
        if len(kept) < k:
            kept.append(title)
        elif (slot := rng.randrange(seen + 1)) < k:
            kept[slot] = title
        seen += 1
    return kept, read


class Openings:
    """How many titles begin with each string of ``lengths`` characters, after
    the table's own normalisation of an entry (trimmed, lower-cased)."""

    def __init__(self, lengths: Iterable[int] = WORST_LENGTHS) -> None:
        self.counts: dict[int, Counter[str]] = {n: Counter() for n in lengths}

    def add(self, title: str) -> None:
        s = title.strip().lower()
        for n, counter in self.counts.items():
            if len(s) >= n:
                counter[s[:n]] += 1


def largest_range(ac: Any, counts: Counter[str], candidates: int = 10) -> dict[str, Any]:
    """The prefix with the largest range in the table among the ``candidates``
    most common title openings in ``counts``, with the evidence that no other
    prefix of that length has a larger one (see the module docstring)."""
    ranked = counts.most_common(candidates + 1)
    looked_up = [
        {"prefix": p, "titles": titles, "range_entries": len(ac.complete(p, len(ac)))}
        for p, titles in ranked[:candidates]
    ]
    best = max(looked_up, key=lambda c: c["range_entries"])
    rest = ranked[candidates][1] if len(ranked) > candidates else 0
    return {
        "prefix": best["prefix"],
        "range_entries": best["range_entries"],
        "most_titles_of_an_opening_not_looked_up": rest,
        "proved_largest": best["range_entries"] >= rest,
        "candidates": looked_up,
    }


def time_one(ac: Any, prefix: str, reps: int, k: int = 10) -> dict[str, float]:
    """Latency percentiles of ``reps`` calls of ``ac.complete(prefix, k)``."""
    from search_engine.bench.util import percentiles

    lat = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ac.complete(prefix, k)
        lat.append((time.perf_counter() - t0) * 1e3)
    return percentiles(lat)


def over_rounds(rounds: list[dict[str, float]]) -> dict[str, dict]:
    """From one latency dict per round: the median of each percentile, and its
    lowest and highest value across the rounds."""
    out: dict[str, dict] = {"latency_ms": {}, "across_rounds": {}}
    for q in QUANTILES:
        values = [r[q] for r in rounds]
        out["latency_ms"][q] = statistics.median(values)
        out["across_rounds"][q] = {"min": min(values), "max": max(values)}
    return out


def summarise(rounds: list[dict[str, dict]]) -> dict[str, dict]:
    """``time_prefixes`` results of several rounds over the same strings, as
    one entry per length: queries and mean results (the same every round) and
    the latencies ``over_rounds``."""
    out = {}
    for key, first in rounds[0].items():
        out[key] = {
            "queries": first["queries"],
            "mean_results": first["mean_results"],
            **over_rounds([r[key]["latency_ms"] for r in rounds]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/demo"))
    ap.add_argument("--titles", type=int, default=20_000)
    ap.add_argument("--prefixes", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--name", default="autocomplete_demo")
    args = ap.parse_args()

    from search_engine import Autocomplete
    from search_engine.bench.query_understanding import time_prefixes
    from search_engine.bench.util import machine, save

    table = args.dir / "autocomplete.bin"
    t0 = time.perf_counter()
    ac = Autocomplete.load(str(table))
    load_s = time.perf_counter() - t0

    openings = Openings()
    with (args.dir / "docs.jsonl").open() as f:
        titles, docs = sample_titles(f, args.titles, random.Random(args.seed), openings.add)
    print(f"{len(ac):,} entries loaded in {load_s:.2f}s; {len(titles):,} of {docs:,} titles")
    worst = {n: largest_range(ac, openings.counts[n]) for n in WORST_LENGTHS}
    del openings

    info = machine()  # load averages after the reading, right before the timing
    starts, cuts, loads = [], [], []
    worst_rounds: dict[int, list[dict[str, float]]] = {n: [] for n in WORST_LENGTHS}
    for _ in range(args.rounds):
        loads.append(os.getloadavg()[0])
        # The same seed each round: the same strings, so rounds differ only in
        # what else the machine was doing.
        rng = random.Random(args.seed + 1)
        starts.append(time_prefixes(ac, titles, args.prefixes, rng, at_start=True))
        cuts.append(time_prefixes(ac, titles, args.prefixes, random.Random(args.seed + 1)))
        for n in WORST_LENGTHS:
            worst_rounds[n].append(time_one(ac, worst[n]["prefix"], args.reps))
    payload = {
        "machine": info,
        "corpus": f"the demo's {docs:,} arXiv documents (data/demo, bench/build_demo.py)",
        "documents": docs,
        "entries": len(ac),
        "file_bytes": table.stat().st_size,
        "load_s": load_s,
        "k": 10,
        "titles_sampled": len(titles),
        "seed": args.seed,
        "rounds": args.rounds,
        "load1_before_each_round": loads,
        "reported": "each percentile is the median of its values over the rounds",
        "title_prefixes_are": "the first n characters of a sampled title (trimmed, lower-cased)",
        "title_prefixes": summarise(starts),
        "substrings_are": "n characters cut at a random position of a sampled title "
        "(as bench/query_understanding.py cuts them); most are not the start of any title",
        "substrings": summarise(cuts),
        "worst_case_is": "the prefix of n characters with the largest range in the table",
        "worst_case": {
            f"prefix_len_{n}": {**worst[n], "reps": args.reps, **over_rounds(worst_rounds[n])}
            for n in WORST_LENGTHS
        },
    }
    path = save(args.name, payload)
    for name in ("title_prefixes", "substrings"):
        for k, v in payload[name].items():
            lo, hi = v["across_rounds"]["p99"].values()
            print(
                f"  {name} {k}: p50 {v['latency_ms']['p50']:.4f} ms, "
                f"p99 {v['latency_ms']['p99']:.4f} ms (across rounds {lo:.4f} to {hi:.4f}), "
                f"mean results {v['mean_results']:.1f}"
            )
    for k, v in payload["worst_case"].items():
        lo, hi = v["across_rounds"]["max"].values()
        print(
            f"  worst case {k}: {v['prefix']!r}, {v['range_entries']:,} entries, "
            f"proved largest: {v['proved_largest']}; p50 {v['latency_ms']['p50']:.3f} ms, "
            f"max {v['latency_ms']['max']:.3f} ms (max across rounds {lo:.3f} to {hi:.3f})"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
