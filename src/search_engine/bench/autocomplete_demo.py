"""Autocomplete latency on the demo corpus (2M arXiv titles), not on 100k.

    uv run python -m search_engine.bench.autocomplete_demo --dir data/demo

``query_understanding`` measures the table over the titles of 100,000
abstracts. A prefix of three or more characters is answered by a range scan,
and the range grows with the corpus, so this repeats the measurement on the
table the public demo serves: ``<dir>/autocomplete.bin`` as ``build_demo``
wrote it, loaded with ``Autocomplete.load`` the way the server loads it.

Prefixes are cut the same way (``query_understanding.time_prefixes``) from a
seeded reservoir sample of ``--titles`` titles read from ``<dir>/docs.jsonl``.
The whole measurement runs ``--rounds`` times over the same prefixes; the
spread of each percentile across rounds is the noise floor, and the round with
the median p99 for the three-character prefixes is the one reported in full.
In-process Rust latency, single thread, no HTTP. Writes
``results/autocomplete_demo.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path


def sample_titles(lines: Iterable[str], k: int, rng: random.Random) -> tuple[list[str], int]:
    """A uniform sample of ``k`` non-empty titles from JSONL ``lines``
    (reservoir sampling, one pass), and how many lines were read. With ``k``
    titles or fewer, all of them in file order."""
    kept: list[str] = []
    seen = 0
    read = 0
    for line in lines:
        read += 1
        title = json.loads(line).get("title", "")
        if not title.strip():
            continue
        if len(kept) < k:
            kept.append(title)
        elif (slot := rng.randrange(seen + 1)) < k:
            kept[slot] = title
        seen += 1
    return kept, read


def spread(rounds: list[dict[str, dict]], key: str) -> dict[str, dict[str, float]]:
    """Lowest and highest value of each percentile of ``key`` across rounds."""
    out = {}
    for q in ("p50", "p90", "p99"):
        values = [r[key]["latency_ms"][q] for r in rounds]
        out[q] = {"min": min(values), "max": max(values)}
    return out


def median_round(rounds: list[dict[str, dict]], key: str = "prefix_len_3") -> int:
    """Index of the round whose p99 for ``key`` is the median one."""
    order = sorted(range(len(rounds)), key=lambda i: rounds[i][key]["latency_ms"]["p99"])
    return order[len(order) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/demo"))
    ap.add_argument("--titles", type=int, default=20_000)
    ap.add_argument("--prefixes", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--name", default="autocomplete_demo")
    args = ap.parse_args()

    from search_engine import Autocomplete
    from search_engine.bench.query_understanding import time_prefixes
    from search_engine.bench.util import machine, save

    info = machine()  # load averages before any work of our own
    table = args.dir / "autocomplete.bin"
    t0 = time.perf_counter()
    ac = Autocomplete.load(str(table))
    load_s = time.perf_counter() - t0

    with (args.dir / "docs.jsonl").open() as f:
        titles, docs = sample_titles(f, args.titles, random.Random(args.seed))
    print(f"{len(ac):,} entries loaded in {load_s:.2f}s; {len(titles):,} of {docs:,} titles")

    rounds = []
    loads = []
    for _ in range(args.rounds):
        loads.append(os.getloadavg()[0])
        # The same seed each round: the same prefixes, so rounds differ only
        # in what else the machine was doing.
        rounds.append(time_prefixes(ac, titles, args.prefixes, random.Random(args.seed + 1)))
    pick = median_round(rounds)
    keys = list(rounds[0])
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
        "reported_round": pick,
        "reported_round_is": "the round with the median p99 at prefix length 3",
        **rounds[pick],
        "across_rounds": {k: spread(rounds, k) for k in keys},
    }
    path = save(args.name, payload)
    for k in keys:
        v = rounds[pick][k]
        lo, hi = payload["across_rounds"][k]["p99"].values()
        print(
            f"  {k}: p50 {v['latency_ms']['p50']:.4f} ms, p99 {v['latency_ms']['p99']:.4f} ms "
            f"(p99 across rounds {lo:.4f} to {hi:.4f}), mean results {v['mean_results']:.1f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
