"""Freshness: how long from fetching new arXiv papers to finding them in search.

    uv run python -m search_engine.bench.freshness --base data/demo/bm25.idx --polls 10

Opens a live index on top of a prebuilt base index in a temporary directory,
then polls the arXiv API ``--polls`` times, ``--interval`` seconds apart (the
API asks for at least 3 s between requests). After each poll, every paper it
added is searched for by its title, and the poll counts as visible only if
each one is in the top 10. The first poll brings in a full page; later polls
bring in only what changed on arXiv in between, often nothing, since arXiv
announces once a day. So the run also replays the first page in batches of
``--batch`` papers to measure refresh cost for a realistic batch size against
the same base.

Reported per poll and per replayed batch: fetch time, refresh time, the
fetch-to-searchable wall time, and the fraction of added papers found by
title. Writes ``results/freshness.json``.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from search_engine.bench.util import machine, percentiles, save
from search_engine.crawl import ArxivSource, Crawler, Paper, ReplaySource, stats_json
from search_engine.live import LiveIndex


def found_by_title(live: LiveIndex, papers: dict[str, Paper], ids: list[str], k: int = 10) -> int:
    n = 0
    for i in ids:
        hits = live.search(papers[i].title, k)
        n += any(d == i for d, _ in hits)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="prebuilt InvertedIndex")
    ap.add_argument("--polls", type=int, default=10)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--page", type=int, default=200)
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()

    info = machine()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        live = LiveIndex.open(Path(tmp) / "live", base=args.base)
        open_s = time.perf_counter() - t0
        base_docs = live.num_docs
        source = ArxivSource()
        crawler = Crawler(live, source, page=args.page)
        seen_papers: dict[str, Paper] = {}
        polls = []
        first_page: list[Paper] = []
        for i in range(args.polls):
            if i:
                time.sleep(args.interval)
            t_fetch = time.time()
            f0 = time.perf_counter()
            papers = source.latest(args.page)
            fetch_s = time.perf_counter() - f0
            if not first_page:
                first_page = papers
            seen_papers.update({p.id: p for p in papers})
            # Hand the already-fetched page to the crawler so the measured
            # fetch is this request, not a second one.
            crawler.source = ReplaySource([papers])
            st = crawler.poll()
            st.started_at, st.fetch_s = t_fetch, fetch_s  # include the real request
            row = stats_json(st)
            row["found_by_title"] = found_by_title(live, seen_papers, st.new_ids)
            row.pop("new_ids")
            polls.append(row)
            print(
                f"poll {i + 1}: fetched {st.fetched}, added {st.new + st.revised}, "
                f"refresh {st.refresh_s * 1e3:.0f} ms, found {row['found_by_title']}"
            )

        # Replay the first page in small batches into a fresh live index on the
        # same base: per-batch refresh cost at a realistic batch size.
        replay = LiveIndex.open(Path(tmp) / "replay", base=args.base)
        batches = [first_page[j : j + args.batch] for j in range(0, len(first_page), args.batch)]
        rc = Crawler(replay, ReplaySource(batches), page=args.batch)
        batch_rows = []
        for _ in batches:
            st = rc.poll()
            row = stats_json(st)
            row["found_by_title"] = found_by_title(replay, seen_papers, st.new_ids)
            row.pop("new_ids")
            batch_rows.append(row)
        live_search = [
            (lambda q: (time.perf_counter(), live.search(q, 10), time.perf_counter()))(p.title)
            for p in list(seen_papers.values())[:200]
        ]
        search_ms = [(b - a) * 1e3 for a, _, b in live_search]

    added = [p for p in polls if p["new"] + p["revised"]]
    payload = {
        "machine": info,
        "base": str(args.base),
        "base_docs": base_docs,
        "open_s": open_s,
        "source": "arXiv API, cat:cs.*, sorted by lastUpdatedDate",
        "page": args.page,
        "interval_s": args.interval,
        "polls": polls,
        "polls_with_new_papers": len(added),
        "batch": args.batch,
        "replay_batches": batch_rows,
        "refresh_s_per_batch": percentiles([r["refresh_s"] for r in batch_rows]),
        "fetch_to_visible_s_per_poll": percentiles([p["fetch_to_visible_s"] for p in added])
        if added
        else None,
        "found_by_title_fraction": (
            sum(r["found_by_title"] for r in batch_rows)
            / max(1, sum(r["new"] + r["revised"] for r in batch_rows))
        ),
        "search_ms_with_live_segments": percentiles(search_ms),
    }
    print(f"wrote {save('freshness', payload)}")


if __name__ == "__main__":
    main()
