"""Incremental crawl of new arXiv CS papers into a live index.

The arXiv API (``export.arxiv.org/api/query``) returns an Atom feed; sorted by
``lastUpdatedDate`` it lists the newest submissions and revisions first. Each
poll fetches the newest page, keeps the entries whose ``(id, updated)`` pair
has not been seen, adds them to a :class:`~search_engine.live.LiveIndex`
(a revision replaces the older version under the same id) and refreshes, so
they are searchable as soon as the poll returns. ``Crawler.poll`` reports the
fetch and refresh time of each batch; ``bench/freshness.py`` turns that into
the fetch-to-searchable latency the roadmap's "updates visible within 60 s"
target is about.

arXiv's API terms ask for no more than one request every three seconds and a
descriptive User-Agent; ``ArxivSource`` enforces the first. arXiv announces new
papers once a day, so a poll interval of minutes loses nothing; the 60 s target
is about this pipeline, not about arXiv's cadence.
"""

from __future__ import annotations

import json
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, MutableMapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
USER_AGENT = "search-engine-crawler/0.1 (research prototype; polite polling)"


@dataclass(frozen=True)
class Paper:
    id: str  # "2412.01234", version stripped
    version: int
    title: str
    abstract: str
    updated: str  # ISO timestamp from the feed
    published: str
    categories: tuple[str, ...]


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


def parse_atom(xml: str | bytes) -> list[Paper]:
    """Papers in an arXiv API Atom feed, in feed order."""
    root = ET.fromstring(xml)
    out = []
    for e in root.findall(f"{ATOM}entry"):
        raw_id = _clean(e.findtext(f"{ATOM}id"))  # http://arxiv.org/abs/2412.01234v2
        if "/abs/" not in raw_id:
            continue  # the API reports errors as an entry without an abs link
        tail = raw_id.split("/abs/", 1)[1]
        base, _, v = tail.rpartition("v")
        if not base or not v.isdigit():
            base, v = tail, "1"
        cats = tuple(c.get("term", "") for c in e.findall(f"{ATOM}category"))
        out.append(
            Paper(
                id=base,
                version=int(v),
                title=_clean(e.findtext(f"{ATOM}title")),
                abstract=_clean(e.findtext(f"{ATOM}summary")),
                updated=_clean(e.findtext(f"{ATOM}updated")),
                published=_clean(e.findtext(f"{ATOM}published")),
                categories=cats,
            )
        )
    return out


class Source(Protocol):
    def latest(self, n: int) -> list[Paper]: ...


class ArxivSource:
    """The live arXiv API, newest CS submissions and revisions first."""

    def __init__(
        self,
        query: str = "cat:cs.*",
        min_interval_s: float = 3.0,
        timeout_s: float = 30.0,
    ) -> None:
        self.query = query
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self._last = 0.0

    def latest(self, n: int) -> list[Paper]:
        import httpx

        wait = self._last + self.min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        params = {
            "search_query": self.query,
            "sortBy": "lastUpdatedDate",
            "sortOrder": "descending",
            "start": 0,
            "max_results": n,
        }
        r = httpx.get(
            API,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=self.timeout_s,
            follow_redirects=True,
        )
        self._last = time.monotonic()
        r.raise_for_status()
        return parse_atom(r.content)


class ReplaySource:
    """A fixed sequence of feeds, one per call; for tests and offline runs."""

    def __init__(self, batches: list[list[Paper]]) -> None:
        self.batches = list(batches)

    def latest(self, n: int) -> list[Paper]:
        return self.batches.pop(0)[:n] if self.batches else []


@dataclass
class PollStats:
    fetched: int
    new: int
    revised: int
    fetch_s: float
    refresh_s: float
    started_at: float  # wall clock (time.time) when the fetch started
    visible_at: float  # wall clock when the refresh returned
    new_ids: list[str]

    @property
    def fetch_to_visible_s(self) -> float:
        return self.visible_at - self.started_at


class Crawler:
    """Feeds new papers from ``source`` into ``live`` (and their titles and
    abstracts into ``docs`` for snippets). ``seen`` persists ``id -> updated``
    across restarts when ``state`` is a path."""

    def __init__(
        self,
        live: Any,
        source: Source,
        docs: MutableMapping[str, dict[str, str]] | None = None,
        state: str | Path | None = None,
        page: int = 100,
        max_segments: int = 8,
    ) -> None:
        self.live = live
        self.max_segments = max_segments
        self.source = source
        self.docs = docs if docs is not None else {}
        self.state = Path(state) if state else None
        self.page = page
        self.seen: dict[str, str] = {}
        if self.state and self.state.exists():
            self.seen = json.loads(self.state.read_text())
        self.history: list[PollStats] = []

    def poll(self) -> PollStats:
        started = time.time()
        t0 = time.perf_counter()
        papers = self.source.latest(self.page)
        fetch_s = time.perf_counter() - t0
        new_ids, revised = [], 0
        for p in papers:
            if self.seen.get(p.id) == p.updated:
                continue
            if p.id in self.seen or self.live.contains(p.id):
                revised += 1
            self.live.add(p.id, f"{p.title} {p.abstract}")
            self.docs[p.id] = {"title": p.title, "text": p.abstract}
            self.seen[p.id] = p.updated
            new_ids.append(p.id)
        if new_ids and hasattr(self.live, "record_docs"):
            # Titles and abstracts for the server to show after a restart.
            self.live.record_docs({i: self.docs[i] for i in new_ids})
        refresh_s = self.live.refresh() if new_ids else 0.0
        # Each poll with new papers adds a small segment and every search fans
        # out over all of them, so fold the crawled segments into one now and
        # then. The base, if any, is never rewritten.
        crawled = [s for s in self.live.segments if s is not getattr(self.live, "base", None)]
        if len(crawled) > self.max_segments:
            self.live.merge()
        stats = PollStats(
            fetched=len(papers),
            new=len(new_ids) - revised,
            revised=revised,
            fetch_s=fetch_s,
            refresh_s=refresh_s,
            started_at=started,
            visible_at=time.time(),
            new_ids=new_ids,
        )
        if self.state and new_ids:
            tmp = self.state.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.seen))
            tmp.replace(self.state)
        self.history.append(stats)
        return stats


def run_in_background(
    crawler: Crawler,
    interval_s: float,
    on_error: Callable[[Exception], None] = lambda e: None,
) -> threading.Event:
    """Poll every ``interval_s`` seconds on a daemon thread until the returned
    event is set. Errors (network, feed) are reported and the loop continues."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            try:
                crawler.poll()
            except Exception as exc:
                on_error(exc)
            stop.wait(interval_s)

    threading.Thread(target=loop, name="crawler", daemon=True).start()
    return stop


def stats_json(s: PollStats) -> dict[str, Any]:
    d = asdict(s)
    d["fetch_to_visible_s"] = s.fetch_to_visible_s
    return d
