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

When arXiv answers 429 or 503, ``ArxivSource`` raises :class:`RateLimited` with
the ``Retry-After`` it sent, and :class:`Poller` waits at least that long and
doubles its delay on each refusal in a row (capped at ``max_backoff_s``, an
hour by default). The poller writes when it may poll next to a small state
file, so a restart of the server waits out the delay instead of polling at
once. Each failure is logged and kept for ``/health``.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, MutableMapping
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol

API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
USER_AGENT = "search-engine-crawler/0.1 (research prototype; polite polling)"

log = logging.getLogger(__name__)


class RateLimited(Exception):
    """The source refused the request for now (HTTP 429 or 503).

    ``retry_after_s`` is the wait the server asked for, or None."""

    def __init__(self, status: int, retry_after_s: float | None, detail: str = "") -> None:
        self.status = status
        self.retry_after_s = retry_after_s
        wait = f", retry after {retry_after_s:.0f} s" if retry_after_s is not None else ""
        super().__init__(f"HTTP {status}{wait}{': ' + detail if detail else ''}")


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Seconds to wait from a ``Retry-After`` header: delay-seconds or an
    HTTP date. None when absent or unreadable; never negative."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, IndexError):
        return None
    return max(0.0, when - (time.time() if now is None else now))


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
        if r.status_code in (429, 503):
            raise RateLimited(
                r.status_code, parse_retry_after(r.headers.get("Retry-After")), r.text[:100].strip()
            )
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
    across restarts when ``state`` is a path. After a poll, more than
    ``max_segments`` crawled segments trigger a full ``merge`` unless the live
    index has a merge policy of its own, which then decides."""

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
        # then. The base, if any, is never rewritten. A live index with a
        # merge policy (LiveIndex.start_merging) merges on its own after the
        # refresh above, so the crawler leaves it to the policy: a full merge
        # here would rewrite everything crawled, the cost the policy avoids.
        crawled = [s for s in self.live.segments if s is not getattr(self.live, "base", None)]
        own_policy = getattr(self.live, "merge_policy", None) is not None
        if not own_policy and len(crawled) > self.max_segments:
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


class Poller:
    """Runs ``crawler.poll`` every ``interval_s`` seconds, backing off when the
    source refuses.

    After a :class:`RateLimited` refusal the next poll waits
    ``max(min(retry_after, max_retry_after_s), min(max_backoff_s, interval_s * 2**n))``
    for the n-th refusal in a row; any other error waits ``interval_s``; a
    successful poll resets the backoff. ``schedule`` (a JSON path) keeps when
    the next poll is due across restarts, so the first poll after a start
    waits out what is left of the delay (never more than that delay, and never
    more than ``max(max_backoff_s, max_retry_after_s)``). A schedule that
    cannot be read means poll now; one that cannot be written is logged, and
    polling goes on. No error ends the polling thread."""

    def __init__(
        self,
        crawler: Crawler,
        interval_s: float,
        on_error: Callable[[Exception], None] = lambda e: None,
        schedule: str | Path | None = None,
        max_backoff_s: float = 3600.0,
        max_retry_after_s: float = 86400.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.crawler = crawler
        self.interval_s = interval_s
        self.on_error = on_error
        self.schedule = Path(schedule) if schedule else None
        self.max_backoff_s = max_backoff_s
        self.max_retry_after_s = max_retry_after_s
        self.max_wait_s = max(max_backoff_s, max_retry_after_s)
        self.clock = clock
        self.refusals = 0  # rate-limit refusals in a row
        self.last_ok_at: float | None = None
        self.last_error: str | None = None
        self.last_error_at: float | None = None
        self.next_poll_at: float | None = None
        self.delay_s = 0.0
        if self.schedule:
            self._load()

    def _load(self) -> None:
        assert self.schedule is not None
        try:
            if not self.schedule.exists():
                return
            saved = json.loads(self.schedule.read_text())
            if not isinstance(saved, dict):
                raise TypeError(f"not an object: {type(saved).__name__}")
            next_poll_at = float(saved["next_poll_at"])
            delay_s = float(saved.get("delay_s", self.interval_s))
            refusals = int(saved.get("refusals", 0))
            last_ok_at = saved.get("last_ok_at")
            last_ok_at = None if last_ok_at is None else float(last_ok_at)
            if not (math.isfinite(next_poll_at) and math.isfinite(delay_s)):
                raise ValueError("not finite")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            log.warning("crawler: unreadable schedule %s (%s); polling now", self.schedule, exc)
            return
        self.next_poll_at = next_poll_at
        self.delay_s = min(max(0.0, delay_s), self.max_wait_s)
        self.refusals = max(0, refusals)
        self.last_ok_at = last_ok_at

    def initial_wait(self) -> float:
        """Seconds before the first poll: what is left of the saved delay."""
        if self.next_poll_at is None:
            return 0.0
        return min(max(0.0, self.next_poll_at - self.clock()), self.delay_s, self.max_wait_s)

    def step(self) -> float:
        """One poll; returns the seconds to wait before the next.

        A failure is reported (``on_error``) only after the new schedule is
        set and saved, so whoever hears of it, such as the server's error
        count behind ``/health``, already sees the backoff, the next poll time
        and the schedule file."""
        failure: Exception | None = None
        try:
            self.crawler.poll()
        except RateLimited as exc:
            self.refusals += 1
            backoff = min(self.max_backoff_s, self.interval_s * 2 ** min(self.refusals, 40))
            delay = max(min(exc.retry_after_s or 0.0, self.max_retry_after_s), backoff)
            failure = exc
        except Exception as exc:
            delay = self.interval_s
            failure = exc
        else:
            self.refusals = 0
            self.last_ok_at = self.clock()
            delay = self.interval_s
        if failure is not None:
            self.last_error = f"{type(failure).__name__}: {failure}"[:300]
            self.last_error_at = self.clock()
        self.delay_s = delay
        self.next_poll_at = self.clock() + delay
        self._save()
        if failure is not None:
            log.warning("crawler: poll failed (%s); next poll in %.0f s", self.last_error, delay)
            self.on_error(failure)
        return delay

    def _save(self) -> None:
        if not self.schedule:
            return
        state = {
            "next_poll_at": self.next_poll_at,
            "delay_s": self.delay_s,
            "refusals": self.refusals,
            "last_ok_at": self.last_ok_at,
        }
        try:
            tmp = self.schedule.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(self.schedule)
        except OSError as exc:
            log.warning(
                "crawler: cannot save schedule %s (%s); polling goes on", self.schedule, exc
            )

    def status(self) -> dict[str, Any]:
        return {
            "last_ok_at": self.last_ok_at,
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
            "next_poll_at": self.next_poll_at,
            "backoff_s": self.delay_s if self.refusals else 0.0,
        }

    def start(self) -> threading.Event:
        """Poll on a daemon thread until the returned event is set."""
        stop = threading.Event()

        def loop() -> None:
            if stop.wait(self.initial_wait()):
                return
            while not stop.is_set():
                try:
                    delay = self.step()
                except Exception:  # never let the thread die; step() reports its own errors
                    log.exception("crawler: unexpected error; next poll in %.0f s", self.interval_s)
                    delay = self.interval_s
                stop.wait(delay)

        threading.Thread(target=loop, name="crawler", daemon=True).start()
        return stop


def run_in_background(
    crawler: Crawler,
    interval_s: float,
    on_error: Callable[[Exception], None] = lambda e: None,
) -> threading.Event:
    """Poll every ``interval_s`` seconds on a daemon thread until the returned
    event is set. Errors (network, feed) are reported and the loop continues;
    see :class:`Poller` for the backoff."""
    return Poller(crawler, interval_s, on_error).start()


def stats_json(s: PollStats) -> dict[str, Any]:
    d = asdict(s)
    d["fetch_to_visible_s"] = s.fetch_to_visible_s
    return d
