import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from search_engine import InvertedIndex
from search_engine.crawl import Crawler, ReplaySource, parse_atom
from search_engine.live import LiveIndex

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_bytes()


def _wait_for[T](read: Callable[[], T], done: Callable[[T], bool], cap_s: float = 60.0) -> T:
    """Poll ``read`` until ``done`` holds; the cap only stops a hung test.

    The background crawler runs on its own thread, so how soon it lands depends
    on machine load (and timer coalescing under ``taskpolicy -b``); a short
    wall-clock deadline fails on a busy machine without anything being wrong.
    """
    end = time.monotonic() + cap_s
    value = read()
    while not done(value) and time.monotonic() < end:
        time.sleep(0.02)
        value = read()
    return value


def test_parse_atom() -> None:
    papers = parse_atom(FEED)
    assert [p.id for p in papers] == ["2412.00001", "2412.00002"]  # error entry skipped
    p = papers[0]
    assert p.version == 2 and p.title == "Sparse Retrieval with Learned Term Weights"
    assert p.abstract == "We train a sparse retriever that expands queries and documents."
    assert p.categories == ("cs.IR", "cs.CL") and p.updated == "2024-12-02T10:00:00Z"


def _base(tmp_path: Path) -> Path:
    ix = InvertedIndex()
    ix.add("old1", "classical information retrieval with tf idf weighting")
    ix.add("2412.00002", "an outdated abstract about molecules")
    ix.build()
    path = tmp_path / "base.idx"
    ix.save(str(path))
    return path


def test_crawler_adds_new_and_revised_papers_on_top_of_a_base(tmp_path: Path) -> None:
    papers = parse_atom(FEED)
    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    assert live.num_docs == 2
    docs: dict = {}
    c = Crawler(live, ReplaySource([papers, papers]), docs=docs, state=tmp_path / "seen.json")
    st = c.poll()
    assert (st.fetched, st.new, st.revised) == (2, 1, 1)  # 00002 replaces the base copy
    assert st.refresh_s > 0 and st.visible_at >= st.started_at
    assert live.num_docs == 3
    assert live.search("learned term weights sparse", 1)[0][0] == "2412.00001"
    assert live.search("message passing molecular graphs", 1)[0][0] == "2412.00002"
    assert live.search("outdated abstract", 5) == []  # the base copy is tombstoned
    assert docs["2412.00001"]["title"].startswith("Sparse Retrieval")
    # the same feed again adds nothing
    st2 = c.poll()
    assert (st2.new, st2.revised, st2.refresh_s) == (0, 0, 0.0)
    # state survives a restart: a new crawler over the same live index skips them
    again = Crawler(live, ReplaySource([papers]), state=tmp_path / "seen.json")
    assert again.poll().new_ids == []
    # a newer version of a seen paper is a revision
    newer = [replace(papers[0], version=3, updated="2024-12-03T00:00:00Z", abstract="v3 text")]
    st3 = Crawler(live, ReplaySource([newer]), state=tmp_path / "seen.json").poll()
    assert (st3.new, st3.revised) == (0, 1) and live.num_docs == 3


def test_base_deletes_survive_reopen_and_merge_keeps_base(tmp_path: Path) -> None:
    base = _base(tmp_path)
    live = LiveIndex.open(tmp_path / "live", base=base)
    assert live.delete("old1") and not live.contains("old1")
    live.add("new1", "brand new paper on retrieval")
    live.refresh()
    live.close()
    reopened = LiveIndex.open(tmp_path / "live", base=base)
    assert not reopened.contains("old1") and reopened.contains("new1")
    assert reopened.num_docs == 2
    reopened.add("new2", "another new paper")
    reopened.merge()
    assert reopened.segments[0] is reopened.base and len(reopened.segments) == 2
    assert {d for d, _ in reopened.search("paper", 10)} == {"new1", "new2"}
    assert reopened.contains("2412.00002")  # base documents untouched by the merge
    assert base.exists()


def test_background_poller_stops(tmp_path: Path) -> None:
    from search_engine.crawl import run_in_background

    live = LiveIndex.open(tmp_path / "live")
    errors: list[Exception] = []

    class Boom:
        def latest(self, n: int):
            raise RuntimeError("network down")

    c = Crawler(live, Boom())
    stop = run_in_background(c, 0.01, errors.append)
    _wait_for(lambda: len(errors), bool)
    stop.set()
    assert errors and isinstance(errors[0], RuntimeError)


def test_serve_crawler_makes_new_papers_searchable(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from search_engine.serve import Engine, create_app, start_crawler

    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    engine = Engine(lexical=live, docs={})
    before = set(threading.enumerate())
    start_crawler(engine, 0.01, source=ReplaySource([parse_atom(FEED)]))
    try:
        client = TestClient(create_app(engine))
        # wait on the event itself: the first poll that adds papers, or an error
        status = _wait_for(
            lambda: client.get("/health").json()["crawler"],
            lambda st: st["added"] > 0 or st["errors"] > 0,
        )
        assert status["added"] == 2 and status["errors"] == 0
        assert status["last_fetch_to_visible_s"] >= 0
        hit = client.get("/search", params={"q": "learned term weights"}).json()["hits"][0]
        assert hit["doc_id"] == "2412.00001" and hit["title"].startswith("Sparse Retrieval")
    finally:
        # Stop the poller and close the index: the app was given its engine, so
        # its lifespan does not, and a 10 ms poller left running rewrote this
        # test's manifest about 17,000 times through the rest of the suite.
        assert engine.crawler_stop is not None
        engine.crawler_stop.set()
        for th in set(threading.enumerate()) - before:
            if th.name == "crawler":
                th.join(10)
                assert not th.is_alive()
        live.close()


def test_crawler_merges_small_segments(tmp_path: Path) -> None:
    papers = parse_atom(FEED)
    feeds = [[replace(papers[0], id=f"2412.1{i:04d}", updated=str(i))] for i in range(5)]
    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    c = Crawler(live, ReplaySource(feeds), max_segments=2)
    for _ in feeds:
        c.poll()
    crawled = [s for s in live.segments if s is not live.base]
    assert len(crawled) <= 2 and live.num_docs == 2 + 5


# --- rate limits, backoff and the persisted schedule ------------------------


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class Scripted:
    """A source that raises or returns, one outcome per call."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)

    def latest(self, n: int):
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def test_parse_retry_after() -> None:
    from search_engine.crawl import parse_retry_after

    assert parse_retry_after("120") == 120.0
    assert parse_retry_after(None) is None and parse_retry_after("") is None
    assert parse_retry_after("soon") is None
    now = 1_765_000_000.0  # 2025-12-06T05:46:40Z
    assert parse_retry_after("Sat, 06 Dec 2025 05:56:40 GMT", now=now) == 600.0
    assert parse_retry_after("Sat, 06 Dec 2025 05:36:40 GMT", now=now) == 0.0


def test_arxiv_source_raises_rate_limited_with_retry_after(monkeypatch) -> None:
    import httpx
    import pytest

    from search_engine.crawl import ArxivSource, RateLimited

    def fake_get(url, **kw):
        return httpx.Response(429, text="Rate exceeded.", headers={"Retry-After": "90"})

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(RateLimited) as e:
        ArxivSource(min_interval_s=0).latest(5)
    assert e.value.status == 429 and e.value.retry_after_s == 90.0
    assert "HTTP 429" in str(e.value) and "Rate exceeded." in str(e.value)

    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(503, text=""))
    with pytest.raises(RateLimited) as e:
        ArxivSource(min_interval_s=0).latest(5)
    assert e.value.status == 503 and e.value.retry_after_s is None


def test_backoff_doubles_on_refusals_honours_retry_after_and_resets(tmp_path: Path) -> None:
    from search_engine.crawl import Poller, RateLimited

    live = LiveIndex.open(tmp_path / "live")
    errors: list[Exception] = []
    src = Scripted(
        [
            RateLimited(429, None),
            RateLimited(429, None),
            RateLimited(429, 5000.0),  # longer than the cap: honoured
            RateLimited(429, None),
            RateLimited(429, None),
            [],  # a successful empty poll
            RuntimeError("network down"),
            RateLimited(429, None),
        ]
    )
    clock = Clock()
    p = Poller(Crawler(live, src), 300.0, errors.append, max_backoff_s=3600.0, clock=clock)
    delays = [p.step() for _ in range(8)]
    assert delays == [600.0, 1200.0, 5000.0, 3600.0, 3600.0, 300.0, 300.0, 600.0]
    assert len(errors) == 7
    assert p.last_error == "RateLimited: HTTP 429"
    assert p.status()["backoff_s"] == 600.0
    assert p.status()["last_ok_at"] == clock.t
    assert p.status()["next_poll_at"] == clock.t + 600.0


def test_errors_are_logged(tmp_path: Path, caplog) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    p = Poller(Crawler(live, Scripted([RuntimeError("network down")])), 300.0)
    with caplog.at_level("WARNING", logger="search_engine.crawl"):
        p.step()
    assert "RuntimeError: network down" in caplog.text and "next poll in 300 s" in caplog.text
    assert p.status()["last_error"] == "RuntimeError: network down"
    assert p.status()["backoff_s"] == 0.0  # not a rate limit


def test_a_restart_waits_out_the_saved_delay(tmp_path: Path) -> None:
    from search_engine.crawl import Poller, RateLimited

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "live" / "crawl_schedule.json"
    clock = Clock()
    p = Poller(
        Crawler(live, Scripted([RateLimited(429, None)])), 300.0, schedule=sched, clock=clock
    )
    assert p.initial_wait() == 0.0  # no schedule yet: poll now
    assert p.step() == 600.0
    clock.t += 100.0
    again = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched, clock=clock)
    assert again.initial_wait() == 500.0
    assert again.refusals == 1  # the next refusal keeps doubling
    clock.t += 1000.0
    assert again.initial_wait() == 0.0
    clock.t -= 10_000.0  # a clock that went back never waits past the delay
    assert again.initial_wait() == 600.0
    sched.write_text("{not json")
    assert Poller(Crawler(live, Scripted([])), 300.0, schedule=sched).initial_wait() == 0.0


def test_a_successful_poll_also_delays_the_next_start(tmp_path: Path) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "s.json"
    clock = Clock()
    Poller(Crawler(live, Scripted([[]])), 300.0, schedule=sched, clock=clock).step()
    clock.t += 30.0
    p = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched, clock=clock)
    assert p.initial_wait() == 270.0 and p.status()["last_ok_at"] == clock.t - 30.0


def test_health_reports_the_last_error_and_backoff(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from search_engine.crawl import RateLimited
    from search_engine.serve import Engine, create_app, start_crawler

    class Refusing:
        def latest(self, n: int):
            raise RateLimited(429, None, "Rate exceeded.")

    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    engine = Engine(lexical=live, docs={})
    start_crawler(engine, 0.01, source=Refusing())
    client = TestClient(create_app(engine))
    status = _wait_for(lambda: client.get("/health").json()["crawler"], lambda st: st["errors"] > 0)
    engine.crawler_stop.set()
    assert status["last_error"] == "RateLimited: HTTP 429: Rate exceeded."
    assert status["last_error_at"] is not None and status["last_ok_at"] is None
    assert status["backoff_s"] > 0 and status["next_poll_at"] is not None
    assert (tmp_path / "live" / "crawl_schedule.json").exists()


def test_a_failure_is_reported_only_after_the_schedule_is_saved(tmp_path: Path) -> None:
    """What an error observer sees at the moment it is told: the backoff, the
    next poll time and the schedule file are already there. (The server counts
    errors in ``on_error``; ``/health`` once showed the count before the rest.)"""
    import json

    from search_engine.crawl import Poller, RateLimited

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "s.json"
    clock = Clock()
    seen: list[dict] = []

    def on_error(exc: Exception) -> None:
        saved = json.loads(sched.read_text()) if sched.exists() else None
        seen.append({"saved": saved, **p.status()})

    source = Scripted([RateLimited(429, None, "Rate exceeded."), OSError("boom")])
    p = Poller(Crawler(live, source), 300.0, on_error, schedule=sched, clock=clock)
    assert p.step() == 600.0
    assert seen[0]["saved"] == {
        "next_poll_at": clock.t + 600.0,
        "delay_s": 600.0,
        "refusals": 1,
        "last_ok_at": None,
    }
    assert seen[0]["backoff_s"] == 600.0 and seen[0]["next_poll_at"] == clock.t + 600.0
    assert seen[0]["last_error"] == "RateLimited: HTTP 429: Rate exceeded."
    assert seen[0]["last_error_at"] == clock.t
    clock.t += 5.0
    assert p.step() == 300.0  # any other error waits one interval
    assert seen[1]["saved"]["next_poll_at"] == clock.t + 300.0
    assert seen[1]["last_error"] == "OSError: boom" and len(seen) == 2


def test_a_long_run_of_refusals_stays_at_the_cap(tmp_path: Path) -> None:
    from search_engine.crawl import Poller, RateLimited

    live = LiveIndex.open(tmp_path / "live")
    p = Poller(Crawler(live, Scripted([RateLimited(429, None)])), 300.0)
    p.refusals = 5000
    assert p.step() == 3600.0


def test_start_waits_for_the_saved_schedule(tmp_path: Path) -> None:
    import json

    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "s.json"
    sched.write_text(json.dumps({"next_poll_at": time.time() + 60, "delay_s": 60, "refusals": 1}))
    calls: list[int] = []

    class Counting:
        def latest(self, n: int):
            calls.append(n)
            return []

    stop = Poller(Crawler(live, Counting()), 0.01, schedule=sched).start()
    time.sleep(0.5)
    stop.set()
    assert calls == []
    # Without a saved schedule it polls at once.
    stop = Poller(Crawler(live, Counting()), 0.01).start()
    _wait_for(lambda: len(calls), bool)
    stop.set()
    assert calls


def test_a_failed_save_is_logged_and_polling_goes_on(tmp_path: Path, caplog) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    calls: list[int] = []

    class Counting:
        def latest(self, n: int):
            calls.append(n)
            return []

    sched = tmp_path / "missing" / "s.json"  # the directory does not exist
    p = Poller(Crawler(live, Counting()), 0.01, schedule=sched)
    with caplog.at_level("WARNING", logger="search_engine.crawl"):
        assert p.step() == 0.01
    assert "cannot save schedule" in caplog.text
    stop = p.start()
    _wait_for(lambda: len(calls), lambda n: n >= 4)
    stop.set()
    assert len(calls) >= 4


def test_an_unexpected_error_in_a_step_never_ends_the_thread(tmp_path: Path) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    p = Poller(Crawler(live, Scripted([])), 0.01)
    n = [0]

    def flaky() -> float:
        n[0] += 1
        if n[0] < 3:
            raise RuntimeError("bug")
        return 0.01

    p.step = flaky  # type: ignore[method-assign]
    stop = p.start()
    _wait_for(lambda: n[0], lambda k: k >= 5)
    stop.set()
    assert n[0] >= 5


@pytest.mark.parametrize(
    "content",
    [
        "null",
        "[]",
        "{}",
        '"a string"',
        "{not json",
        '{"next_poll_at": "soon"}',
        '{"next_poll_at": 1e999}',
        '{"next_poll_at": 1, "delay_s": NaN}',
        '{"next_poll_at": 1, "last_ok_at": []}',
    ],
)
def test_any_unreadable_schedule_means_poll_now(tmp_path: Path, content: str) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "s.json"
    sched.write_text(content)
    p = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched)
    assert p.initial_wait() == 0.0 and p.refusals == 0 and p.last_ok_at is None


def test_an_unreadable_schedule_file_means_poll_now(tmp_path: Path) -> None:
    from search_engine.crawl import Poller

    live = LiveIndex.open(tmp_path / "live")
    sched = tmp_path / "dir_not_file"
    sched.mkdir()  # reading a directory raises an OSError
    p = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched)
    assert p.initial_wait() == 0.0


def test_retry_after_and_the_saved_delay_are_bounded(tmp_path: Path) -> None:
    from search_engine.crawl import Poller, RateLimited

    live = LiveIndex.open(tmp_path / "live")
    clock = Clock()
    sched = tmp_path / "s.json"
    p = Poller(
        Crawler(live, Scripted([RateLimited(429, 999_999_999.0)])),
        300.0,
        schedule=sched,
        max_backoff_s=3600.0,
        max_retry_after_s=86400.0,
        clock=clock,
    )
    assert p.step() == 86400.0  # a 31-year Retry-After is cut to a day
    again = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched, clock=clock)
    assert again.initial_wait() == 86400.0
    import json

    sched.write_text(json.dumps({"next_poll_at": clock.t + 1e300, "delay_s": 1e300}))
    far = Poller(Crawler(live, Scripted([])), 300.0, schedule=sched, clock=clock)
    assert far.delay_s == 86400.0 and far.initial_wait() == 86400.0


def test_after_an_unexpected_error_the_loop_waits_the_interval(tmp_path: Path, monkeypatch) -> None:
    """The wait is what keeps the crawler polite: a bug that raised out of
    step() must not turn into polling arXiv as fast as the 3 s floor allows."""
    import threading

    from search_engine import crawl
    from search_engine.crawl import Poller

    waits: list[float] = []

    class RecordingEvent(threading.Event):
        def wait(self, timeout=None):
            if timeout is not None:
                waits.append(timeout)
            return super().wait(timeout)

    monkeypatch.setattr(crawl.threading, "Event", RecordingEvent)
    live = LiveIndex.open(tmp_path / "live")
    p = Poller(Crawler(live, Scripted([])), 0.37)

    def broken() -> float:
        raise RuntimeError("bug after the poll")

    p.step = broken  # type: ignore[method-assign]
    stop = p.start()
    _wait_for(lambda: len(waits), lambda n: n >= 2)
    stop.set()
    assert waits[0] == 0.0  # no saved schedule: the first poll is now
    assert waits[1] == 0.37  # then the interval, not 0
