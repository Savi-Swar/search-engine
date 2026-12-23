"""The server's own refresh timer and background merges (SE_REFRESH_INTERVAL,
SE_MERGE_POLICY): fixed delay with no catch-up, stopped at shutdown before the
live index closes, reported in /health, off by default."""

from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import serve
from search_engine.live import LiveIndex, LiveIndexClosed, RefreshTimer


class FakeLive:
    """Records refresh calls; each takes the next of ``durations`` on the
    fake clock (None: it fails)."""

    def __init__(self, clock: list[float], durations: list[float | None]) -> None:
        self.clock, self.durations = clock, list(durations)
        self.events: list[tuple[str, float]] = []
        self.directory = Path(".")

    def refresh(self) -> float:
        self.events.append(("refresh", self.clock[0]))
        took = self.durations.pop(0) if self.durations else 0.0
        if took is None:
            raise OSError("store unreachable")
        self.clock[0] += took
        return took


def test_the_timer_waits_one_interval_after_each_refresh_returns_and_never_catches_up():
    clock = [0.0]
    # the second refresh takes 3.5 intervals, the third fails
    live = FakeLive(clock, [0.1, 3.5, None, 0.2, 0.0])
    waits: list[tuple[float, float]] = []
    done = threading.Event()

    def wait(timeout: float) -> bool:
        waits.append((clock[0], timeout))
        clock[0] += timeout
        if len(waits) > 5:
            done.set()
            return True  # stopped
        return False

    timer = RefreshTimer(live, 1.0, wait=wait).start()  # type: ignore[arg-type]
    assert done.wait(10)
    timer.stop()
    assert not timer.running
    # wait, refresh, wait, refresh, ...: never two refreshes without a full
    # interval between the end of one and the start of the next
    assert [t for _, t in waits] == [1.0] * 6
    starts = [at for _, at in live.events]
    assert starts == [1.0, 2.1, 6.6, 7.6, 8.8]
    ends = [0.0] + [at for at, _ in waits[1:]]
    for start, end in zip(starts, ends, strict=False):
        assert start - end == pytest.approx(1.0)
    assert timer.refreshes == 4 and timer.errors == 1 and "unreachable" in timer.last_error


def test_a_slow_refresh_is_not_followed_by_make_up_refreshes(tmp_path: Path):
    """In real time: refreshes that take five intervals each still start one
    interval after the previous one returned."""
    li = LiveIndex.open(tmp_path)
    spans: list[tuple[float, float]] = []
    real = li.refresh

    def slow() -> float:
        t0 = time.monotonic()
        time.sleep(0.1)
        out = real()
        spans.append((t0, time.monotonic()))
        return out

    li.refresh = slow  # type: ignore[method-assign]
    timer = RefreshTimer(li, 0.02).start()
    deadline = time.monotonic() + 10
    while len(spans) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    timer.stop()
    assert len(spans) >= 4
    for (_, end), (start, _) in itertools.pairwise(spans):
        assert start - end >= 0.02 - 1e-3
    li.close()


def test_the_timer_ends_when_the_index_is_closed(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha")
    timer = RefreshTimer(li, 0.01).start()
    deadline = time.monotonic() + 10
    while li.pending and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [d for d, _ in li.search("alpha")] == ["a"]  # refreshed by the timer
    li.close()
    deadline = time.monotonic() + 10
    if li._lock_file is not None:  # a directory store refuses writes after close
        while timer.running and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not timer.running
    timer.stop()
    with pytest.raises(ValueError):
        RefreshTimer(li, 0.0)


class Recorder(RefreshTimer):
    """Records each timer the server makes, and whether its live index was
    still open when the timer was stopped."""

    made: list[Recorder] = []

    def __init__(self, live: LiveIndex, interval_s: float) -> None:
        super().__init__(live, interval_s)
        self.open_at_stop: bool | None = None
        Recorder.made.append(self)

    def stop(self, timeout: float | None = 10.0) -> None:
        self.open_at_stop = not self.live._closing.is_set()
        super().stop(timeout)


def wait_for(cond, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_the_server_refreshes_on_its_own_and_stops_the_timer_before_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    Recorder.made = []
    monkeypatch.setattr(serve, "RefreshTimer", Recorder)
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.setenv("SE_REFRESH_INTERVAL", "0.05")
    with TestClient(serve.create_app()) as client:
        live = client.get("/health").json()["live"]
        assert live["refresh_interval_s"] == 0.05 and live["merge_policy"] is None
        r = client.post("/index", json={"docs": [{"_id": "x", "text": "zebra stripes"}]})
        assert r.status_code == 200 and r.json()["refreshed"] is False

        def found() -> bool:
            hits = client.get("/search", params={"q": "zebra"}).json()["hits"]
            return [h["doc_id"] for h in hits] == ["x"]

        wait_for(found)  # nobody asked for a refresh
        # the timer counts a refresh after it returns, so the count can trail
        # the search by a moment: wait for it rather than read it once
        wait_for(lambda: client.get("/health").json()["live"]["refreshes"] >= 1)
    (timer,) = Recorder.made
    assert timer.open_at_stop is True and not timer.running
    with LiveIndex.open(tmp_path) as again:  # handed back at shutdown
        assert again.contains("x")


def test_tiered_merges_run_in_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.setenv("SE_MERGE_POLICY", "tiered")
    with TestClient(serve.create_app()) as client:
        for i in range(25):  # one segment per request: 25 refreshes
            doc = {"_id": f"d{i}", "text": f"alpha doc{i}"}
            assert client.post("/index", json={"docs": [doc], "refresh": True}).status_code == 200

        def merged() -> bool:
            live = client.get("/health").json()["live"]
            return live["merges"] >= 1 and live["segments"] < 25

        wait_for(merged)
        live = client.get("/health").json()["live"]
        assert live["merge_policy"] == "tiered" and live["refresh_interval_s"] is None
        assert live["merge_errors"] == 0
        hits = client.get("/search", params={"q": "alpha", "k": 100}).json()["hits"]
        assert len(hits) == 25
    with LiveIndex.open(tmp_path) as again:
        assert again.num_docs == 25 and len(again.segments) < 25


def test_both_are_off_by_default_and_health_keeps_its_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.delenv("SE_REFRESH_INTERVAL", raising=False)
    monkeypatch.delenv("SE_MERGE_POLICY", raising=False)
    with TestClient(serve.create_app()) as client:
        live = client.get("/health").json()["live"]
        assert live["refresh_interval_s"] is None and live["merge_policy"] is None
        client.post("/index", json={"docs": [{"_id": "x", "text": "zebra"}]})
        time.sleep(0.2)
        assert client.get("/search", params={"q": "zebra"}).json()["hits"] == []
    monkeypatch.delenv("SE_LIVE_INDEX")
    static = TestClient(serve.create_app(serve.Engine())).get("/health").json()
    assert "live" not in static  # se-shard answers with the same keys


@pytest.mark.parametrize(
    "name,value",
    [
        ("SE_REFRESH_INTERVAL", "soon"),
        ("SE_REFRESH_INTERVAL", "-1"),
        ("SE_REFRESH_INTERVAL", "nan"),
        ("SE_REFRESH_INTERVAL", "inf"),
        ("SE_REFRESH_INTERVAL", "0.001"),  # under the 0.01 s floor
        ("SE_MERGE_POLICY", "log"),
    ],
)
@pytest.mark.parametrize("with_live", [True, False])
def test_a_bad_setting_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str, with_live: bool
):
    if with_live:
        monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    else:
        monkeypatch.delenv("SE_LIVE_INDEX", raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name), TestClient(serve.create_app()):
        pass
    LiveIndex.open(tmp_path).close()  # the failed start let the directory go


@pytest.mark.parametrize("value,want", [("0", 0.0), ("", 0.0), ("0.01", 0.01), ("2.5", 2.5)])
def test_good_refresh_intervals(monkeypatch: pytest.MonkeyPatch, value: str, want: float):
    monkeypatch.setenv("SE_REFRESH_INTERVAL", value)
    monkeypatch.setenv("SE_MERGE_POLICY", "none")
    assert serve.live_config() == (want, None)


@pytest.mark.parametrize("kind", ["dir", "rkv"])
def test_upkeep_stops_when_the_start_fails_after_it_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
):
    """The timer and the merger start before the crawler; if the crawler
    then fails to start, both are stopped. On rkv nothing else would end the
    timer: a closed index still refreshes there."""
    from fake_rkv import FakeRkv

    node = FakeRkv() if kind == "rkv" else None
    try:
        if node is not None:
            monkeypatch.setenv("SEARCH_STORE", f"rkv://{node.addr}")
        else:
            monkeypatch.setenv("SEARCH_STORE", "dir")
        Recorder.made = []
        monkeypatch.setattr(serve, "RefreshTimer", Recorder)
        made_live: list[LiveIndex] = []
        real_start = serve.start_live_upkeep

        def recording_start(e, interval_s, policy):
            made_live.append(e.live)
            real_start(e, interval_s, policy)

        def broken(e, interval_s, source=None):
            raise OSError("no network")

        monkeypatch.setattr(serve, "start_live_upkeep", recording_start)
        monkeypatch.setattr(serve, "start_crawler", broken)
        monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
        monkeypatch.setenv("SE_CRAWL_INTERVAL", "300")
        monkeypatch.setenv("SE_REFRESH_INTERVAL", "0.05")
        monkeypatch.setenv("SE_MERGE_POLICY", "tiered")
        with pytest.raises(OSError, match="no network"), TestClient(serve.create_app()):
            pass
        (timer,) = Recorder.made
        (li,) = made_live
        assert timer._stop.is_set() and timer.open_at_stop is True
        wait_for(lambda: not timer.running)
        assert li._merger is None and li.merge_policy is None
    finally:
        if node is not None:
            node.close()


def test_health_stops_saying_tiered_once_merging_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.setenv("SE_MERGE_POLICY", "tiered")
    monkeypatch.delenv("SE_REFRESH_INTERVAL", raising=False)
    made: list[LiveIndex] = []
    real = LiveIndex.start_merging

    def start(self, policy):
        made.append(self)
        real(self, policy)

    monkeypatch.setattr(LiveIndex, "start_merging", start)
    with TestClient(serve.create_app()) as client:
        assert client.get("/health").json()["live"]["merge_policy"] == "tiered"
        made[0].stop_merging()
        assert client.get("/health").json()["live"]["merge_policy"] is None


def test_a_timer_refresh_after_close_ends_quietly(tmp_path: Path):
    class Closed:
        directory = tmp_path

        def refresh(self) -> float:
            raise LiveIndexClosed("closed")

    calls: list[float] = []

    def wait(t: float) -> bool:
        calls.append(t)
        return len(calls) > 3

    timer = RefreshTimer(Closed(), 0.5, wait=wait).start()  # type: ignore[arg-type]
    timer._thread.join(10)  # type: ignore[union-attr]
    assert calls == [0.5] and timer.errors == 0
