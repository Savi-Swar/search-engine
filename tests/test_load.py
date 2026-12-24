import asyncio
import random
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.bench.load import SHED, arrivals, load_queries, run, run_open, timeline
from search_engine.serve import Engine, create_app


def test_load_generator_reports_external_and_server_latency(beir_tiny: Path) -> None:
    ix = InvertedIndex()
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
    ix.build()
    app = create_app(Engine(lexical=ix))
    queries = load_queries(beir_tiny / "queries.jsonl")
    assert queries
    r = asyncio.run(
        run(
            "http://test",
            queries,
            "bm25",
            3,
            concurrency=2,
            seconds=0.5,
            warmup=0.1,
            transport=httpx.ASGITransport(app=app),
        )
    )
    assert r["errors"] == 0 and r["requests"] > 0 and r["qps"] > 0
    assert r["external_latency_ms"]["p50"] >= r["server_took_ms"]["p50"]


def test_the_interleaved_request_runs_the_experiment_and_logs_impressions(
    beir_tiny: Path, tmp_path: Path
) -> None:
    from search_engine.clicks import ClickLog

    ix = InvertedIndex()
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
    ix.build()
    log = tmp_path / "clicks.jsonl"
    engine = Engine(lexical=ix, clicks=ClickLog(log), interleave=["bm25", "bm25"])
    r = asyncio.run(
        run(
            "http://test",
            load_queries(beir_tiny / "queries.jsonl"),
            "bm25",
            3,
            concurrency=1,
            seconds=0.3,
            warmup=0.0,
            transport=httpx.ASGITransport(app=create_app(engine)),
            interleave="bm25,bm25",
        )
    )
    assert r["errors"] == 0 and r["requests"] > 0 and r["interleave"] == "bm25,bm25"
    # Every answered request logged one impression: the reason it must never
    # point at the public demo's click log.
    assert len(log.read_text().splitlines()) >= r["requests"]


def test_arrivals_are_seeded_and_come_at_the_rate() -> None:
    a = arrivals(200, 10, random.Random(3))
    assert a == arrivals(200, 10, random.Random(3)) and a != arrivals(200, 10, random.Random(4))
    assert a == sorted(a) and a[0] >= 0 and a[-1] < 10
    assert 1800 < len(a) < 2200  # 2,000 expected, standard deviation 45


def test_timeline_buckets_by_scheduled_second() -> None:
    records = [
        (0.1, 2.0, 200),
        (0.9, 4.0, 200),
        (1.2, 9.0, 503),
        (1.5, None, SHED),
        (2.99, 1.0, 200),
    ]
    t = timeline(records, 3)
    assert [(b["offered"], b["ok"], b["failed"]) for b in t] == [(2, 2, 0), (2, 0, 2), (1, 1, 0)]
    assert t[0]["max_ms"] == 4.0 and t[1]["p99_ms"] is None
    assert t[1]["statuses"] == {"503": 1, "shed": 1}


def app_and_queries(beir_tiny: Path):
    ix = InvertedIndex()
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
    ix.build()
    return create_app(Engine(lexical=ix)), load_queries(beir_tiny / "queries.jsonl")


def test_open_loop_answers_what_it_offers_and_fires_events(beir_tiny: Path) -> None:
    app, queries = app_and_queries(beir_tiny)
    fired = []
    r = asyncio.run(
        run_open(
            "http://test",
            queries,
            "bm25",
            3,
            rate=100,
            seconds=1.0,
            warmup=0.2,
            transport=httpx.ASGITransport(app=app),
            events=[(0.5, lambda: fired.append("mid")), (5.0, lambda: fired.append("late"))],
            with_timeline=True,
        )
    )
    assert r["failed"] == {} and r["ok"] == r["offered"] > 50
    # The share falls short of 1 by about latency / window: answers to the
    # last requests land after the window ends. On a slow shared runner the
    # 1 s window loses ~10% that way (0.899 on CI, 2026-12-08), so bound it by
    # the measured latency instead of a fixed 0.9.
    late = r["latency_ms"]["p99"] / 1000 / r["seconds"]
    assert r["sustained_share"] >= 1 - late - 0.05 and r["achieved_qps"] > 50
    assert r["latency_ms"]["p50"] >= r["server_took_ms"]["p50"]
    assert fired == ["mid", "late"]  # an event after the last arrival still runs
    assert [e["planned_s"] for e in r["events"]] == [0.5, 5.0]
    assert sum(b["offered"] for b in r["timeline"]) == r["offered"]


def test_open_loop_sheds_when_too_many_are_unanswered(beir_tiny: Path) -> None:
    app, queries = app_and_queries(beir_tiny)

    class Slow(httpx.AsyncBaseTransport):
        """Every answer takes 0.3 s, so at 100 requests/s they pile up."""

        inner = httpx.ASGITransport(app=app)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.3)
            return await self.inner.handle_async_request(request)

    r = asyncio.run(
        run_open(
            "http://test",
            queries,
            "bm25",
            3,
            rate=100,
            seconds=1.0,
            warmup=0.0,
            transport=Slow(),
            max_in_flight=5,
        )
    )
    assert r["failed"].get("shed", 0) > 20
    assert r["ok"] + sum(r["failed"].values()) == r["offered"]
    # Five at a time, 0.3 s each: far fewer than offered are answered in the window.
    assert r["sustained_share"] < 0.5


class Canned(httpx.AsyncBaseTransport):
    """Answers every request with 200 after ``delay`` seconds, or raises
    ``error``; records the most requests it ever had open at once."""

    def __init__(self, delay: float = 0.0, error: Exception | None = None) -> None:
        self.delay, self.error = delay, error
        self.open = self.most_open = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.open += 1
        self.most_open = max(self.most_open, self.open)
        try:
            await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return httpx.Response(200, json={"took_ms": 1.0})
        finally:
            self.open -= 1


def open_run(transport: httpx.AsyncBaseTransport, **kw) -> dict:
    args = {"rate": 40, "seconds": 1.0, "warmup": 0.0, "drain": 2.0} | kw
    return asyncio.run(run_open("http://test", ["q"], "bm25", 3, transport=transport, **args))


def test_an_answer_after_the_window_is_not_sustained_load() -> None:
    """Every request is answered, but those sent in the last 0.8 s of the
    window are answered after it ends: they count as answered, not as
    sustained."""
    r = open_run(Canned(delay=0.8))
    assert r["failed"] == {} and r["ok"] == r["offered"] > 20
    assert r["answered_in_window"] < 0.5 * r["offered"]
    assert r["sustained_share"] == r["answered_in_window"] / r["offered"] < 0.5


def test_a_transport_error_is_a_failure_not_an_answer() -> None:
    r = open_run(Canned(error=httpx.ConnectError("refused")))
    assert r["ok"] == 0 and r["failed"] == {"transport_error": r["offered"]}
    assert r["sustained_share"] == 0.0


def test_no_more_than_max_in_flight_are_ever_open() -> None:
    t = Canned(delay=0.5)
    r = open_run(t, rate=100, max_in_flight=2)
    assert t.most_open == 2
    assert r["failed"].get("shed", 0) > 50


def test_main_waits_for_a_quiet_machine_before_every_run(
    beir_tiny: Path, monkeypatch, tmp_path: Path
) -> None:
    from search_engine.bench import load

    events: list[object] = []
    gates = iter(
        [
            {"waited_s": 0.0, "cpu_busy_at_start": 0.4, "quiet_gate_met": True},
            {"waited_s": 180.0, "cpu_busy_at_start": 3.2, "quiet_gate_met": False},
        ]
    )

    def wait(max_busy: float, timeout_s: float) -> dict:
        events.append(("wait", max_busy, timeout_s))
        return next(gates)

    async def fake_run(url, queries, mode, k, c, seconds, warmup, interleave=None):
        events.append(("run", mode, c))
        assert interleave == "bm25,hybrid"
        lat = {"p50": 1.0, "p99": 2.0}
        return {
            "concurrency": c,
            "mode": mode,
            "qps": 10.0,
            "external_latency_ms": lat,
            "server_took_ms": lat,
            "errors": 0,
            "client_cpu_pct": 1.0,
        }

    saved: dict = {}

    def save(name: str, payload: dict) -> Path:
        saved.update(payload)
        return tmp_path / f"{name}.json"

    class Health:
        def json(self) -> dict:
            return {"status": "ok"}

    monkeypatch.setattr(load, "wait_for_quiet", wait)
    monkeypatch.setattr(load, "run", fake_run)
    monkeypatch.setattr(load, "save", save)
    monkeypatch.setattr(load, "machine", lambda: events.append("machine") or {"m": 1})
    monkeypatch.setattr(load.httpx, "get", lambda *a, **kw: Health())
    counters = iter([{"swapins": 5}, {"swapins": 5}, {"swapins": 5}, {"swapins": 9}])
    monkeypatch.setattr(load, "paging_counters", lambda: next(counters))
    swaps = iter([100.0, 150.0, 150.0, 900.5])
    monkeypatch.setattr(load, "swap_used_mb", lambda: next(swaps))

    load.main(
        [
            "--queries",
            str(beir_tiny / "queries.jsonl"),
            "--mode",
            "hybrid",
            "--concurrency",
            "1",
            "8",
            "--quiet-busy",
            "2",
            "--quiet-wait",
            "5",
            "--interleave",
            "bm25,hybrid",
        ]
    )
    # A gate before each run, and the machine state taken once, after the
    # first gate and before any load of ours.
    assert events == [
        ("wait", 2.0, 5.0),
        "machine",
        ("run", "hybrid", 1),
        ("wait", 2.0, 5.0),
        ("run", "hybrid", 8),
    ]
    assert [r["quiet_gate"]["quiet_gate_met"] for r in saved["runs"]] == [True, False]
    # Paging is sampled around each run: the second window saw swap-ins.
    assert [r["paging"] for r in saved["runs"]] == [
        {"swapins": 0, "swap_affected": False},
        {"swapins": 4, "swap_affected": True},
    ]
    # Swap in use before and after each run, so growth is a results field.
    assert [r["swap_used_mb"] for r in saved["runs"]] == [
        {"before": 100.0, "after": 150.0},
        {"before": 150.0, "after": 900.5},
    ]
    assert saved["machine"] == {"m": 1}


def test_swap_used_mb_reads_sysctl(monkeypatch) -> None:
    import sys

    from search_engine.bench import load

    # sysctl is macOS's source; on Linux swap_used_mb reads /proc/meminfo
    # (tests/test_harness_robustness.py)
    monkeypatch.setattr(sys, "platform", "darwin")

    class Done:
        stdout = "total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)\n"

    monkeypatch.setattr(load.subprocess, "run", lambda *a, **kw: Done())
    assert load.swap_used_mb() == 512.25
    Done.stdout = "unexpected"
    assert load.swap_used_mb() is None


def test_vm_stat_paging_counters_parse_and_flag_swap() -> None:
    from search_engine.bench.load import paging_delta, parse_vm_stat

    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pageins:                                   251316912.\n"
        "Pageouts:                                     606075.\n"
        "Swapins:                                    86913184.\n"
        "Swapouts:                                   96610574.\n"
    )
    c = parse_vm_stat(text)
    assert c == {
        "pageins": 251316912,
        "pageouts": 606075,
        "swapins": 86913184,
        "swapouts": 96610574,
    }
    later = dict(c, pageins=c["pageins"] + 7)
    assert paging_delta(c, later) == {
        "pageins": 7,
        "pageouts": 0,
        "swapins": 0,
        "swapouts": 0,
        "swap_affected": False,
    }
    assert paging_delta(c, dict(later, swapins=c["swapins"] + 1))["swap_affected"] is True
    assert paging_delta(None, c) is None and parse_vm_stat("no counters here") == {}
