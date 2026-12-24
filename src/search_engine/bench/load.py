"""Closed-loop HTTP load generator for the serving layer.

    uv run python -m search_engine.bench.load --url http://127.0.0.1:8000 \\
        --queries data/beir/scifact/queries.jsonl --concurrency 8 --seconds 30

Drives ``/search`` with ``--concurrency`` workers, each sending the next query as
soon as the previous answer arrives, for ``--seconds`` after a warm-up. Reports
external latency percentiles (client-measured, includes HTTP and serialisation)
next to the server's own in-handler ``took_ms``, so the two numbers the design
promises are side by side. Pure Python client, single process; at a few thousand
QPS the client is the bottleneck and the report says so (``client_cpu_pct``).

``run_open`` is the open-loop counterpart, for offered-load sweeps and fault
tests: requests leave on a Poisson schedule at a fixed rate whether or not
earlier ones have been answered, and latency is counted from the scheduled
send time, so a server that falls behind shows it as latency and as requests
not finished inside the window, not as a slower client.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx

from search_engine.bench.util import (
    QUIET_BUSY_CORES,
    QUIET_WAIT_S,
    linux_swap_used_gb,
    machine,
    percentiles,
    save,
    wait_for_quiet,
)


def load_queries(path: Path) -> list[str]:
    out = []
    with path.open() as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                out.append(q["text"] if isinstance(q, dict) else str(q))
    return out


PAGING_KEYS = ("Pageins", "Pageouts", "Swapins", "Swapouts")


def parse_vm_stat(text: str) -> dict[str, int]:
    """The paging counters from macOS ``vm_stat`` output (pages since boot)."""
    out = {}
    for key in PAGING_KEYS:
        m = re.search(rf"^{key}:\s+(\d+)\.", text, re.MULTILINE)
        if m:
            out[key.lower()] = int(m.group(1))
    return out


def paging_counters() -> dict[str, int] | None:
    """Swap-ins, swap-outs, page-ins and page-outs since boot, in pages, or
    None where ``vm_stat`` is missing (Linux CI). Sampled around each timed
    window: swap-ins inside a window mean some requests may have waited on
    swap, so that window's tail latency is flagged, not trusted."""
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_vm_stat(text) or None


def swap_used_mb() -> float | None:
    """Swap in use in MB: ``sysctl vm.swapusage`` on macOS, ``/proc/meminfo``
    on Linux, None elsewhere or when it cannot be read."""
    if sys.platform.startswith("linux"):
        gb = linux_swap_used_gb()
        return None if gb is None else gb * 1024
    if sys.platform != "darwin":
        return None
    try:
        text = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10
        ).stdout
        # "total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)"
        return float(text.split("used = ")[1].split("M")[0])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def paging_delta(before: dict[str, int] | None, after: dict[str, int] | None) -> dict | None:
    """Counter growth over a window, plus ``swap_affected``: any swap-in."""
    if not before or not after:
        return None
    d = {k: after[k] - before[k] for k in before if k in after}
    d["swap_affected"] = d.get("swapins", 0) > 0
    return d


async def run(
    url: str,
    queries: list[str],
    mode: str,
    k: int,
    concurrency: int,
    seconds: float,
    warmup: float,
    transport: httpx.AsyncBaseTransport | None = None,
    interleave: str | None = None,
) -> dict:
    """Closed-loop load at ``concurrency`` for ``seconds`` after ``warmup``.
    ``interleave`` ("a,b") sends the public page's experiment request, which
    ranks with both modes and logs an impression: point it only at a server
    whose click log is scratch."""
    rng = random.Random(1)
    params: dict[str, str | int] = {"mode": mode, "k": k}
    if interleave:
        params["interleave"] = interleave
    external: list[float] = []
    internal: list[float] = []
    errors = 0
    stop = time.perf_counter() + warmup + seconds
    measure_from = time.perf_counter() + warmup
    cpu0 = os.times()

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal errors
        while time.perf_counter() < stop:
            q = rng.choice(queries)
            t0 = time.perf_counter()
            try:
                r = await client.get("/search", params={"q": q, **params})
                took = (time.perf_counter() - t0) * 1e3
                if r.status_code != 200:
                    errors += 1
                    continue
                if t0 >= measure_from:
                    external.append(took)
                    internal.append(r.json()["took_ms"])
            except httpx.HTTPError:
                errors += 1

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=url, limits=limits, timeout=30, transport=transport
    ) as client:
        t_start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        wall = time.perf_counter() - t_start - warmup
    cpu1 = os.times()
    cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    return closed_summary(
        mode, k, concurrency, seconds, warmup, external, internal, errors, wall, cpu, interleave
    )


def closed_summary(
    mode: str,
    k: int,
    concurrency: int,
    seconds: float,
    warmup: float,
    external: list[float],
    internal: list[float],
    errors: int,
    wall: float,
    cpu_s: float,
    interleave: str | None = None,
) -> dict:
    """A closed-loop row from its raw samples; shared by both generators.
    ``wall`` is from the end of the warm-up; ``cpu_s`` is the generator's CPU
    over the whole run, its warm-up included."""
    return {
        "mode": mode,
        "interleave": interleave,
        "k": k,
        "concurrency": concurrency,
        "seconds": seconds,
        "requests": len(external),
        "errors": errors,
        "qps": len(external) / wall if wall > 0 else 0.0,
        "external_latency_ms": percentiles(external) if external else None,
        "server_took_ms": percentiles(internal) if internal else None,
        "client_cpu_pct": 100 * cpu_s / (wall + warmup) if wall > 0 else None,
    }


# Statuses the generator assigns itself, next to HTTP status codes.
TRANSPORT_ERROR, SHED, UNFINISHED = 0, -1, -2
STATUS_NAMES = {TRANSPORT_ERROR: "transport_error", SHED: "shed", UNFINISHED: "unfinished"}


def arrivals(rate: float, seconds: float, rng: random.Random) -> list[float]:
    """Poisson arrival times in ``[0, seconds)``: exponential gaps of mean ``1 / rate``."""
    out = []
    t = rng.expovariate(rate)
    while t < seconds:
        out.append(t)
        t += rng.expovariate(rate)
    return out


def timeline(records: Sequence[tuple[float, float | None, int]], seconds: float) -> list[dict]:
    """Per-second buckets of ``(scheduled offset, latency ms, status)`` records,
    by the second each request was scheduled in. ``ok`` counts status 200;
    every other request (an error status, a transport failure, shed or
    unfinished) is in ``failed``, and ``statuses`` says which."""
    buckets: list[dict] = [
        {"second": i, "offered": 0, "ok": 0, "failed": 0, "statuses": {}, "_lat": []}
        for i in range(max(1, int(seconds + 0.999)))
    ]
    for off, lat, status in records:
        b = buckets[min(int(off), len(buckets) - 1)]
        b["offered"] += 1
        if status == 200 and lat is not None:
            b["ok"] += 1
            b["_lat"].append(lat)
        else:
            b["failed"] += 1
            name = STATUS_NAMES.get(status, str(status))
            b["statuses"][name] = b["statuses"].get(name, 0) + 1
    for b in buckets:
        lat = sorted(b.pop("_lat"))
        b["p50_ms"] = lat[len(lat) // 2] if lat else None
        b["p99_ms"] = lat[min(len(lat) - 1, round(0.99 * (len(lat) - 1)))] if lat else None
        b["max_ms"] = lat[-1] if lat else None
    return buckets


async def run_open(
    url: str,
    queries: list[str],
    mode: str,
    k: int,
    rate: float,
    seconds: float,
    warmup: float,
    transport: httpx.AsyncBaseTransport | None = None,
    max_in_flight: int = 512,
    drain: float = 5.0,
    seed: int = 1,
    events: Sequence[tuple[float, Callable[[], object]]] = (),
    with_timeline: bool = False,
) -> dict:
    """Offer ``rate`` requests per second for ``warmup + seconds`` and report
    the ``seconds`` after the warm-up.

    Arrivals are Poisson (seeded). A request whose turn comes while
    ``max_in_flight`` others are unanswered is not sent and counts as shed.
    After the last arrival the generator waits ``drain`` seconds, then cancels
    what is still open (unfinished). ``events`` are ``(offset, callable)``
    pairs, offsets in seconds from the start of the measured window; each
    callable runs once in the scheduling loop when its time comes (a fault
    test kills and restarts a process this way), and must return quickly.

    ``sustained_share`` is the share of the window's requests answered 200
    before the window ended: below 1 by about latency / seconds when the
    server keeps up, falling when it does not. Latency is measured from the
    scheduled send time; ``send_lag_ms`` is how late the generator itself was
    in sending (it shares the machine with what it measures)."""
    rng = random.Random(seed)
    total = warmup + seconds
    offsets = arrivals(rate, total, rng)
    picks = [rng.choice(queries) for _ in offsets]
    records: list[tuple[float, float | None, int]] = []
    finished_at: list[float] = []  # offset of each 200's completion, window requests only
    lag: list[float] = []
    internal: list[float] = []
    in_flight = 0
    pending = sorted(((warmup + off, off, fn) for off, fn in events), key=lambda e: e[0])
    fired: list[dict] = []
    cpu0 = os.times()

    async def one(client: httpx.AsyncClient, off: float, q: str, t_start: float) -> None:
        nonlocal in_flight
        status, took = UNFINISHED, None
        try:
            r = await client.get("/search", params={"q": q, "mode": mode, "k": k})
            status = r.status_code
            if status == 200:
                took = r.json().get("took_ms")
        except httpx.HTTPError:
            status = TRANSPORT_ERROR
        finally:
            done = time.perf_counter() - t_start
            in_flight -= 1
            if off >= warmup:
                records.append((off - warmup, (done - off) * 1e3, status))
                if status == 200:
                    finished_at.append(done - warmup)
                    if took is not None:
                        internal.append(took)

    limits = httpx.Limits(max_connections=max_in_flight, max_keepalive_connections=max_in_flight)
    async with httpx.AsyncClient(
        base_url=url, limits=limits, timeout=30, transport=transport
    ) as client:
        t_start = time.perf_counter()
        tasks: list[asyncio.Task] = []

        def fire(now: float, everything: bool = False) -> None:
            while pending and (everything or pending[0][0] <= now):
                _, planned, fn = pending.pop(0)
                fn()
                fired.append({"planned_s": planned, "fired_s": now - warmup})

        for off, q in zip(offsets, picks, strict=True):
            now = time.perf_counter() - t_start
            while pending and pending[0][0] <= off:
                # An event falls before this arrival: sleep up to it, run it.
                await asyncio.sleep(max(0.0, pending[0][0] - now))
                now = time.perf_counter() - t_start
                fire(now)
            await asyncio.sleep(max(0.0, off - now))
            now = time.perf_counter() - t_start
            if in_flight >= max_in_flight:
                if off >= warmup:
                    records.append((off - warmup, None, SHED))
                continue
            if off >= warmup:
                lag.append((now - off) * 1e3)
            in_flight += 1
            tasks.append(asyncio.create_task(one(client, off, q, t_start)))
        await asyncio.sleep(max(0.0, total - (time.perf_counter() - t_start)))
        fire(time.perf_counter() - t_start, everything=True)  # events after the last arrival
        if tasks:
            _, open_tasks = await asyncio.wait(tasks, timeout=drain)
            for t in open_tasks:
                t.cancel()
            await asyncio.gather(*open_tasks, return_exceptions=True)
        wall = time.perf_counter() - t_start
    cpu1 = os.times()
    cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    out = open_summary(
        mode, k, rate, seconds, seed, max_in_flight, records, finished_at, lag, internal, wall, cpu
    )
    out["events"] = fired
    if with_timeline:
        out["timeline"] = timeline(records, seconds)
    return out


def open_summary(
    mode: str,
    k: int,
    rate: float,
    seconds: float,
    seed: int,
    max_in_flight: int,
    records: Sequence[tuple[float, float | None, int]],
    finished_at: list[float],
    lag: list[float],
    internal: list[float],
    wall: float,
    cpu_s: float,
) -> dict:
    """An open-loop row from its raw samples; shared by both generators.
    ``records`` are ``(scheduled offset in the window, latency ms, status)``
    for every request scheduled in the window; ``finished_at`` the completion
    offset of each 200 among them; ``wall`` from the start to the end of the
    drain."""
    offered = len(records)
    ok = [lat for _, lat, status in records if status == 200 and lat is not None]
    failed: dict[str, int] = {}
    for _, _, status in records:
        if status != 200:
            name = STATUS_NAMES.get(status, str(status))
            failed[name] = failed.get(name, 0) + 1
    in_window = sum(1 for t in finished_at if t <= seconds)
    out = {
        "mode": mode,
        "k": k,
        "arrivals": f"Poisson, seed {seed}",
        "offered_qps": rate,
        "seconds": seconds,
        "offered": offered,
        "ok": len(ok),
        "failed": failed,
        "answered_in_window": in_window,
        "achieved_qps": in_window / seconds if seconds > 0 else 0.0,
        "sustained_share": in_window / offered if offered else 0.0,
        "latency_ms": percentiles(ok) if ok else None,
        "latency_is": "from the scheduled send time to the full response",
        "server_took_ms": percentiles(internal) if internal else None,
        "send_lag_ms": percentiles(lag) if lag else None,
        "max_in_flight": max_in_flight,
        "client_cpu_pct": 100 * cpu_s / wall if wall > 0 else None,
    }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--queries", type=Path, required=True, help="BEIR queries.jsonl")
    ap.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument(
        "--interleave",
        help="send the page's experiment request (e.g. bm25,hybrid); it logs impressions, "
        "so only against a server with a scratch SE_CLICK_LOG",
    )
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--out", default="load")
    ap.add_argument(
        "--quiet-busy",
        type=float,
        default=QUIET_BUSY_CORES,
        help="wait before each run until at most this many cores are busy",
    )
    ap.add_argument(
        "--quiet-wait", type=float, default=QUIET_WAIT_S, help="but at most this many seconds"
    )
    args = ap.parse_args(argv)
    queries = load_queries(args.queries)
    health = httpx.get(f"{args.url}/health", timeout=30).json()
    runs = []
    info: dict = {}
    for c in args.concurrency:
        # Each run waits for a quiet machine and records its own gate: a run
        # that starts on a busy machine is flagged, not skipped.
        gate = wait_for_quiet(args.quiet_busy, args.quiet_wait)
        if not info:
            # Before the first run, after its gate: afterwards the machine's
            # state includes our own load. machine() records the gate too.
            info = machine()
        before = paging_counters()
        swap_before = swap_used_mb()
        r = asyncio.run(
            run(
                args.url,
                queries,
                args.mode,
                args.k,
                c,
                args.seconds,
                args.warmup,
                interleave=args.interleave,
            )
        )
        r["quiet_gate"] = gate
        # Over the whole run, its warm-up included.
        r["paging"] = paging_delta(before, paging_counters())
        r["swap_used_mb"] = {"before": swap_before, "after": swap_used_mb()}
        runs.append(r)
    payload = {"machine": info, "url": args.url, "server_health": health, "runs": runs}
    path = save(args.out, payload)
    print(
        "| concurrency | QPS | external p50 / p99 ms | server p50 / p99 ms "
        "| errors | client CPU % |"
    )
    print("|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        e, s = r["external_latency_ms"], r["server_took_ms"]
        print(
            f"| {r['concurrency']} | {r['qps']:,.0f} | {e['p50']:.2f} / {e['p99']:.2f} | "
            f"{s['p50']:.2f} / {s['p99']:.2f} | {r['errors']} | {r['client_cpu_pct']:.0f} |"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
