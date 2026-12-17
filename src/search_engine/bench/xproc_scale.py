"""The coordinator across real processes on one machine: QPS and p99 by shard count.

    uv run python -m search_engine.bench.xproc_scale nq --shards 2 4

Builds a BM25 index over the whole BEIR corpus and, for every shard count S,
S indexes over a round-robin split of it (document i goes to shard i mod S).
Then, one layout at a time, it starts real processes on this machine:

- ``single``: one ``search_engine.serve`` process over the whole index, queried
  directly (the baseline, and the reference for the correctness check);
- ``coordinator x S``: S ``serve`` processes, one per shard, behind one
  ``search_engine.coordinator`` process (two HTTP round trips per query:
  ``/stats`` then ``/search`` on every shard). S = 1 isolates what the
  coordinator itself costs.

For every coordinated layout it first checks ``--check`` queries against the
single process (same document ids in the same order, scores equal to 1e-4),
then drives it with ``bench.load`` at each ``--concurrency`` for ``--seconds``
(closed loop: each client sends its next query when the last one is answered).

Offered-load sweep: the highest closed-loop QPS of a layout is taken as its
peak, and an open-loop generator (``load.run_open``, Poisson arrivals) then
offers ``--load-fractions`` of that peak, each for ``--sweep-seconds``. A rate
is *sustained* when at least 95% of the requests offered in the window are
answered 200 inside it and none fails; the sweep reports the highest
sustained rate, the first rate that is not, and the latency at each, counted
from the scheduled send time.

The generator is one Python process on the same cores, and it can fall behind
before the server does. A row is *generator-limited* when the generator's
send lag p99 is at least half the latency p99: most of the latency is the
generator sending late, not the server answering late. When the first
unsustained rate is generator-limited, the highest sustained rate is only a
lower bound on what the server sustains, and the sweep says so
(``highest_sustained_is``). Rows run back to back with no pause, so a row
above the first unsustained one starts with the previous row's backlog and is
not an independent measurement.

Shard-kill fault test, on the ``--fault-shards`` split, under open-loop load
at ``--fault-load`` of that split's closed-loop peak, with a per-second
timeline:

- ``replicated``: two ``serve`` processes per shard. One replica of shard 0
  is killed with SIGKILL and later started again. The coordinator should
  fail over inside the request, so no query should fail; after the run the
  replica is killed once more and ``--check`` queries are compared with the
  single process.
- ``unreplicated``: one process per shard, and shard 0's is killed. Every
  query should fail with 503 until it is back (no partial result is
  returned); the timeline shows how long after the restart command the last
  failure was.

Every process, and the load generator, share this one machine's cores: this
is single-machine, multi-process scaling, not a cluster.

Generator and cores. ``--generator rust`` drives every closed- and open-loop
row with the compiled generator (``bench/loadgen.py``, ``crates/loadgen``)
instead of the Python one; the fault test always uses the Python one (it
needs its in-loop events). ``--server-cpus`` and ``--client-cpus`` pin every
server process and the generator (and this driver) to separate cores with
taskset. Every row records the generator, its cores and ``client_cpu_pct``
(``generator_core_share`` is that over its cores), and the CPU every server
process and its children used over the row (``server_cpu_cores``, from
``/proc``, Linux only), so a row where the generator ran out of core is seen
as such. ``--workers 1 3 3 1`` measures the single index once per entry, in
that order, with that many uvicorn workers (``SE_EAGER_ENGINE=1``: each builds
its engine before it serves, and the run waits for all of them).
``--parity-clients`` runs both generators against the first single layout,
python, rust, rust, python; ``--check-rates`` offers those open-loop rates
of ``/health`` to the generator's null server and to that layout, the
generator's own ceiling. ``--shards`` with no values measures the single
index only.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.load import run as load_run
from search_engine.bench.load import run_open
from search_engine.bench.util import machine, save

DATA = Path(__file__).resolve().parents[3] / "data" / "xproc"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def shard_of(i: int, shards: int) -> int:
    """Round-robin: document number i goes to shard i mod S."""
    return i % shards


def build_indexes(docs: list[tuple[str, str]], shard_counts: list[int], out: Path) -> dict:
    """The whole index and every S-way split, saved under ``out``; build seconds and bytes."""
    out.mkdir(parents=True, exist_ok=True)
    info: dict[str, dict] = {}
    layouts = [(1, 0)] + [(s, j) for s in shard_counts for j in range(s)]
    for s, j in layouts:
        name = "whole" if s == 1 else f"s{s}_{j}"
        t0 = time.perf_counter()
        ix = InvertedIndex()
        for i, (doc_id, text) in enumerate(docs):
            if s == 1 or shard_of(i, s) == j:
                ix.add(doc_id, text)
        ix.build()
        path = out / f"{name}.idx"
        ix.save(str(path))
        info[name] = {
            "docs": ix.num_docs,
            "build_save_s": time.perf_counter() - t0,
            "bytes": path.stat().st_size,
        }
        del ix
        print(f"built {name}: {info[name]}", flush=True)
    return info


class Procs:
    """Child processes of one layout, by URL; all stopped on exit."""

    def __init__(self, cpus: str | None = None) -> None:
        self.cpus = cpus  # the default taskset list of every process started
        self.procs: dict[str, subprocess.Popen] = {}
        self.spec: dict[str, tuple] = {}

    def start(
        self,
        app: str,
        env: dict[str, str],
        port: int | None = None,
        workers: int = 1,
        cpus: str | None = None,
        command: list[str] | None = None,
    ) -> str:
        """Start ``app`` under uvicorn, with ``workers`` processes (uvicorn's
        own supervisor shares one listening socket between them), pinned to
        the ``cpus`` taskset list when given. With ``command`` that program is
        started instead, given ``--port PORT`` (``app`` is then only a name)."""
        port = port or free_port()
        url = f"http://127.0.0.1:{port}"
        if command:
            cmd = [*command, "--port", str(port)]
        else:
            cmd = [sys.executable, "-m", "uvicorn", app, "--port", str(port)]
            cmd += ["--log-level", "warning"]
            if workers > 1:
                cmd += ["--workers", str(workers)]
        cpus = cpus or self.cpus
        self.procs[url] = subprocess.Popen(
            [*loadgen.pin_command(cpus), *cmd], env={**os.environ, **env}
        )
        self.spec[url] = (app, env, port, workers, cpus, command)
        return url

    def pids(self) -> list[int]:
        return [p.pid for p in self.procs.values() if p.poll() is None]

    def kill(self, url: str) -> None:
        """SIGKILL: the process gets no chance to finish what it is answering."""
        p = self.procs[url]
        p.send_signal(signal.SIGKILL)
        p.wait(timeout=30)

    def restart(self, url: str) -> None:
        """Start the process of ``url`` again on the same port (does not wait
        for it to be ready)."""
        app, env, port, workers, cpus, command = self.spec[url]
        self.start(app, env, port, workers, cpus, command)

    def __enter__(self) -> Procs:
        return self

    def __exit__(self, *exc: object) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


def proc_cpu_s(pids: list[int]) -> float | None:
    """CPU seconds (user + system) used so far by ``pids`` and all their
    descendants, from ``/proc``; None off Linux. Children that have exited
    are not counted, so take it around a window in which none exits."""
    proc = Path("/proc")
    if not (proc / "self" / "stat").exists():
        return None
    tick = os.sysconf("SC_CLK_TCK")
    parent: dict[int, int] = {}
    ticks: dict[int, int] = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        # The command name is in parentheses and may contain spaces.
        fields = stat[stat.rindex(")") + 2 :].split()
        pid = int(d.name)
        parent[pid] = int(fields[1])
        ticks[pid] = int(fields[11]) + int(fields[12])
    wanted = set(pids)
    total = 0
    for pid, t in ticks.items():
        p = pid
        while p and p not in wanted:
            p = parent.get(p, 0)
        if p:
            total += t
    return total / tick


def with_server_cpu(procs: Procs, fn: Callable[[], dict]) -> dict:
    """Run one load row and add the CPU the servers of ``procs`` used over it:
    ``server_cpu_s`` and ``server_cpu_cores`` (seconds per second of the row,
    its warm-up included)."""
    pids = procs.pids()
    c0, t0 = proc_cpu_s(pids), time.perf_counter()
    row = fn()
    c1, wall = proc_cpu_s(pids), time.perf_counter() - t0
    row["server_cpu_s"] = None if c0 is None or c1 is None else c1 - c0
    row["server_cpu_cores"] = None if row["server_cpu_s"] is None else row["server_cpu_s"] / wall
    return row


def python_fields(row: dict, cpus: str | None) -> dict:
    """The generator fields of a ``bench.load`` row, as ``loadgen`` adds them."""
    n = loadgen.cpu_count(cpus)
    pct = row.get("client_cpu_pct")
    row["generator"] = "python"
    row["generator_cpus"] = cpus
    row["generator_threads"] = 1
    row["generator_core_share"] = pct / 100 / n if pct is not None and n else None
    return row


def closed_row(
    url: str | list[str],
    queries: list[str],
    args: argparse.Namespace,
    procs: Procs,
    clients: int,
    generator: str | None = None,
) -> dict:
    """One closed-loop row; a list of URLs splits the clients over them
    (compiled generator only)."""
    generator = generator or args.generator
    if not isinstance(url, str) and generator != "rust":
        raise ValueError("several URLs need --generator rust")
    if generator == "rust":
        fn = lambda: loadgen.run_closed(  # noqa: E731
            url,
            queries,
            "bm25",
            args.k,
            clients,
            args.seconds,
            args.warmup,
            cpus=args.client_cpus,
            threads=args.gen_threads,
        )
    else:
        fn = lambda: python_fields(  # noqa: E731
            asyncio.run(load_run(url, queries, "bm25", args.k, clients, args.seconds, args.warmup)),
            args.client_cpus,
        )
    return with_server_cpu(procs, fn)


def open_row(
    url: str,
    queries: list[str],
    args: argparse.Namespace,
    procs: Procs,
    rate: float,
    seconds: float,
    paths: list[str] | None = None,
) -> dict:
    if args.generator == "rust":
        fn = lambda: loadgen.run_open(  # noqa: E731
            url,
            queries,
            "bm25",
            args.k,
            rate,
            seconds,
            args.warmup,
            cpus=args.client_cpus,
            threads=args.gen_threads,
            paths=paths,
        )
    else:
        if paths is not None:
            raise ValueError("other paths need the rust generator")
        fn = lambda: python_fields(  # noqa: E731
            asyncio.run(run_open(url, queries, "bm25", args.k, rate, seconds, args.warmup)),
            args.client_cpus,
        )
    return with_server_cpu(procs, fn)


def wait_ready_files(ready_dir: Path, workers: int, timeout: float = 900) -> float:
    """Wait until ``workers`` server processes have built their engine (each
    touches ``ready.<pid>`` in ``ready_dir``)."""
    t0 = time.perf_counter()
    while len(list(ready_dir.glob("ready.*"))) < workers:
        if time.perf_counter() - t0 > timeout:
            raise TimeoutError(f"{workers} workers not ready after {timeout:.0f}s")
        time.sleep(0.5)
    return time.perf_counter() - t0


def wait_healthy(url: str, timeout: float = 900) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} not healthy after {timeout:.0f}s")


def same_results(a: list[dict], b: list[dict], tol: float = 1e-4) -> bool:
    return [h["doc_id"] for h in a] == [h["doc_id"] for h in b] and all(
        abs(x["score"] - y["score"]) <= tol for x, y in zip(a, b, strict=True)
    )


def same_up_to_ties(a: list[dict], b: list[dict], tol: float = 1e-4) -> bool:
    """The same top-k except for the order of documents with equal scores.

    One index orders equal scores by row, the coordinator by document id, so
    two correct answers can differ there, and at the cut a tie group can leave
    different members in each list. This asks for the same score at every rank
    and, above the score of the last rank, the same documents with the same
    scores."""
    if len(a) != len(b):
        return False
    if any(abs(x["score"] - y["score"]) > tol for x, y in zip(a, b, strict=True)):
        return False
    if not a:
        return True
    cut = a[-1]["score"] + tol
    above_a = {h["doc_id"]: h["score"] for h in a if h["score"] > cut}
    above_b = {h["doc_id"]: h["score"] for h in b if h["score"] > cut}
    return above_a.keys() == above_b.keys() and all(
        abs(above_a[d] - above_b[d]) <= tol for d in above_a
    )


def check(ref: str, url: str, queries: list[str], k: int) -> dict:
    """How many of ``queries`` the coordinator at ``url`` answers like the one
    process at ``ref``: in exactly the same order, and up to the order of ties."""
    identical = same = unanswered = 0
    with httpx.Client(timeout=60) as c:
        for q in queries:
            ra = c.get(f"{ref}/search", params={"q": q, "k": k, "mode": "bm25"})
            rb = c.get(f"{url}/search", params={"q": q, "k": k})
            if ra.status_code != 200 or rb.status_code != 200:
                unanswered += 1
                continue
            a, b = ra.json()["hits"], rb.json()["hits"]
            identical += same_results(a, b)
            same += same_up_to_ties(a, b)
    return {
        "queries": len(queries),
        "identical_top_k": identical,
        "same_up_to_ties": same,
        "not_answered_200": unanswered,
    }


def describe(r: dict) -> str:
    share = r.get("generator_core_share")
    cores = r.get("server_cpu_cores")
    return (
        f"{r['generator']} generator at {'?' if share is None else f'{share:.0%}'} of its cores, "
        f"servers on {'?' if cores is None else f'{cores:.2f}'} cores"
    )


def measure(url: str, queries: list[str], args: argparse.Namespace, procs: Procs) -> list[dict]:
    rows = []
    for c in args.concurrency:
        r = closed_row(url, queries, args, procs, c)
        lat = r["external_latency_ms"]
        print(
            f"  c={c}: {r['qps']:.0f} qps, p99 {lat['p99'] if lat else float('nan'):.1f} ms, "
            f"errors {r['errors']}; {describe(r)}",
            flush=True,
        )
        rows.append(r)
    return rows


def parity(url: str, queries: list[str], args: argparse.Namespace, procs: Procs) -> list[dict]:
    """The two generators against one server at ``--parity-clients``, in the
    order python, rust, rust, python."""
    rows = []
    for c in args.parity_clients:
        for gen in ("python", "rust", "rust", "python"):
            r = closed_row(url, queries, args, procs, c, generator=gen)
            print(f"  parity c={c} {gen}: {r['qps']:.0f} qps; {describe(r)}", flush=True)
            rows.append(r)
    return rows


def generator_check(url: str, queries: list[str], args: argparse.Namespace, procs: Procs) -> dict:
    """The compiled generator's own ceiling: open-loop ``--check-rates``
    against its null server (pinned to the server cores) and against the
    search server's ``/health``."""
    out: dict[str, list[dict]] = {"null_server": [], "health": []}
    with Procs() as nulls:
        port = free_port()
        nulls.procs[f"http://127.0.0.1:{port}"] = loadgen.null_server(
            port, args.server_cpus, loadgen.cpu_count(args.server_cpus) or 1
        )
        null = f"http://127.0.0.1:{port}"
        wait_healthy(null, timeout=30)
        for target, key, p in ((null, "null_server", nulls), (url, "health", procs)):
            for rate in args.check_rates:
                r = open_row(target, queries, args, p, rate, args.check_seconds, ["/health"])
                lag = r["send_lag_ms"]
                print(
                    f"  check {key} {rate:.0f}/s: sustained {r['sustained_share']:.3f}, "
                    f"send lag p99 {lag['p99'] if lag else float('nan'):.2f} ms; {describe(r)}",
                    flush=True,
                )
                out[key].append(r)
    return out


SUSTAINED = 0.95
GENERATOR_LAG_SHARE = 0.5


def generator_limited(r: dict | None) -> bool:
    """True when the load generator, not the server, was what fell behind in
    row ``r``: its send lag p99 is at least ``GENERATOR_LAG_SHARE`` of the
    latency p99 (both from ``run_open``)."""
    if r is None:
        return False
    lag, lat = r.get("send_lag_ms"), r.get("latency_ms")
    return bool(lag and lat and lag["p99"] >= GENERATOR_LAG_SHARE * lat["p99"])


def saturation(rows: list[dict]) -> dict:
    """Where an offered-load sweep stops being sustained.

    A row (one ``run_open`` result) is sustained when at least ``SUSTAINED`` of
    the requests offered in its window were answered 200 inside it and none
    failed. Returns the highest sustained offered rate with its latency and
    the generator's send lag, the lowest rate that was not sustained, whether
    the sweep reached one, and whether either row was ``generator_limited``
    (then the highest sustained rate is a lower bound on the server's)."""

    def sustained(r: dict) -> bool:
        return r["sustained_share"] >= SUSTAINED and not r["failed"]

    ok = [r for r in rows if sustained(r)]
    bad = [r for r in rows if not sustained(r)]
    best = max(ok, key=lambda r: r["offered_qps"], default=None)
    first_bad = min(bad, key=lambda r: r["offered_qps"], default=None)
    return {
        "criterion": f">= {SUSTAINED:.0%} of the requests offered in the window answered 200 "
        "inside it, and no failed request",
        "highest_sustained_qps": best["offered_qps"] if best else None,
        "achieved_qps_there": best["achieved_qps"] if best else None,
        "latency_ms_there": best["latency_ms"] if best else None,
        "send_lag_ms_there": best.get("send_lag_ms") if best else None,
        "generator_limited_there": generator_limited(best),
        "first_unsustained_qps": first_bad["offered_qps"] if first_bad else None,
        "first_unsustained_generator_limited": generator_limited(first_bad),
        "highest_sustained_is": (
            "a lower bound: the load generator fell behind at the first unsustained rate"
            if generator_limited(first_bad)
            else "the server's"
        ),
        "reached_saturation": first_bad is not None,
        # A sustained rate above an unsustained one means the boundary is noisy.
        "monotone": not (best and first_bad and best["offered_qps"] > first_bad["offered_qps"]),
    }


def peak_qps(load: list[dict]) -> float:
    return max(r["qps"] for r in load)


def sweep(
    url: str, queries: list[str], args: argparse.Namespace, peak: float, procs: Procs
) -> dict:
    rows = []
    for f in args.load_fractions:
        r = open_row(url, queries, args, procs, f * peak, args.sweep_seconds)
        r["fraction_of_closed_loop_peak"] = f
        lat = r["latency_ms"]
        print(
            f"  offered {r['offered_qps']:.0f}/s ({f:.2f} of peak): achieved "
            f"{r['achieved_qps']:.0f}/s, sustained share {r['sustained_share']:.3f}, "
            f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, failed {r['failed']}; "
            f"{describe(r)}",
            flush=True,
        )
        rows.append(r)
    return {"closed_loop_peak_qps": peak, "rows": rows, "saturation": saturation(rows)}


def outage_summary(buckets: list[dict], kill_s: float, restart_s: float) -> dict:
    """A fault run's per-second timeline cut into before the kill, while the
    process was down, and after the restart command; and how many seconds
    after that command the last second with a failed request ended."""

    def phase(lo: float, hi: float) -> dict:
        part = [b for b in buckets if lo <= b["second"] < hi]
        statuses: dict[str, int] = {}
        for b in part:
            for name, n in b["statuses"].items():
                statuses[name] = statuses.get(name, 0) + n
        p99 = [b["p99_ms"] for b in part if b["p99_ms"] is not None]
        return {
            "seconds": [lo, hi],
            "offered": sum(b["offered"] for b in part),
            "ok": sum(b["ok"] for b in part),
            "failed": sum(b["failed"] for b in part),
            "statuses": statuses,
            "worst_second_p99_ms": max(p99, default=None),
        }

    end = len(buckets)
    kill, restart = int(kill_s), int(restart_s)
    failing = [b["second"] for b in buckets if b["failed"]]
    last_failed = max(failing, default=None)
    return {
        "resolution_s": 1,
        "before": phase(0, kill),
        "down": phase(kill, restart),
        "after": phase(restart, end),
        "first_failed_second": min(failing, default=None),
        "last_failed_second": last_failed,
        "clean_after_restart_s": (
            None if last_failed is None else max(0, last_failed + 1 - restart)
        ),
    }


def fault_run(
    procs: Procs,
    coord: str,
    victim: str,
    queries: list[str],
    args: argparse.Namespace,
    rate: float,
) -> dict:
    """Open-loop load on ``coord`` while ``victim`` is killed at one third of
    ``--fault-seconds`` and started again at two thirds."""
    kill_s, restart_s = args.fault_seconds / 3, 2 * args.fault_seconds / 3
    r = asyncio.run(
        run_open(
            coord,
            queries,
            "bm25",
            args.k,
            rate,
            args.fault_seconds,
            args.warmup,
            events=[
                (kill_s, lambda: procs.kill(victim)),
                (restart_s, lambda: procs.restart(victim)),
            ],
            with_timeline=True,
        )
    )
    r["killed_at_s"], r["restart_command_at_s"] = kill_s, restart_s
    r["outage"] = outage_summary(r["timeline"], kill_s, restart_s)
    o = r["outage"]
    print(
        f"  before/down/after failed: {o['before']['failed']}/{o['down']['failed']}/"
        f"{o['after']['failed']} of {o['before']['offered']}/{o['down']['offered']}/"
        f"{o['after']['offered']}; clean {o['clean_after_restart_s']} s after the restart command",
        flush=True,
    )
    return r


def faults(ref: str, work: Path, queries: list[str], args: argparse.Namespace, peak: float) -> dict:
    s = args.fault_shards
    rate = args.fault_load * peak
    names = [f"s{s}_{j}" for j in range(s)]
    out: dict[str, dict] = {
        "shards": s,
        "offered_qps": rate,
        "offered_is": f"{args.fault_load:.2f} of the closed-loop peak of coordinator x {s}",
        "kill": "SIGKILL of one serve process of shard 0",
    }

    def serve(procs: Procs, name: str) -> str:
        env = {"SE_LEXICAL_INDEX": str(work / f"{name}.idx")}
        return procs.start("search_engine.serve:app", env)

    print(f"fault, replicated: {s} shards x 2 replicas", flush=True)
    with Procs(args.server_cpus) as procs:
        groups = [[serve(procs, n), serve(procs, n)] for n in names]
        for u in [u for g in groups for u in g]:
            wait_healthy(u)
        coord = procs.start(
            "search_engine.coordinator:app", {"SE_SHARDS": ";".join(",".join(g) for g in groups)}
        )
        wait_healthy(coord)
        victim = groups[0][0]
        run = fault_run(procs, coord, victim, queries, args, rate)
        wait_healthy(victim)
        procs.kill(victim)
        run["check_with_replica_down"] = check(ref, coord, queries[: args.check], args.k)
        print(f"  check with the replica down: {run['check_with_replica_down']}", flush=True)
        out["replicated"] = {"replicas_per_shard": 2, **run}

    print(f"fault, unreplicated: {s} shards x 1 replica", flush=True)
    with Procs(args.server_cpus) as procs:
        urls = [serve(procs, n) for n in names]
        for u in urls:
            wait_healthy(u)
        coord = procs.start("search_engine.coordinator:app", {"SE_SHARDS": ";".join(urls)})
        wait_healthy(coord)
        run = fault_run(procs, coord, urls[0], queries, args, rate)
        wait_healthy(urls[0])
        run["check_after_recovery"] = check(ref, coord, queries[: args.check], args.k)
        print(f"  check after recovery: {run['check_after_recovery']}", flush=True)
        out["unreplicated"] = {"replicas_per_shard": 1, **run}
    return out


def error_counts(payload: dict) -> dict:
    """The generator's failures in every row of ``payload``, by part: closed
    loop errors (non-200 or transport, warm-up included) and open-loop
    failures by kind (``transport_error``, ``shed``, ``unfinished``, or an
    HTTP status), and the compiled generator's retries on a new connection."""

    def add(acc: dict, row: dict) -> None:
        acc["rows"] += 1
        acc["closed_errors"] += row.get("errors", 0) or 0
        acc["retries"] += row.get("generator_retries", 0) or 0
        for kind, n in (row.get("failed") or {}).items():
            acc["open_failed"][kind] = acc["open_failed"].get(kind, 0) + n

    def new() -> dict:
        return {"rows": 0, "closed_errors": 0, "open_failed": {}, "retries": 0}

    out: dict[str, dict] = {}
    for key in ("parity",):
        if payload.get(key):
            out[key] = new()
            for row in payload[key]:
                add(out[key], row)
    for key, rows in (payload.get("generator_check") or {}).items():
        out[f"generator_check {key}"] = new()
        for row in rows:
            add(out[f"generator_check {key}"], row)
    for lay in payload.get("layouts", []):
        name = f"{lay['layout']} (order {lay.get('order', 0)})"
        out[name] = new()
        for row in [*lay.get("load", []), *(lay.get("sweep") or {}).get("rows", [])]:
            add(out[name], row)
    return out


def persist(name: str, payload: dict) -> Path:
    """Save ``payload`` with its generator error counts, copy it to
    ``SE_KEEP_DIR`` (or ``OUT``, the folder the offload runner uploads) when
    set, and print the counts, so every run, a failed or invalid one too,
    leaves its raw rows behind. Called after every phase and on an abort,
    before anything judges the rows."""
    payload = {**payload, "generator_errors": error_counts(payload)}
    path = save(name, payload)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(keep) / path.name)
    print(f"saved {path}{f' (kept in {keep})' if keep else ''}; generator errors:", flush=True)
    for part, c in payload["generator_errors"].items():
        print(f"  {part}: {c}", flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="*", default=[2, 4], help="none: single only")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument(
        "--load-fractions",
        type=float,
        nargs="*",
        default=[0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0],
        help="offered rates of the open-loop sweep, as shares of the closed-loop peak",
    )
    ap.add_argument("--sweep-seconds", type=float, default=20)
    ap.add_argument("--fault-shards", type=int, default=2, help="0: no fault test")
    ap.add_argument("--fault-load", type=float, default=0.5)
    ap.add_argument("--fault-seconds", type=float, default=60)
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true", help="keep the built indexes")
    ap.add_argument("--out", help="results name (default xproc_scale_<dataset>)")
    ap.add_argument(
        "--generator",
        choices=["python", "rust"],
        default="python",
        help="rust: the compiled generator (cargo build --release -p loadgen)",
    )
    ap.add_argument("--gen-threads", type=int, default=1, help="rust generator runtime threads")
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    ap.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1],
        help="one single-index layout per entry, in this order, with that many server processes",
    )
    ap.add_argument(
        "--parity-clients",
        type=int,
        nargs="*",
        default=[],
        help="closed-loop clients at which both generators run against the first single layout",
    )
    ap.add_argument(
        "--check-rates",
        type=float,
        nargs="*",
        default=[],
        help="open-loop rates of the generator check (rust only), against its null server "
        "and the first single layout's /health",
    )
    ap.add_argument("--check-seconds", type=float, default=10)
    args = ap.parse_args()
    if (args.parity_clients or args.check_rates) and args.generator != "rust":
        ap.error("--parity-clients and --check-rates compare against the rust generator")
    if args.fault_shards and args.fault_shards not in args.shards:
        ap.error(f"--fault-shards {args.fault_shards} is not one of --shards {args.shards}")
    if args.client_cpus:
        # This driver is the Python generator: keep it, and what it starts, off the servers.
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    t0 = time.perf_counter()
    docs = list(iter_corpus(d))
    load_s = time.perf_counter() - t0
    queries = list(load_queries(d).values())
    work = args.work_dir / args.dataset
    builds = build_indexes(docs, args.shards, work)
    del docs

    layouts: list[dict] = []
    checks: dict[str, object] = {}
    out_name = args.out or f"xproc_scale_{args.dataset}"

    def payload(fault: dict | None) -> dict:
        return {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "single machine, multi-process: every server, the coordinator and the "
            "load generator share this machine's cores",
            "dataset": args.dataset,
            "corpus_load_s": load_s,
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "closed_loop": {
                "clients": args.concurrency,
                "seconds": args.seconds,
                "warmup_s": args.warmup,
            },
            "open_loop": {
                "arrivals": "Poisson at the offered rate",
                "latency_from": "the scheduled send time",
                "seconds": args.sweep_seconds,
                "warmup_s": args.warmup,
                "fractions_of_closed_loop_peak": args.load_fractions,
            },
            "generator": args.generator,
            "generator_threads": args.gen_threads if args.generator == "rust" else 1,
            "server_cpus": args.server_cpus,
            "client_cpus": args.client_cpus,
            "workers": args.workers,
            "builds": builds,
            "generator_check": checks.get("generator_check"),
            "parity": checks.get("parity"),
            "layouts": layouts,
            "faults": fault,
            "faults_done": fault is not None or not args.fault_shards,
        }

    try:
        for order, w in enumerate(args.workers):
            name = "single" if w == 1 else f"single, {w} workers"
            with Procs(args.server_cpus) as procs:
                ready_dir = work / f"ready-{order}"
                shutil.rmtree(ready_dir, ignore_errors=True)
                ready_dir.mkdir()
                env = {
                    "SE_LEXICAL_INDEX": str(work / "whole.idx"),
                    "SE_EAGER_ENGINE": "1",
                    "SE_READY_DIR": str(ready_dir),
                }
                url = procs.start("search_engine.serve:app", env, workers=w)
                wait_healthy(url)
                ready = wait_ready_files(ready_dir, w)
                print(f"{name}: all ready in {ready:.0f}s", flush=True)
                if order == 0 and args.parity_clients:
                    checks["parity"] = parity(url, queries, args, procs)
                    persist(out_name, payload(None))
                if order == 0 and args.check_rates:
                    checks["generator_check"] = generator_check(url, queries, args, procs)
                    persist(out_name, payload(None))
                layout: dict = {
                    "layout": name,
                    "shards": 0,
                    "workers": w,
                    "order": order,
                    "ready_s": ready,
                }
                layouts.append(layout)
                layout["load"] = measure(url, queries, args, procs)
                persist(out_name, payload(None))
                layout["sweep"] = sweep(url, queries, args, peak_qps(layout["load"]), procs)
                persist(out_name, payload(None))
        if not args.shards:
            if not args.keep:
                shutil.rmtree(work, ignore_errors=True)
            print(f"wrote {persist(out_name, payload(None))}")
            return

        with Procs(args.server_cpus) as ref_procs:
            ref = ref_procs.start(
                "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")}
            )
            wait_healthy(ref)
            peaks: dict[int, float] = {}
            for s in [1, *args.shards]:
                names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
                with Procs(args.server_cpus) as procs:
                    urls = [
                        procs.start(
                            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / f"{n}.idx")}
                        )
                        for n in names
                    ]
                    ready = max(wait_healthy(u) for u in urls)
                    coord = procs.start(
                        "search_engine.coordinator:app", {"SE_SHARDS": ";".join(urls)}
                    )
                    wait_healthy(coord)
                    print(f"coordinator x {s}: ready in {ready:.0f}s", flush=True)
                    agree = check(ref, coord, queries[: args.check], args.k)
                    print(f"  check: {agree}", flush=True)
                    load = measure(coord, queries, args, procs)
                    peaks[s] = peak_qps(load)
                    layouts.append(
                        {
                            "layout": f"coordinator x {s}",
                            "shards": s,
                            "ready_s": ready,
                            "check": agree,
                            "load": load,
                            "sweep": sweep(coord, queries, args, peaks[s], procs),
                        }
                    )
            # The layouts are written before the fault test starts, so a failure
            # there does not lose them.
            persist(out_name, payload(None))
            fault = (
                faults(ref, work, queries, args, peaks[args.fault_shards])
                if args.fault_shards
                else None
            )
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        path = persist(out_name, payload(fault))
        print(f"wrote {path}")
    except BaseException as exc:
        # Whatever ran is kept, with why it stopped, before the error goes up.
        persist(out_name, {**payload(None), "aborted": repr(exc)})
        raise


if __name__ == "__main__":
    main()
