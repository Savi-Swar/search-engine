"""Drive the compiled load generator (``crates/loadgen``, binary ``se-loadgen``).

    cargo build --release -p loadgen     # target/release/se-loadgen

``run_closed`` and ``run_open`` take the same arguments as ``load.run`` and
``load.run_open`` and return rows with the same keys, summarised by the same
functions (``load.closed_summary``, ``load.open_summary``), so a row from either
generator reads the same way. The schedule is made here: open-loop arrivals
come from ``load.arrivals`` with the same seed, and the query of each request
from the same seeded ``random.Random``, so at a given rate both generators
send the same requests at the same times. The closed loop takes queries from
one seeded sequence in turn.

Each row also records which generator ran (``generator``), the cores it was
allowed (``generator_cpus``, None when not pinned) and ``client_cpu_pct``
from the child's own resource usage, so a generator ceiling cannot pass for
the server's: ``generator_core_share`` is that CPU over the cores it had.

``null_server`` starts the binary's built-in server, which answers every
request with ``{"took_ms": 0.0}``: the generator's own ceiling.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from search_engine.bench.load import arrivals, closed_summary, open_summary

REPO = Path(__file__).resolve().parents[3]
BINARY = REPO / "target" / "release" / "se-loadgen"
SEQUENCE_LEN = 100_000


def binary() -> Path:
    path = Path(os.environ.get("SE_LOADGEN", BINARY))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not built: cargo build --release -p loadgen")
    return path


def addr(url: str) -> str:
    """``host:port`` of an ``http://`` URL."""
    u = urlsplit(url)
    if u.scheme != "http" or not u.hostname or not u.port:
        raise ValueError(f"need http://host:port, got {url!r}")
    return f"{u.hostname}:{u.port}"


def search_paths(queries: Sequence[str], mode: str, k: int) -> list[str]:
    return ["/search?" + urlencode({"q": q, "mode": mode, "k": k}) for q in queries]


def pin_command(cpus: str | None) -> list[str]:
    return ["taskset", "-c", cpus] if cpus else []


def cpu_set(cpus: str) -> set[int]:
    """The cores of a taskset list such as ``3`` or ``0-2,5``."""
    out: set[int] = set()
    for part in cpus.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def cpu_count(cpus: str | None) -> int | None:
    """How many cores a taskset list names; None for no list."""
    return len(cpu_set(cpus)) if cpus else None


def execute(spec: dict, cpus: str | None = None, threads: int = 1) -> tuple[dict, float]:
    """Run one spec; the binary's output and the CPU seconds it used."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
        path = f.name
    try:
        cmd = [*pin_command(cpus), str(binary()), "--threads", str(threads), "run", path]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        assert proc.stdout is not None
        out = proc.stdout.read()
        # wait4, not proc.wait(): it returns the child's own resource usage.
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode != 0:
            raise RuntimeError(f"se-loadgen exited with {proc.returncode}")
        return json.loads(out), usage.ru_utime + usage.ru_stime
    finally:
        os.unlink(path)


def generator_fields(row: dict, cpus: str | None, threads: int, retries: int | None = None) -> dict:
    """The generator's own columns. ``generator_retries`` counts requests the
    binary sent a second time on a new connection after the first failed on a
    reused one (warm-up included), so a server dropping kept-alive connections
    under load shows up even when the retry saves every request."""
    n = cpu_count(cpus)
    pct = row.get("client_cpu_pct")
    row["generator"] = "rust"
    row["generator_cpus"] = cpus
    row["generator_threads"] = threads
    row["generator_core_share"] = pct / 100 / n if pct is not None and n else None
    row["generator_retries"] = retries
    return row


def run_closed(
    url: str | Sequence[str],
    queries: Sequence[str],
    mode: str,
    k: int,
    concurrency: int,
    seconds: float,
    warmup: float,
    cpus: str | None = None,
    threads: int = 1,
    seed: int = 1,
    paths: Sequence[str] | None = None,
) -> dict:
    """Closed loop, as ``load.run``. ``paths`` overrides the search requests
    (``["/health"]`` for the generator check). Several URLs split the clients
    over them: client ``i`` keeps one connection to ``url[i % len(url)]``."""
    urls = [url] if isinstance(url, str) else list(url)
    rng = random.Random(seed)
    paths = list(paths) if paths is not None else search_paths(queries, mode, k)
    spec = {
        "kind": "closed",
        "addr": addr(urls[0]),
        "addrs": [addr(u) for u in urls],
        "paths": paths,
        "sequence": [rng.randrange(len(paths)) for _ in range(SEQUENCE_LEN)],
        "concurrency": concurrency,
        "warmup": warmup,
        "seconds": seconds,
    }
    out, cpu = execute(spec, cpus, threads)
    row = closed_summary(
        mode,
        k,
        concurrency,
        seconds,
        warmup,
        out["external_ms"],
        out["took_ms"],
        out["errors"],
        out["wall_s"],
        cpu,
    )
    return generator_fields(row, cpus, threads, out.get("retries"))


def run_open(
    url: str,
    queries: Sequence[str],
    mode: str,
    k: int,
    rate: float,
    seconds: float,
    warmup: float,
    cpus: str | None = None,
    threads: int = 1,
    max_in_flight: int = 512,
    drain: float = 5.0,
    seed: int = 1,
    paths: Sequence[str] | None = None,
) -> dict:
    """Open loop, as ``load.run_open`` (no events, no timeline)."""
    rng = random.Random(seed)
    offsets = arrivals(rate, warmup + seconds, rng)
    if paths is None:
        # The same picks as load.run_open: rng.choice over the queries, in order.
        picks_q = [rng.choice(queries) for _ in offsets]
        index = {q: i for i, q in enumerate(queries)}
        paths, picks = search_paths(queries, mode, k), [index[q] for q in picks_q]
    else:
        paths = list(paths)
        picks = [rng.randrange(len(paths)) for _ in offsets]
    spec = {
        "kind": "open",
        "addr": addr(url),
        "paths": paths,
        "offsets": offsets,
        "picks": picks,
        "warmup": warmup,
        "seconds": seconds,
        "max_in_flight": max_in_flight,
        "drain": drain,
    }
    out, cpu = execute(spec, cpus, threads)
    records = [(off, lat, status) for off, lat, status in out["records"]]
    row = open_summary(
        mode,
        k,
        rate,
        seconds,
        seed,
        max_in_flight,
        records,
        out["finished_at"],
        out["send_lag_ms"],
        out["took_ms"],
        out["wall_s"],
        cpu,
    )
    return generator_fields(row, cpus, threads, out.get("retries"))


def null_server(port: int, cpus: str | None = None, threads: int = 1) -> subprocess.Popen:
    """The binary's null server on ``port`` (the caller stops it)."""
    cmd = [*pin_command(cpus), str(binary()), "--threads", str(threads), "null-server", str(port)]
    return subprocess.Popen(cmd)
