"""Where one serve process's CPU per BM25 query goes, on one machine.

    uv run python -m search_engine.bench.query_cost nq --server-cpus 0-2 --client-cpus 3 \\
        --perf "$(command -v perf)" --perf-sudo --out query_cost_nq

The same index (``title + " " + text`` over the whole corpus), queries and k as
``bench/xproc_scale.py``. Three views of the same work:

* **In process, one thread** (the driver pinned to the first server core), every
  query once per round, the stages interleaved across ``--rounds``:

  - ``rust``: ``InvertedIndex.profile_batch``, the Rust evaluation alone (query
    analysis, postings, scoring, top-k) timed inside Rust, with its work
    counters. This stage is wall time (``std::time::Instant`` per query); the
    other three are thread CPU time and the served rows are ``/proc`` CPU
    time, so ``search - rust`` mixes two clocks and can come out slightly
    negative on an uncontended thread;
  - ``search``: ``InvertedIndex.search`` from Python (adds the pyo3 call, the
    GIL release and the result conversion), thread CPU time;
  - ``handler``: the ``/search`` endpoint function of ``serve.create_app`` called
    directly (parameter checks, the search, building the response model);
  - ``serialize``: ``jsonable_encoder`` and ``json.dumps`` of that response, an
    approximation of FastAPI's response serialization.

* **Served**: one ``serve`` process (uvicorn, one worker) pinned to
  ``--server-cpus``, the compiled generator on ``--client-cpus``, closed loop at
  each of ``--clients``; server CPU per query is the process tree's CPU over the
  row (``/proc``, warm-up included) per second, divided by the row's QPS.
  What the served CPU adds to
  ``handler + serialize`` is the HTTP server, the framework and the thread pool.

* **Sampled** (``--perf``): ``perf record`` on the serve process under the last
  client count's load. It samples only threads on a CPU, so threads waiting for
  the GIL or for work count for nothing (a wall-clock sampler such as py-spy
  counts them, and on a runner its native frames have no names). The report
  is by shared object, put in groups (``GROUPS``: the Rust extension, the
  Python interpreter, pydantic-core, the kernel, libc), with the top symbols.

Every phase saves the JSON (``xproc_scale.persist``: kept in ``OUT`` on an
offload runner) before the next starts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import (
    Procs,
    build_indexes,
    persist,
    wait_healthy,
    with_server_cpu,
)

# Where a perf sample's shared object puts it: the first group whose marks the
# object's name contains. ``_core`` is the Rust extension: the evaluation and its
# pyo3 entry points.
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("rust_extension", ("_core.abi3",)),
    ("python_interpreter", ("python3", "libpython")),
    ("pydantic_core", ("pydantic_core",)),
    ("kernel", ("[kernel", "[vdso]")),
    ("libc", ("libc.so", "libc-", "ld-linux", "libm.so")),
]


def group_of(dso: str) -> str:
    for name, marks in GROUPS:
        if any(m in dso for m in marks):
            return name
    return "other"


def parse_perf_report(text: str) -> list[tuple[float, list[str]]]:
    """``perf report --stdio`` rows: ``(percent, [columns...])`` for every line
    that starts with a percentage; comment lines (``#``) are skipped."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or line.lstrip().startswith("#") or not parts[0].endswith("%"):
            continue
        try:
            pct = float(parts[0].rstrip("%"))
        except ValueError:
            continue
        rows.append((pct, parts[1:]))
    return rows


def summarize_perf(by_dso: str, by_sym: str, top: int = 40) -> dict:
    """On-CPU sample shares by shared object and by group, and the top symbols."""
    dsos = {" ".join(cols): pct / 100 for pct, cols in parse_perf_report(by_dso) if cols}
    groups: dict[str, float] = {name: 0.0 for name, _ in [*GROUPS, ("other", ())]}
    for dso, share in dsos.items():
        groups[group_of(dso)] += share
    syms = [[pct / 100, " ".join(cols)] for pct, cols in parse_perf_report(by_sym)[:top]]
    return {"by_object": dsos, "groups": groups, "top_symbols": syms}


def stats_ms(ns: list[int]) -> dict:
    ms = sorted(x / 1e6 for x in ns)
    return {
        "mean": statistics.fmean(ms),
        "p50": ms[len(ms) // 2],
        "p99": ms[min(len(ms) - 1, int(len(ms) * 0.99))],
        "n": len(ms),
    }


def in_process(ix: InvertedIndex, queries: list[str], k: int, rounds: int) -> dict:
    """The four in-process stages, one thread, interleaved over ``rounds``."""
    from fastapi.encoders import jsonable_encoder

    from search_engine.serve import Engine, create_app

    app = create_app(Engine(lexical=ix))
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/search")

    def rust() -> list[int]:
        return [ns for _, ns, _ in ix.profile_batch(queries, k)]

    def search() -> list[int]:
        out = []
        for q in queries:
            t = time.thread_time_ns()
            ix.search(q, k)
            out.append(time.thread_time_ns() - t)
        return out

    def call(q: str):
        return endpoint(q=q, mode="bm25", k=k, correct=False, stats=None, interleave=None)

    def handler() -> list[int]:
        out = []
        for q in queries:
            t = time.thread_time_ns()
            call(q)
            out.append(time.thread_time_ns() - t)
        return out

    responses = [call(q) for q in queries]

    def serialize() -> list[int]:
        out = []
        for r in responses:
            t = time.thread_time_ns()
            json.dumps(jsonable_encoder(r), ensure_ascii=False, separators=(",", ":"))
            out.append(time.thread_time_ns() - t)
        return out

    ix.profile_batch(queries, k)  # one untimed pass: pages and caches warm
    stages = {"rust": rust, "search": search, "handler": handler, "serialize": serialize}
    names = list(stages)
    times: dict[str, list[list[int]]] = {n: [] for n in names}
    for r in range(rounds):
        for n in names[r % len(names) :] + names[: r % len(names)]:
            times[n].append(stages[n]())
    counters: Counter[str] = Counter()
    for _, _, w in ix.profile_batch(queries, k):
        counters.update(w)
    out: dict = {
        "rounds": rounds,
        "order": "rotated by one stage per round",
        "stages": {},
        "work_per_query": {c: v / len(queries) for c, v in sorted(counters.items())},
    }
    for n in names:
        per_round = [stats_ms(t) for t in times[n]]
        out["stages"][n] = {
            "mean_ms": statistics.median(r["mean"] for r in per_round),
            "p50_ms": statistics.median(r["p50"] for r in per_round),
            "p99_ms": statistics.median(r["p99"] for r in per_round),
            "rounds": per_round,
        }
    return out


def cpu_topology() -> list[str]:
    """``lscpu -e`` (one line per logical CPU with its core), or nothing where
    there is no ``lscpu``."""
    try:
        out = subprocess.run(["lscpu", "-e"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return out.stdout.splitlines()


def served_row(
    url: str, queries: list[str], args: argparse.Namespace, procs: Procs, c: int
) -> dict:
    row = with_server_cpu(
        procs,
        lambda: loadgen.run_closed(
            url, queries, "bm25", args.k, c, args.seconds, args.warmup, cpus=args.client_cpus
        ),
    )
    cpu = row.get("server_cpu_cores")
    row["server_cpu_ms_per_query"] = 1e3 * cpu / row["qps"] if cpu and row["qps"] else None
    return row


def sample(url: str, queries: list[str], args: argparse.Namespace, procs: Procs) -> dict:
    """``perf record`` (on-CPU samples only, so waiting threads count for
    nothing) on the serve process under closed-loop load at the last client
    count; the report by shared object and by symbol."""
    pid = procs.pids()[0]
    data = args.work_dir / "perf.data"
    sudo = ["sudo", "-n"] if args.perf_sudo else []
    record = [*sudo, str(args.perf), "record", "-F", str(args.perf_rate), "-p", str(pid)]
    record += ["-o", str(data), "--", "sleep", str(args.perf_seconds)]
    spy = subprocess.Popen(record)
    time.sleep(1.0)
    load = loadgen.run_closed(
        url,
        queries,
        "bm25",
        args.k,
        args.clients[-1],
        args.perf_seconds + 2,
        0.0,
        cpus=args.client_cpus,
    )
    rc = spy.wait(timeout=args.perf_seconds + 120)
    out: dict = {
        "tool": "perf record (on-CPU samples)",
        "rc": rc,
        "clients": args.clients[-1],
        "rate_hz": args.perf_rate,
        "seconds": args.perf_seconds,
        "qps_while_sampled": load["qps"],
    }
    if rc != 0 or not data.exists():
        return out

    def report(sort: str, limit: str) -> str:
        cmd = [*sudo, str(args.perf), "report", "-i", str(data), "--stdio", "--no-children"]
        cmd += ["--sort", sort, "--percent-limit", limit]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout

    by_dso, by_sym = report("dso", "0.05"), report("dso,sym", "0.2")
    out |= summarize_perf(by_dso, by_sym)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        with gzip.open(Path(keep) / f"{args.out}_perf_report.txt.gz", "wt") as f:
            f.write(by_dso + "\n\n" + by_sym)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--server-cpus", default=None)
    ap.add_argument("--client-cpus", default=None)
    ap.add_argument("--perf", type=Path, default=None, help="path of perf; omit to skip")
    ap.add_argument("--perf-sudo", action="store_true")
    ap.add_argument("--perf-rate", type=int, default=999)
    ap.add_argument("--perf-seconds", type=int, default=20)
    ap.add_argument("--work-dir", type=Path, default=Path("data/query_cost"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"query_cost_{args.dataset}"
    all_cpus = set(range(os.cpu_count() or 1))

    d = download(args.dataset)
    docs = list(iter_corpus(d))
    queries = list(load_queries(d).values())
    work = args.work_dir / args.dataset
    builds = build_indexes(docs, [], work)
    del docs
    path = work / "whole.idx"
    payload: dict = {
        "machine": machine(),
        "cpus": os.cpu_count(),
        # which logical CPUs share a core: whether the server's CPUs are
        # hyperthread pairs decides how to read CPU per query under load
        "cpu_topology": cpu_topology(),
        "where": os.environ.get("SE_WHERE", "local"),
        "dataset": args.dataset,
        "queries": len(queries),
        "k": args.k,
        "server_cpus": args.server_cpus,
        "client_cpus": args.client_cpus,
        "builds": builds,
        "in_process": None,
        # The served closed-loop rows, in the shape xproc_scale.persist counts
        # the generator's errors in.
        "layouts": [{"layout": "single", "order": 0, "load": []}],
        "sampled": None,
    }

    if args.server_cpus:
        first = sorted(loadgen.cpu_set(args.server_cpus) & all_cpus)[0]
        os.sched_setaffinity(0, {first})
    ix = InvertedIndex.load(str(path))
    payload["in_process"] = in_process(ix, queries, args.k, args.rounds)
    persist(args.out, payload)
    del ix

    if args.client_cpus:
        os.sched_setaffinity(0, loadgen.cpu_set(args.client_cpus) & all_cpus)
    with Procs(args.server_cpus) as procs:
        url = procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(path)})
        wait_healthy(url)
        loadgen.run_closed(url, queries, "bm25", args.k, 1, 2.0, 0.0, cpus=args.client_cpus)
        for c in args.clients:
            row = served_row(url, queries, args, procs, c)
            print(
                f"c={c}: {row['qps']:,.0f} qps, "
                f"server CPU {row['server_cpu_ms_per_query']} ms/query",
                flush=True,
            )
            payload["layouts"][0]["load"].append(row)
            persist(args.out, payload)
        if args.perf:
            payload["sampled"] = sample(url, queries, args, procs)
            print(f"sampled: {json.dumps(payload['sampled'].get('groups'))}", flush=True)
    print(f"wrote {persist(args.out, payload)}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
