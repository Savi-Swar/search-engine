"""Where one serve process's CPU per BM25 query goes, on one machine.

    uv run python -m search_engine.bench.query_cost nq --server-cpus 0-2 --client-cpus 3 \\
        --pyspy "$(command -v py-spy)" --pyspy-sudo --out query_cost_nq

The same index (``title + " " + text`` over the whole corpus), queries and k as
``bench/xproc_scale.py``. Three views of the same work:

* **In process, one thread** (the driver pinned to the first server core), every
  query once per round, the stages interleaved across ``--rounds``:

  - ``rust``: ``InvertedIndex.profile_batch``, the Rust evaluation alone (query
    analysis, postings, scoring, top-k) timed inside Rust, with its work counters;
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

* **Sampled** (``--pyspy``): ``py-spy record --native`` on the serve process
  under the last client count's load; every sample's stack is put in one bucket
  (``BUCKETS``) and the file keeps the bucket shares and the most frequent leaf
  frames, so the split can be checked against the in-process stages.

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

# (bucket, any of these substrings in the stack); the first match wins, so the
# Rust evaluation is counted before the Python frames that called it.
BUCKETS: list[tuple[str, tuple[str, ...]]] = [
    ("rust_analyzer", ("searchcore::analyzer", "searchcore::porter")),
    ("rust_evaluation", ("searchcore::",)),
    ("pyo3_glue", ("_core.abi3", "pyo3::")),
    ("handler", ("search_engine/serve.py",)),
    ("serialize_validate", ("pydantic", "fastapi/encoders", "json/encoder", "json/__init__")),
    ("framework", ("fastapi/", "starlette/")),
    ("http_server", ("uvicorn/", "h11/", "httptools", "asyncio/")),
    ("threadpool", ("anyio/", "threading.py", "concurrent/")),
]


def classify(stack: str) -> str:
    for name, marks in BUCKETS:
        if any(m in stack for m in marks):
            return name
    return "other"


def read_pyspy_raw(text: str) -> list[tuple[list[str], int]]:
    """``py-spy record --format raw`` lines: ``frame;frame;...;leaf count``."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or " " not in line:
            continue
        stack, _, n = line.rpartition(" ")
        if n.isdigit():
            out.append((stack.split(";"), int(n)))
    return out


def summarize_samples(samples: list[tuple[list[str], int]], top: int = 40) -> dict:
    total = sum(n for _, n in samples)
    buckets: Counter[str] = Counter()
    leaves: Counter[str] = Counter()
    rust_leaves: Counter[str] = Counter()
    for frames, n in samples:
        b = classify(";".join(frames))
        buckets[b] += n
        leaves[frames[-1]] += n
        if b.startswith("rust_"):
            rust = [f for f in frames if "searchcore::" in f]
            rust_leaves[rust[-1] if rust else frames[-1]] += n
    return {
        "samples": total,
        "buckets": {b: buckets[b] / total for b, _ in [*BUCKETS, ("other", ())]} if total else {},
        "bucket_samples": dict(buckets),
        "top_leaf_frames": [[f, n] for f, n in leaves.most_common(top)],
        "top_rust_frames": [[f, n] for f, n in rust_leaves.most_common(top)],
    }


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
    """py-spy on the serve process under closed-loop load at the last client count."""
    pid = procs.pids()[0]
    raw = args.work_dir / "pyspy.txt"
    cmd = [
        str(args.pyspy),
        "record",
        "--native",
        "--subprocesses",
        "--rate",
        str(args.pyspy_rate),
        "--duration",
        str(args.pyspy_seconds),
        "--format",
        "raw",
        "--output",
        str(raw),
        "--pid",
        str(pid),
    ]
    if args.pyspy_sudo:
        cmd = ["sudo", "-n", *cmd]
    spy = subprocess.Popen(cmd)
    time.sleep(1.0)
    load = loadgen.run_closed(
        url,
        queries,
        "bm25",
        args.k,
        args.clients[-1],
        args.pyspy_seconds + 2,
        0.0,
        cpus=args.client_cpus,
    )
    rc = spy.wait(timeout=args.pyspy_seconds + 120)
    out: dict = {
        "rc": rc,
        "clients": args.clients[-1],
        "rate_hz": args.pyspy_rate,
        "seconds": args.pyspy_seconds,
        "qps_while_sampled": load["qps"],
    }
    if rc == 0 and raw.exists():
        text = raw.read_text()
        out |= summarize_samples(read_pyspy_raw(text))
        keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
        if keep:
            with gzip.open(Path(keep) / f"{args.out}_pyspy.txt.gz", "wt") as f:
                f.write(text)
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
    ap.add_argument("--pyspy", type=Path, default=None, help="path of py-spy; omit to skip")
    ap.add_argument("--pyspy-sudo", action="store_true")
    ap.add_argument("--pyspy-rate", type=int, default=250)
    ap.add_argument(
        "--pyspy-seconds", type=int, default=20, help="whole seconds (py-spy's --duration)"
    )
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
        if args.pyspy:
            payload["sampled"] = sample(url, queries, args, procs)
            print(f"sampled: {json.dumps(payload['sampled'].get('buckets'))}", flush=True)
    print(f"wrote {persist(args.out, payload)}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
