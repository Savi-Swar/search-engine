"""The compiled coordinator against the Python one, across real processes.

    cargo build --release -p coordinator -p loadgen
    uv run python -m search_engine.bench.coord_rs nq --shards 1 2 4 \\
        --server-cpus 0-2 --client-cpus 3 --out coord_rs_nq

``bench/coord_workers.py`` took the single Python coordinator off its one vCPU
by running two, which still spent a third of the server side's CPU in
coordinators. ``crates/coordinator`` (``se-coordinator``) is the same
coordinator compiled: the one-trip path, the two phases and the failover rules
of ``search_engine/coordinator.py``. This runs the same shards behind three
arms, all on the one-trip path:

- ``py1``: one Python coordinator process;
- ``py2``: two Python coordinator processes (what the README recommends);
- ``rs1``: one ``se-coordinator`` process on one runtime thread.

Per shard count the shards start once and the blocks run py1, py2, rs1, rs1,
py2, py1, each with fresh coordinators. Every coordinator of a block gets its
own untimed pass over every query and its own top-k check against one process
over the whole corpus. The compiled generator keeps client ``i`` on coordinator
``i mod N``. Rows record each coordinator's CPU from ``/proc`` and its own count
of queries by path (``/health``), as in ``coord_workers``.

Single machine, multi-process: shards, coordinators and the generator share
the machine's vCPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
from pathlib import Path

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.coord_ab import persist, warm
from search_engine.bench.coord_workers import coordinators_row, row_values
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import (
    DATA,
    Procs,
    build_indexes,
    check,
    wait_healthy,
)

BINARY = loadgen.REPO / "target" / "release" / "se-coordinator"
# arm: (which coordinator, how many processes)
ARMS = {"py1": ("python", 1), "py2": ("python", 2), "rs1": ("rust", 1)}
ORDER = ("py1", "py2", "rs1", "rs1", "py2", "py1")
RATIOS = {"rs1_over_py1": ("rs1", "py1"), "rs1_over_py2": ("rs1", "py2")}


def binary() -> Path:
    path = Path(os.environ.get("SE_COORDINATOR", BINARY))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not built: cargo build --release -p coordinator")
    return path


def start_coordinator(cp: Procs, kind: str, env: dict[str, str]) -> str:
    """One coordinator process of ``kind`` over ``env``'s shards; its URL."""
    if kind == "rust":
        return cp.start("se-coordinator", env, command=[str(binary())])
    return cp.start("search_engine.coordinator:app", env)


def program(pid: int) -> str | None:
    """The name of the program process ``pid`` runs (``ps``'s ``comm``), so a
    block's record says which coordinator really served it."""
    try:
        r = subprocess.run(
            ["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip().rsplit("/", 1)[-1] or None


def block(
    arm: str,
    order: int,
    shard_urls: list[str],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
    procs: Procs,
) -> dict:
    kind, n = ARMS[arm]
    env = {"SE_SHARDS": ";".join(shard_urls), "SE_COORD_ONE_TRIP": "1", "SE_COORD_THREADS": "1"}
    with Procs(args.server_cpus) as cp:
        urls = [start_coordinator(cp, kind, env) for _ in range(n)]
        for u in urls:
            wait_healthy(u)
        pids = [cp.procs[u].pid for u in urls]
        out: dict = {"arm": arm, "order": order, "kind": kind, "coordinators": n}
        out["programs"] = [program(p) for p in pids]
        out["warm"] = [warm(u, queries, args.k) for u in urls]
        out["check"] = [check(ref, u, queries[: args.check], args.k) for u in urls]
        both = Procs(args.server_cpus)
        both.procs = {**procs.procs, **cp.procs}
        rows = []
        for c in args.concurrency:
            r = coordinators_row(urls, pids, queries, args, both, c)
            lat = r["external_latency_ms"]
            print(
                f"  {arm} #{order} c={c}: {r['qps']:.0f} qps, "
                f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, errors {r['errors']}, "
                f"paths {r['paths_each']}",
                flush=True,
            )
            rows.append(r)
        out["rows"] = rows
        return out


def summary(payload: dict) -> list[dict]:
    """Per layout and client count: each arm's median over its blocks of every
    row value, and the compiled coordinator over each Python arm for q/s, p50
    and p99."""
    out = []
    for lay in payload["layouts"]:
        for c in payload["closed_loop"]["clients"]:
            row: dict = {"shards": lay["shards"], "clients": c}
            for arm in ARMS:
                vals = [
                    row_values(next(r for r in b["rows"] if r["concurrency"] == c))
                    for b in lay["blocks"]
                    if b["arm"] == arm
                ]
                row[arm] = {
                    k: None
                    if not vals or any(v[k] is None for v in vals)
                    else statistics.median(v[k] for v in vals)
                    for k in (vals[0] if vals else {})
                }
            for name, (num, den) in RATIOS.items():
                a, b = row[num], row[den]
                row[name] = {
                    k: None
                    if not a or not b or a.get(k) is None or b.get(k) in (None, 0)
                    else a[k] / b[k]
                    for k in ("qps", "p50", "p99")
                }
            out.append(row)
    return out


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "coord_rs_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default coord_rs_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"  # several coordinators need the compiled generator
    coordinator = binary()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"coord_rs_{args.dataset}"
    split = sorted({s for s in args.shards if s > 1})
    builds = build_indexes(docs, split, work)
    del docs
    out_name = args.out or f"coord_rs_{args.dataset}"
    layouts: list[dict] = []

    def payload() -> dict:
        p = {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "single machine, multi-process: every shard, every coordinator and the "
            "load generator share this machine's vCPUs",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": {
                a: f"{n} {kind} coordinator process(es), SE_COORD_ONE_TRIP=1"
                + (", SE_COORD_THREADS=1" if kind == "rust" else "")
                for a, (kind, n) in ARMS.items()
            },
            "coordinator_binary": str(coordinator.relative_to(loadgen.REPO))
            if coordinator.is_relative_to(loadgen.REPO)
            else str(coordinator),
            "order": list(ORDER),
            "client_split": "client i keeps one connection to coordinator i mod N",
            "closed_loop": {
                "clients": args.concurrency,
                "seconds": args.seconds,
                "warmup_s": args.warmup,
            },
            "generator": args.generator,
            "generator_threads": args.gen_threads,
            "server_cpus": args.server_cpus,
            "client_cpus": args.client_cpus,
            "builds": builds,
            "layouts": layouts,
        }
        p["summary"] = summary(p)
        return p

    with Procs(args.server_cpus) as ref_procs:
        ref = ref_procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")}
        )
        wait_healthy(ref)
        for s in args.shards:
            names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
            with Procs(args.server_cpus) as procs:
                urls = [
                    procs.start(
                        "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / f"{n}.idx")}
                    )
                    for n in names
                ]
                ready = max(wait_healthy(u) for u in urls)
                print(f"{s} shard(s): ready in {ready:.0f}s", flush=True)
                lay: dict = {"shards": s, "ready_s": ready, "blocks": []}
                layouts.append(lay)
                for order, arm in enumerate(ORDER):
                    lay["blocks"].append(block(arm, order, urls, ref, queries, args, procs))
                    persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


def outcome(name: str, results: Path | None = None) -> dict:
    """Score ``<results>/<name>.json`` into ``<results>/<name>_outcome.json``
    (``results/`` by default), keeping any prose keys already there."""
    from search_engine.bench.util import RESULTS_DIR

    res = results or RESULTS_DIR
    run = json.loads((res / f"{name}.json").read_text())
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(run)
    out = {
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "summary": run["summary"],
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")

# The prediction's claims (results/coord_rs_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    ("exact", "every coordinator of every block agrees with one process, up to tie order", "eq", 0),
    ("paths_pure", "timed rows take no two-phase or stale query and fetch no statistics", "eq", 0),
    (
        "split_even",
        "py2 rows with clients: each coordinator's share of queries, off 0.5",
        "le",
        0.05,
    ),
    ("rs_over_py2_4", "4 shards, 8 clients: rs1 over py2 q/s", "ge", 1.25),
    ("rs_much_over_py2_4", "4 shards, 8 clients: rs1 over py2 q/s", "ge", 1.50),
    ("rs_over_py2_2", "2 shards, 8 clients: rs1 over py2 q/s", "ge", 1.15),
    ("rs_over_py2_1", "1 shard, 8 clients: rs1 over py2 q/s", "ge", 1.05),
    ("rs_over_py1_4", "4 shards, 8 clients: rs1 over py1 q/s", "ge", 1.50),
    ("p50_one_client_4", "4 shards, 1 client: rs1 over py1 p50", "le", 0.60),
    ("p50_one_client_all", "1 client, every layout: rs1 over py1 p50, the largest", "le", 0.90),
    ("coord_cpu_4", "4 shards, 8 clients: rs1 over py1 coordinator CPU per query", "le", 0.10),
    ("coord_vcpus_4", "4 shards, 8 clients, rs1: the coordinator's vCPUs", "le", 0.25),
    ("p99_8_4", "4 shards, 8 clients: rs1 over py2 p99", "le", 1.00),
    ("rs_32_not_worse", "32 clients, every layout: rs1 over py2 q/s, the smallest", "ge", 1.00),
    ("py2_repeats_4", "4 shards, 8 clients: py2 over py1 q/s (PR 116's result)", "ge", 1.10),
)


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    layouts = sorted({r["shards"] for r in run["summary"]})
    bad = impure = 0
    off = 0.0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for c in b["check"]:
                bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += sum(w["not_200"] for w in b["warm"])
            for r in b["rows"]:
                impure += r["paths"]["two_phase"] + r["paths"]["stale"]
                impure += r["paths"]["stats_fetches"]
                handled = [p["one_trip"] + p["two_phase"] for p in r["paths_each"]]
                if len(handled) > 1 and r["concurrency"] > 1:
                    off = max(off, max(abs(h / sum(handled) - 0.5) for h in handled))
    at = s[(4, 8)]
    return {
        "exact": bad,
        "paths_pure": impure,
        "split_even": off,
        "rs_over_py2_4": at["rs1_over_py2"]["qps"],
        "rs_much_over_py2_4": at["rs1_over_py2"]["qps"],
        "rs_over_py2_2": s[(2, 8)]["rs1_over_py2"]["qps"],
        "rs_over_py2_1": s[(1, 8)]["rs1_over_py2"]["qps"],
        "rs_over_py1_4": at["rs1_over_py1"]["qps"],
        "p50_one_client_4": s[(4, 1)]["rs1_over_py1"]["p50"],
        "p50_one_client_all": max(s[(n, 1)]["rs1_over_py1"]["p50"] for n in layouts),
        "coord_cpu_4": at["rs1"]["coordinator_cpu_ms_per_query"]
        / at["py1"]["coordinator_cpu_ms_per_query"],
        "coord_vcpus_4": at["rs1"]["coordinator_vcpus"],
        "p99_8_4": at["rs1_over_py2"]["p99"],
        "rs_32_not_worse": min(s[(n, 32)]["rs1_over_py2"]["qps"] for n in layouts),
        "py2_repeats_4": at["py2"]["qps"] / at["py1"]["qps"],
    }


def score(run: dict) -> list[dict]:
    values = claim_values(run)
    out = []
    for cid, what, op, bound in CLAIMS:
        v = values[cid]
        held = {"eq": v == bound, "ge": v >= bound, "le": v <= bound}[op]
        out.append({"id": cid, "what": what, "value": v, "op": op, "bound": bound, "held": held})
    return out


if __name__ == "__main__":
    main()
