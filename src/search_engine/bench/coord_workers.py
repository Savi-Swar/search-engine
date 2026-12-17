"""One coordinator process against two, across real processes.

    uv run python -m search_engine.bench.coord_workers nq --shards 1 2 4 \\
        --server-cpus 0-2 --client-cpus 3 --out coord_workers_nq

``bench/coord_ab.py`` found the one-trip coordinator close to one vCPU busy at
2 and 4 shards while the server side stayed under its three. This runs the same
shards behind one coordinator process (arm ``c1``) and behind two (``c2``),
both on the one-trip path, in blocks c1, c2, c2, c1 per shard count, each block
with fresh coordinators. Every coordinator of a block gets its own untimed pass
over every query (filling its own term cache) and its own top-k check against
one process over the whole corpus. The compiled generator splits its clients
over the block's coordinators (client ``i`` keeps one connection to coordinator
``i mod N``), so with one client both arms send everything to one coordinator:
the 1-client rows are a control.

Each row records, per coordinator, its CPU from ``/proc`` and its own count of
queries by path (``/health``), plus the CPU of every server process. Coordinator
CPU per query divides the coordinators' CPU by the queries they handled over the
same window (warm-up included in both), not by the timed requests.

Single machine, multi-process: shards, coordinators and the generator share the
machine's vCPUs, so a second coordinator takes CPU the shards could use.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.coord_ab import counts, persist, warm
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import (
    DATA,
    Procs,
    build_indexes,
    check,
    closed_row,
    proc_cpu_s,
    wait_healthy,
)

ARMS = {"c1": 1, "c2": 2}
ORDER = ("c1", "c2", "c2", "c1")
PATHS = ("one_trip", "two_phase", "stale", "stats_fetches")


def coordinators_row(
    urls: list[str],
    pids: list[int],
    queries: list[str],
    args: argparse.Namespace,
    procs: Procs,
    clients: int,
) -> dict:
    """One closed-loop row split over ``urls``, with each coordinator's CPU and
    its own path counts over the row."""
    n0, c0 = [counts(u) for u in urls], [proc_cpu_s([p]) for p in pids]
    row = closed_row(urls, queries, args, procs, clients)
    n1, c1 = [counts(u) for u in urls], [proc_cpu_s([p]) for p in pids]
    each = [None if a is None or b is None else b - a for a, b in zip(c0, c1, strict=True)]
    row["coordinator_cpu_s_each"] = each
    row["coordinator_cpu_s"] = None if None in each else sum(each)
    row["paths_each"] = [
        {k: after[k] - before.get(k, 0) for k in after}
        for before, after in zip(n0, n1, strict=True)
    ]
    row["paths"] = {k: sum(p.get(k, 0) for p in row["paths_each"]) for k in PATHS}
    return row


def block(
    arm: str,
    order: int,
    shard_urls: list[str],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
    procs: Procs,
) -> dict:
    env = {"SE_SHARDS": ";".join(shard_urls), "SE_COORD_ONE_TRIP": "1"}
    with Procs(args.server_cpus) as cp:
        urls = [cp.start("search_engine.coordinator:app", env) for _ in range(ARMS[arm])]
        for u in urls:
            wait_healthy(u)
        pids = [cp.procs[u].pid for u in urls]
        out: dict = {"arm": arm, "order": order, "coordinators": len(urls)}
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


def row_values(r: dict) -> dict:
    """What a row contributes to the summary: q/s and latency, then CPU as
    vCPUs busy over the row's wall time (warm-up included) and coordinator CPU
    per query the coordinators handled over the same window."""
    lat = r["external_latency_ms"] or {}
    out = {"qps": r["qps"], "p50": lat.get("p50"), "p99": lat.get("p99")}
    if r["server_cpu_s"] is None or r["coordinator_cpu_s"] is None or not r["server_cpu_cores"]:
        return {
            **out,
            "coordinator_vcpus": None,
            "busiest_coordinator_vcpus": None,
            "shard_vcpus": None,
            "server_vcpus": None,
            "coordinator_cpu_ms_per_query": None,
        }
    wall = r["server_cpu_s"] / r["server_cpu_cores"]
    handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
    coord = r["coordinator_cpu_s"] / wall
    return {
        **out,
        "coordinator_vcpus": coord,
        "busiest_coordinator_vcpus": max(c / wall for c in r["coordinator_cpu_s_each"]),
        "shard_vcpus": r["server_cpu_cores"] - coord,
        "server_vcpus": r["server_cpu_cores"],
        "coordinator_cpu_ms_per_query": 1e3 * r["coordinator_cpu_s"] / handled if handled else None,
    }


def summary(payload: dict) -> list[dict]:
    """Per layout and client count: each arm's median over its blocks of every
    row value, and c2 over c1 for q/s, p50 and p99."""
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
            one, two = row["c1"], row["c2"]
            row["c2_over_c1"] = {
                k: None
                if not one or not two or one.get(k) in (None, 0) or two.get(k) is None
                else two[k] / one[k]
                for k in ("qps", "p50", "p99")
            }
            out.append(row)
    return out


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(
            rest[0] if rest else "coord_workers_nq", Path(rest[1]) if len(rest) > 1 else None
        )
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
    ap.add_argument("--out", help="results name (default coord_workers_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"  # several coordinators need the compiled generator
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"coord_workers_{args.dataset}"
    split = sorted({s for s in args.shards if s > 1})
    builds = build_indexes(docs, split, work)
    del docs
    out_name = args.out or f"coord_workers_{args.dataset}"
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
                a: f"{n} coordinator process(es), SE_COORD_ONE_TRIP=1" for a, n in ARMS.items()
            },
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

# The prediction's claims (results/coord_workers_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    ("exact", "every coordinator of every block agrees with one process, up to tie order", "eq", 0),
    ("paths_pure", "timed rows take no two-phase or stale query and fetch no statistics", "eq", 0),
    (
        "split_even",
        "c2 rows with clients: each coordinator's share of queries, off 0.5",
        "le",
        0.05,
    ),
    ("control_1_client", "1 client, every layout: c2 over c1 q/s, off 1", "le", 0.10),
    ("qps_up_4", "4 shards, 8 clients: c2 over c1 q/s", "ge", 1.05),
    ("qps_much_up_4", "4 shards, 8 clients: c2 over c1 q/s", "ge", 1.20),
    ("qps_up_2", "2 shards, 8 clients: c2 over c1 q/s", "ge", 1.05),
    ("not_worse_1", "1 shard, 8 clients: c2 over c1 q/s", "ge", 0.95),
    ("coord_off_path_4", "4 shards, 8 clients, c2: the busiest coordinator's vCPUs", "le", 0.85),
    ("server_busier_4", "4 shards, 8 clients, c2: server vCPUs busy (of 3)", "ge", 2.60),
    ("qps_32_not_worse", "32 clients, every layout: c2 over c1 q/s", "ge", 0.95),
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
                if b["arm"] == "c2" and r["concurrency"] > 1:
                    off = max(off, max(abs(h / sum(handled) - 0.5) for h in handled))
    return {
        "exact": bad,
        "paths_pure": impure,
        "split_even": off,
        "control_1_client": max(abs(s[(n, 1)]["c2_over_c1"]["qps"] - 1) for n in layouts),
        "qps_up_4": s[(4, 8)]["c2_over_c1"]["qps"],
        "qps_much_up_4": s[(4, 8)]["c2_over_c1"]["qps"],
        "qps_up_2": s[(2, 8)]["c2_over_c1"]["qps"],
        "not_worse_1": s[(1, 8)]["c2_over_c1"]["qps"],
        "coord_off_path_4": s[(4, 8)]["c2"]["busiest_coordinator_vcpus"],
        "server_busier_4": s[(4, 8)]["c2"]["server_vcpus"],
        "qps_32_not_worse": min(s[(n, 32)]["c2_over_c1"]["qps"] for n in layouts),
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
