"""The coordinator's one-trip path against its two-phase path, across real processes.

    uv run python -m search_engine.bench.coord_ab nq --shards 1 2 4 --generator rust \\
        --server-cpus 0-2 --client-cpus 3 --out coord_ab_nq

For every shard count S the S ``serve`` processes start once; then coordinator
processes over them run in blocks, one arm at a time, in the order one-trip,
two-phase, two-phase, one-trip (``SE_COORD_ONE_TRIP``), so a drift during the
layout lands on both arms alike. Every block starts a fresh coordinator, sends
every query once through it untimed (the one-trip arm fills its term cache, and
both arms warm the shards' pages), checks its top-k against one process over the
whole corpus, then runs the closed-loop rows. Each row records the CPU of every
server process (shards and coordinator) and of the coordinator alone, and the
coordinator's own count of queries by path over the row.

Single machine, multi-process: the shards, the coordinator and the generator
share the machine's cores, so a shard adds a process and a round trip but no
hardware. ``summary`` takes, per layout, arm and client count, the median of the
arm's blocks.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import httpx

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.util import machine, save
from search_engine.bench.xproc_scale import (
    DATA,
    Procs,
    build_indexes,
    check,
    closed_row,
    proc_cpu_s,
    wait_healthy,
)

ARMS = {"one_trip": "1", "two_phase": "0"}
ORDER = ("one_trip", "two_phase", "two_phase", "one_trip")


def counts(url: str) -> dict:
    """The coordinator's queries by path so far (``/health``)."""
    return dict(httpx.get(f"{url}/health", timeout=60).json()["queries"])


def warm(url: str, queries: list[str], k: int) -> dict:
    """Every query once, in order, untimed; how many did not answer 200."""
    bad = 0
    t0 = time.perf_counter()
    with httpx.Client(timeout=60) as c:
        for q in queries:
            bad += c.get(f"{url}/search", params={"q": q, "k": k}).status_code != 200
    return {"queries": len(queries), "not_200": bad, "seconds": time.perf_counter() - t0}


def coordinator_row(
    url: str, pid: int, queries: list[str], args: argparse.Namespace, procs: Procs, clients: int
) -> dict:
    """One closed-loop row with the coordinator's own CPU and its path counts."""
    n0, c0 = counts(url), proc_cpu_s([pid])
    row = closed_row(url, queries, args, procs, clients)
    n1, c1 = counts(url), proc_cpu_s([pid])
    row["coordinator_cpu_s"] = None if c0 is None or c1 is None else c1 - c0
    row["paths"] = {k: n1[k] - n0.get(k, 0) for k in n1}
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
    env = {"SE_SHARDS": ";".join(shard_urls), "SE_COORD_ONE_TRIP": ARMS[arm]}
    with Procs(args.server_cpus) as cp:
        url = cp.start("search_engine.coordinator:app", env)
        wait_healthy(url)
        (pid,) = cp.pids()
        out: dict = {"arm": arm, "order": order}
        out["warm"] = warm(url, queries, args.k)
        out["check"] = check(ref, url, queries[: args.check], args.k)
        both = Procs(args.server_cpus)
        both.procs = {**procs.procs, **cp.procs}
        rows = []
        for c in args.concurrency:
            r = coordinator_row(url, pid, queries, args, both, c)
            lat = r["external_latency_ms"]
            print(
                f"  {arm} #{order} c={c}: {r['qps']:.0f} qps, "
                f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, errors {r['errors']}, "
                f"paths {r['paths']}",
                flush=True,
            )
            rows.append(r)
        out["rows"] = rows
        return out


def error_counts(payload: dict) -> dict:
    """The generator's closed-loop errors and retries in every block's rows,
    by layout, arm and block."""
    out = {}
    for lay in payload.get("layouts", []):
        for b in lay["blocks"]:
            rows = b.get("rows", [])
            out[f"{lay['shards']} shard(s) {b['arm']} #{b['order']}"] = {
                "rows": len(rows),
                "closed_errors": sum(r.get("errors", 0) or 0 for r in rows),
                "retries": sum(r.get("generator_retries", 0) or 0 for r in rows),
            }
    return out


def persist(name: str, payload: dict) -> Path:
    """Save ``payload`` with its error counts and copy it to ``SE_KEEP_DIR``
    (or ``OUT``, which the offload runner uploads) when set: called after every
    block, so a run that dies later still leaves its rows."""
    payload = {**payload, "generator_errors": error_counts(payload)}
    path = save(name, payload)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(keep) / path.name)
    bad = {k: v for k, v in payload["generator_errors"].items() if v["closed_errors"]}
    print(f"saved {path}; blocks with generator errors: {bad or 'none'}", flush=True)
    return path


def median_of(blocks: list[dict], clients: int, key: str) -> float | None:
    vals = []
    for b in blocks:
        r = next(r for r in b["rows"] if r["concurrency"] == clients)
        v = r["qps"] if key == "qps" else (r["external_latency_ms"] or {}).get(key)
        if key == "coordinator_cpu_ms_per_query":
            v = (
                None
                if r["coordinator_cpu_s"] is None or not r["requests"]
                else 1e3 * r["coordinator_cpu_s"] / r["requests"]
            )
        if v is None:
            return None
        vals.append(v)
    return statistics.median(vals) if vals else None


def summary(payload: dict) -> list[dict]:
    """Per layout and client count: each arm's median over its blocks, and the
    one-trip arm's ratio to the two-phase arm."""
    out = []
    for lay in payload["layouts"]:
        for c in payload["closed_loop"]["clients"]:
            row: dict = {"shards": lay["shards"], "clients": c}
            for arm in ARMS:
                bs = [b for b in lay["blocks"] if b["arm"] == arm]
                row[arm] = {
                    k: median_of(bs, c, k)
                    for k in ("qps", "p50", "p99", "coordinator_cpu_ms_per_query")
                }
            one, two = row["one_trip"], row["two_phase"]
            row["one_over_two"] = {
                k: None if one[k] is None or not two[k] else one[k] / two[k] for k in one
            }
            out.append(row)
    return out


def cores(run: dict) -> list[dict]:
    """Per layout and client count: each arm's median, over its blocks, of the
    cores the coordinator process used and the cores the shards used (the
    server side's CPU less the coordinator's), each over the row's wall time,
    warm-up included."""
    out = []
    for lay in run["layouts"]:
        for c in run["closed_loop"]["clients"]:
            row: dict = {"shards": lay["shards"], "clients": c}
            for arm in ARMS:
                coord, shards = [], []
                for b in lay["blocks"]:
                    if b["arm"] != arm:
                        continue
                    r = next(r for r in b["rows"] if r["concurrency"] == c)
                    wall = r["server_cpu_s"] / r["server_cpu_cores"]
                    coord.append(r["coordinator_cpu_s"] / wall)
                    shards.append(r["server_cpu_cores"] - r["coordinator_cpu_s"] / wall)
                row[arm] = {
                    "coordinator": statistics.median(coord),
                    "shards": statistics.median(shards),
                }
            out.append(row)
    return out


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
        "cores": cores(run),
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "coord_ab_nq", Path(rest[1]) if len(rest) > 1 else None)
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
    ap.add_argument("--out", help="results name (default coord_ab_<dataset>)")
    ap.add_argument("--generator", choices=["python", "rust"], default="rust")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"coord_ab_{args.dataset}"
    split = sorted({s for s in args.shards if s > 1})
    builds = build_indexes(docs, split, work)
    del docs
    out_name = args.out or f"coord_ab_{args.dataset}"
    layouts: list[dict] = []

    def payload() -> dict:
        p = {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "single machine, multi-process: every shard, the coordinator and the "
            "load generator share this machine's cores",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": {a: f"SE_COORD_ONE_TRIP={v}" for a, v in ARMS.items()},
            "order": list(ORDER),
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


# The prediction's claims (results/coord_ab_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    ("exact", "every block's top-k agrees with one process, up to tie order", "eq", 0),
    ("paths_pure", "rows of a one-trip block take no two-phase query, and the reverse", "eq", 0),
    ("qps_up_1", "1 shard, 8 clients: one-trip q/s over two-phase", "ge", 1.10),
    ("qps_much_up_1", "1 shard, 8 clients: one-trip q/s over two-phase", "ge", 1.30),
    ("qps_up_2", "2 shards, 8 clients: one-trip q/s over two-phase", "ge", 1.15),
    ("qps_up_4", "4 shards, 8 clients: one-trip q/s over two-phase", "ge", 1.25),
    ("gain_grows", "the 8-client q/s ratio does not fall as shards are added", "eq", 0),
    ("p50_down_1_client", "1 client, every layout: one-trip p50 over two-phase", "le", 0.90),
    ("coord_cpu_down", "8 clients, every layout: coordinator CPU per query ratio", "le", 0.85),
    ("not_worse_32", "32 clients, every layout: one-trip q/s over two-phase", "ge", 1.00),
)


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    s = {(r["shards"], r["clients"]): r["one_over_two"] for r in run["summary"]}
    layouts = sorted({r["shards"] for r in run["summary"]})
    bad = 0
    impure = 0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            c = b["check"]
            bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += b["warm"]["not_200"]
            other = "two_phase" if b["arm"] == "one_trip" else "one_trip"
            impure += sum(r["paths"].get(other, 0) + r["paths"].get("stale", 0) for r in b["rows"])
    gains = [s[(n, 8)]["qps"] for n in layouts]
    return {
        "exact": bad,
        "paths_pure": impure,
        "qps_up_1": s[(1, 8)]["qps"],
        "qps_much_up_1": s[(1, 8)]["qps"],
        "qps_up_2": s[(2, 8)]["qps"],
        "qps_up_4": s[(4, 8)]["qps"],
        "gain_grows": sum(1 for a, b in itertools.pairwise(gains) if b < a),
        "p50_down_1_client": max(s[(n, 1)]["p50"] for n in layouts),
        "coord_cpu_down": max(s[(n, 8)]["coordinator_cpu_ms_per_query"] for n in layouts),
        "not_worse_32": min(s[(n, 32)]["qps"] for n in layouts),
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
