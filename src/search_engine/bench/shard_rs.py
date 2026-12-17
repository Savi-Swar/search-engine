"""The compiled shard server against the Python one, across real processes.

    cargo build --release -p shard -p coordinator -p loadgen
    uv run python -m search_engine.bench.shard_rs nq --shards 1 2 4 \\
        --server-cpus 0-2 --client-cpus 3 --out shard_rs_nq

``bench/coord_rs.py`` put a compiled coordinator (``se-coordinator``) in front
of Python shards and left the shards with 97% of the busy server vCPUs. Each
Python shard request pays uvicorn, FastAPI and pydantic around a search that
runs in Rust; ``crates/shard`` (``se-shard``) answers the same ``/stats`` and
``/search`` from the same index file without them. This runs one
``se-coordinator`` on one runtime thread in front of two kinds of shards:

- ``py``: ``uvicorn search_engine.serve:app`` with ``SE_LEXICAL_INDEX``;
- ``rs``: ``se-shard`` over the same file, ``SE_SHARD_THREADS`` search threads.

Per shard count the blocks run py, rs, rs, py, each with fresh shards and a
fresh coordinator. Every block gets an untimed pass over every query and a
top-k check against one Python process over the whole corpus. Rows record the
coordinator's CPU from ``/proc``, its own count of queries by path
(``/health``), and the server side's CPU, so shard CPU per query is the server
side's CPU less the coordinator's over the queries the coordinator handled.

Single machine, multi-process: shards, the coordinator and the generator share
the machine's vCPUs.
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
from search_engine.bench.coord_ab import persist, warm
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row, row_values
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import DATA, Procs, build_indexes, check, wait_healthy

BINARY = loadgen.REPO / "target" / "release" / "se-shard"
ARMS = {"py": "python", "rs": "rust"}
ORDER = ("py", "rs", "rs", "py")
PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
TARGET_QPS = 10_000


def binary() -> Path:
    path = Path(os.environ.get("SE_SHARD", BINARY))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not built: cargo build --release -p shard")
    return path


def start_shard(sp: Procs, kind: str, index: Path, threads: int) -> str:
    """One shard process of ``kind`` over ``index``; its URL."""
    if kind == "rust":
        env = {"SE_LEXICAL_INDEX": str(index), "SE_SHARD_THREADS": str(threads)}
        return sp.start("se-shard", env, command=[str(binary())])
    return sp.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(index)})


def block(
    arm: str,
    order: int,
    indexes: list[Path],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
) -> dict:
    kind = ARMS[arm]
    with Procs(args.server_cpus) as sp:
        shards = [start_shard(sp, kind, p, args.shard_threads) for p in indexes]
        ready = max(wait_healthy(u) for u in shards)
        env = {"SE_SHARDS": ";".join(shards), "SE_COORD_ONE_TRIP": "1", "SE_COORD_THREADS": "1"}
        coord = sp.start("se-coordinator", env, command=[str(coordinator_binary())])
        wait_healthy(coord)
        pid = sp.procs[coord].pid
        out: dict = {"arm": arm, "order": order, "kind": kind, "shards_ready_s": ready}
        out["programs"] = [program(sp.procs[u].pid) for u in shards]
        out["coordinator_program"] = program(pid)
        out["warm"] = [warm(coord, queries, args.k)]
        out["check"] = [check(ref, coord, queries[: args.check], args.k)]
        rows = []
        for c in args.concurrency:
            r = coordinators_row([coord], [pid], queries, args, sp, c)
            lat = r["external_latency_ms"]
            print(
                f"  {arm} #{order} c={c}: {r['qps']:.0f} qps, "
                f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, errors {r['errors']}, "
                f"server vCPUs {r['server_cpu_cores']}",
                flush=True,
            )
            rows.append(r)
        out["rows"] = rows
        return out


def in_process(indexes: list[Path], queries: list[str], k: int) -> dict:
    """Each index searched in this process, one thread, one query at a time,
    with its own statistics (``profile_batch``): one untimed pass, then the
    thread CPU and steps per query of a second, summed over the indexes. What a
    layout's search costs outside any server, on an idle vCPU."""
    from search_engine._core import InvertedIndex

    cpu_ms = steps = 0.0
    each = []
    for path in indexes:
        ix = InvertedIndex.load(str(path))
        ix.profile_batch(queries, k, cpu=True)
        rows = ix.profile_batch(queries, k, cpu=True)
        c = sum(w["cpu_ns"] for _, _, w in rows) / len(rows) / 1e6
        s = sum(w["steps"] for _, _, w in rows) / len(rows)
        each.append({"index": path.name, "cpu_ms_per_query": c, "steps_per_query": s})
        cpu_ms, steps = cpu_ms + c, steps + s
        del ix
    return {"cpu_ms_per_query": cpu_ms, "steps_per_query": steps, "each": each}


def shard_values(r: dict) -> dict:
    """``coord_workers.row_values`` plus shard CPU per query: the server
    side's CPU less the coordinator's, over the queries the coordinator handled
    in the same window."""
    v = row_values(r)
    handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
    if r["server_cpu_s"] is None or r["coordinator_cpu_s"] is None or not handled:
        return {**v, "shard_cpu_ms_per_query": None, "qps_per_server_vcpu": None}
    shard_s = r["server_cpu_s"] - r["coordinator_cpu_s"]
    return {
        **v,
        "shard_cpu_ms_per_query": 1e3 * shard_s / handled,
        "qps_per_server_vcpu": r["qps"] / v["server_vcpus"] if v["server_vcpus"] else None,
    }


def summary(payload: dict) -> list[dict]:
    """Per layout and client count: each arm's median over its blocks of every
    row value, rs over py for q/s, p50, p99 and shard CPU per query, and the
    server vCPUs each arm would need for 10,000 q/s at its q/s per vCPU."""
    out = []
    for lay in payload["layouts"]:
        for c in payload["closed_loop"]["clients"]:
            row: dict = {"shards": lay["shards"], "clients": c}
            row["in_process_cpu_ms_per_query"] = lay.get("in_process", {}).get("cpu_ms_per_query")
            for arm in ARMS:
                vals = [
                    shard_values(next(r for r in b["rows"] if r["concurrency"] == c))
                    for b in lay["blocks"]
                    if b["arm"] == arm
                ]
                row[arm] = {
                    k: None
                    if not vals or any(v[k] is None for v in vals)
                    else statistics.median(v[k] for v in vals)
                    for k in (vals[0] if vals else {})
                }
                per = row[arm].get("qps_per_server_vcpu")
                row[arm]["vcpus_for_target"] = TARGET_QPS / per if per else None
            py, rs = row["py"], row["rs"]
            row["rs_over_py"] = {
                k: None
                if not py or not rs or py.get(k) in (None, 0) or rs.get(k) is None
                else rs[k] / py[k]
                for k in ("qps", "p50", "p99", "shard_cpu_ms_per_query")
            }
            out.append(row)
    return out


# The prediction's claims (results/shard_rs_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    ("exact", "every block agrees with one process, up to tie order", "eq", 0),
    ("paths_pure", "timed rows take no two-phase or stale query and fetch no statistics", "eq", 0),
    ("programs", "blocks whose shard processes ran another program than their arm's", "eq", 0),
    ("cpu_4", "4 shards, 8 clients: rs over py shard CPU per query", "le", 0.85),
    ("cpu_4_much", "4 shards, 8 clients: rs over py shard CPU per query", "le", 0.70),
    ("cpu_1", "1 shard, 8 clients: rs over py shard CPU per query", "le", 0.95),
    (
        "cpu_falls_with_shards",
        "8 clients: rs over py shard CPU per query, 4 shards over 1",
        "lt",
        1,
    ),
    ("split_cost_4", "in-process search CPU per query, 4 shards summed over 1", "ge", 1.20),
    ("qps_4", "4 shards, 8 clients: rs over py q/s", "ge", 1.15),
    ("qps_4_much", "4 shards, 8 clients: rs over py q/s", "ge", 1.40),
    ("qps_2", "2 shards, 8 clients: rs over py q/s", "ge", 1.10),
    ("qps_1", "1 shard, 8 clients: rs over py q/s", "ge", 1.03),
    ("qps_32_all", "32 clients, every layout: rs over py q/s, the smallest", "ge", 1.00),
    ("p99_8_all", "8 clients, every layout: rs over py p99, the largest", "le", 1.00),
    ("p99_target_4", "4 shards, 8 clients: rs p99 in ms (the row's 50 ms)", "lt", 50),
    ("vcpus_4", "4 shards, 8 clients: server vCPUs rs needs for 10,000 q/s", "le", 65),
)


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    layouts = sorted({r["shards"] for r in run["summary"]})
    bad = impure = wrong = 0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for c in b["check"]:
                bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += sum(w["not_200"] for w in b["warm"])
            for r in b["rows"]:
                impure += r["paths"]["two_phase"] + r["paths"]["stale"]
                impure += r["paths"]["stats_fetches"]
            want = "se-shard" if b["kind"] == "rust" else "python"
            wrong += any(not (p or "").lower().startswith(want) for p in b["programs"])
    at = s[(4, 8)]
    cpu = {n: s[(n, 8)]["rs_over_py"]["shard_cpu_ms_per_query"] for n in layouts}
    inproc = {lay["shards"]: lay["in_process"]["cpu_ms_per_query"] for lay in run["layouts"]}
    return {
        "exact": bad,
        "paths_pure": impure,
        "programs": wrong,
        "cpu_4": cpu[4],
        "cpu_4_much": cpu[4],
        "cpu_1": cpu[1],
        "cpu_falls_with_shards": cpu[4] / cpu[1],
        "split_cost_4": inproc[4] / inproc[1],
        "qps_4": at["rs_over_py"]["qps"],
        "qps_4_much": at["rs_over_py"]["qps"],
        "qps_2": s[(2, 8)]["rs_over_py"]["qps"],
        "qps_1": s[(1, 8)]["rs_over_py"]["qps"],
        "qps_32_all": min(s[(n, 32)]["rs_over_py"]["qps"] for n in layouts),
        "p99_8_all": max(s[(n, 8)]["rs_over_py"]["p99"] for n in layouts),
        "p99_target_4": at["rs"]["p99"],
        "vcpus_4": at["rs"]["vcpus_for_target"],
    }


def score(run: dict) -> list[dict]:
    values = claim_values(run)
    out = []
    for cid, what, op, bound in CLAIMS:
        v = values[cid]
        held = {"eq": v == bound, "ge": v >= bound, "le": v <= bound, "lt": v < bound}[op]
        out.append({"id": cid, "what": what, "value": v, "op": op, "bound": bound, "held": held})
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
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "shard_rs_nq", Path(rest[1]) if len(rest) > 1 else None)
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
    ap.add_argument("--shard-threads", type=int, default=3, help="SE_SHARD_THREADS of se-shard")
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default shard_rs_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"
    shard, coordinator = binary(), coordinator_binary()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"shard_rs_{args.dataset}"
    split = sorted({s for s in args.shards if s > 1})
    builds = build_indexes(docs, split, work)
    del docs
    out_name = args.out or f"shard_rs_{args.dataset}"
    layouts: list[dict] = []

    def rel(p: Path) -> str:
        return str(p.relative_to(loadgen.REPO)) if p.is_relative_to(loadgen.REPO) else str(p)

    def payload() -> dict:
        p = {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "single machine, multi-process: every shard, the coordinator and the "
            "load generator share this machine's vCPUs",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": {
                "py": "uvicorn search_engine.serve:app shards, SE_LEXICAL_INDEX",
                "rs": f"se-shard shards, SE_LEXICAL_INDEX, SE_SHARD_THREADS={args.shard_threads}",
            },
            "coordinator": "one se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1",
            "shard_binary": rel(shard),
            "coordinator_binary": rel(coordinator),
            "shard_threads": args.shard_threads,
            "order": list(ORDER),
            "in_process": "per layout, before its blocks: each shard index loaded in the "
            "driver and searched one query at a time on one thread with its own statistics, "
            "one untimed pass then thread CPU and steps per query, summed over the shards",
            "target_qps": TARGET_QPS,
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
            indexes = [work / f"{n}.idx" for n in names]
            lay: dict = {"shards": s, "blocks": []}
            lay["in_process"] = in_process(indexes, queries, args.k)
            layouts.append(lay)
            for order, arm in enumerate(ORDER):
                lay["blocks"].append(block(arm, order, indexes, ref, queries, args))
                persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
