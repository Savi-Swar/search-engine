"""How a host's se-shard processes share its cores, across real processes.

    cargo build --release -p shard -p coordinator -p loadgen
    uv run python -m search_engine.bench.shard_place nq --coord-cpus 3 --client-cpus 3 \\
        --arms free=0-2:3 t1=0-2:1 core=0,2:3 one=0:3 --out shard_place_nq

``bench/shard_prof.py`` found a loaded 4-shard ``se-shard`` layout spending
about 1.4 times its in-process search CPU per query, with one client as with
eight, and the server around the search costing about 5%. That run cannot say
whether the excess is the four shard searches sharing the host's cores at the
same time, or the split itself: in process each quarter of the index is
searched over every query before the next quarter, so its hot data stays in the
caches, while a loaded layout touches all four quarters for every query.

This runs the same shards under several placements, each an arm
``name=cpus:threads``: the shard processes' taskset list and their
``SE_SHARD_THREADS``. With the default arms on a 4-vCPU runner (2 cores, vCPUs
0 and 1 on one, 2 and 3 on the other):

- ``free``: shards on vCPUs 0-2, 3 search threads each (``shard_prof``'s setup);
- ``t1``: the same vCPUs, 1 search thread each;
- ``core``: vCPUs 0 and 2, one hyperthread of each core, 3 threads each;
- ``one``: vCPU 0 alone, its sibling idle, so no two shard searches run at
  once.

The coordinator (one ``se-coordinator`` on one runtime thread) and the load
generator share ``--coord-cpus``/``--client-cpus`` (vCPU 3) in every arm, so the
arms differ only in where the shards run. Per layout the blocks run the arms in
order and then in reverse, each block with fresh shards and coordinator, an
untimed pass over every query (so the coordinator has every term's statistics
before the timed rows), a top-k check against one
process over the whole corpus, and one closed-loop row per client count. A block
records each shard process's allowed CPUs (``/proc/PID/status``), its program
and its search threads (``/health``), so the record shows the placement each
block really had.

Per layout an in-process stage searches the shards in this process on one
thread with the layout's summed statistics (what a coordinator sends), in two
orders: ``by_shard`` (each shard over every query, then the next shard, as
``shard_prof``) and ``by_query`` (every shard for one query, then the next
query, as a loaded layout touches them), in the order by_shard, by_query,
by_query, by_shard after one untimed pass. At one shard the two orders are the
same work, so their ratio there is the stage's own spread.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path

import httpx

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.coord_ab import error_counts, warm
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row
from search_engine.bench.shard_prof import summed_stats
from search_engine.bench.shard_rs import binary as shard_binary
from search_engine.bench.shard_rs import shard_values
from search_engine.bench.util import machine, save
from search_engine.bench.xproc_scale import DATA, Procs, build_indexes, check, wait_healthy

PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
DEFAULT_ARMS = ("free=0-2:3", "t1=0-2:1", "core=0,2:3", "one=0:3")
ORDERS = ("by_shard", "by_query", "by_query", "by_shard")


def parse_arm(text: str) -> tuple[str, str | None, int]:
    """``name=cpus:threads`` as (name, taskset list or None, search threads);
    an empty list leaves the shards unpinned."""
    name, _, rest = text.partition("=")
    cpus, _, threads = rest.rpartition(":")
    if not name or not threads:
        raise ValueError(f"an arm is name=cpus:threads, not {text!r}")
    return name, cpus or None, int(threads)


def block_order(arms: list[str], blocks: int) -> list[str]:
    """The arms in order, then in reverse, ``blocks`` times over in all: every
    arm runs ``blocks`` times and as often early as late."""
    out: list[str] = []
    for b in range(blocks):
        out += arms if b % 2 == 0 else arms[::-1]
    return out


def allowed_cpus(pid: int) -> str | None:
    """The CPUs process ``pid`` may run on (``Cpus_allowed_list``; Linux)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def search_threads(url: str) -> int | None:
    try:
        return httpx.get(f"{url}/health", timeout=10).json().get("search_threads")
    except (httpx.HTTPError, ValueError):
        return None


def misplaced(b: dict) -> int:
    """Shard processes of a block that did not run se-shard, on the arm's CPUs,
    with the arm's search threads. A pinned arm whose allowed list could not be
    read counts as misplaced."""
    bad = 0
    for prog, cpus, threads in zip(
        b["programs"], b["allowed_cpus"], b["search_threads"], strict=True
    ):
        bad += not (prog or "").lower().startswith("se-shard")
        bad += threads != b["threads"]
        if b["cpus"] is not None:
            bad += cpus is None or loadgen.cpu_set(cpus) != loadgen.cpu_set(b["cpus"])
    return bad


def block(
    arm: str,
    cpus: str | None,
    threads: int,
    order: int,
    indexes: list[Path],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
) -> dict:
    with Procs(args.coord_cpus) as sp:
        env = {"SE_SHARD_THREADS": str(threads)}
        shards = [
            sp.start(
                "se-shard",
                {**env, "SE_LEXICAL_INDEX": str(p)},
                cpus=cpus,
                command=[str(shard_binary())],
            )
            for p in indexes
        ]
        ready = max(wait_healthy(u) for u in shards)
        cenv = {"SE_SHARDS": ";".join(shards), "SE_COORD_ONE_TRIP": "1", "SE_COORD_THREADS": "1"}
        coord = sp.start("se-coordinator", cenv, command=[str(coordinator_binary())])
        wait_healthy(coord)
        pid = sp.procs[coord].pid
        shard_pids = [sp.procs[u].pid for u in shards]
        out: dict = {"arm": arm, "order": order, "cpus": cpus, "threads": threads}
        out["shards_ready_s"] = ready
        out["programs"] = [program(p) for p in shard_pids]
        out["allowed_cpus"] = [allowed_cpus(p) for p in shard_pids]
        out["search_threads"] = [search_threads(u) for u in shards]
        out["coordinator_program"] = program(pid)
        out["coordinator_allowed_cpus"] = allowed_cpus(pid)
        out["warm"] = [warm(coord, queries[: args.warm], args.k)]
        out["check"] = [check(ref, coord, queries[: args.check], args.k)]
        rows = []
        for c in args.clients:
            r = coordinators_row([coord], [pid], queries, args, sp, c)
            v = shard_values(r)
            print(
                f"  {len(indexes)} shard(s) {arm} #{order} c={c}: {r['qps']:.0f} qps, "
                f"p99 {v['p99'] or float('nan'):.1f} ms, shard CPU "
                f"{v['shard_cpu_ms_per_query'] or float('nan'):.3f} ms/query, errors {r['errors']}",
                flush=True,
            )
            rows.append(r)
        out["rows"] = rows
        return out


def in_process(indexes: list[Path], queries: list[str], k: int) -> dict:
    """The layout's shards searched in this process, one thread, with the
    summed statistics, in the two orders (``ORDERS``) after one untimed
    ``by_query`` pass: thread CPU and steps per query summed over the shards,
    each order's mean over its two passes."""
    from search_engine._core import InvertedIndex

    stats = summed_stats(indexes, queries)
    ixs = [InvertedIndex.load(str(p)) for p in indexes]

    def by_shard() -> tuple[float, float]:
        cpu = steps = 0.0
        for ix in ixs:
            rows = ix.profile_batch(queries, k, cpu=True, stats=stats)
            cpu += sum(w["cpu_ns"] for _, _, w in rows)
            steps += sum(w["steps"] for _, _, w in rows)
        return cpu / len(queries) / 1e6, steps / len(queries)

    def by_query() -> tuple[float, float]:
        cpu = steps = 0.0
        for q in queries:
            for ix in ixs:
                ((_, _, w),) = ix.profile_batch([q], k, cpu=True, stats=stats)
                cpu += w["cpu_ns"]
                steps += w["steps"]
        return cpu / len(queries) / 1e6, steps / len(queries)

    run = {"by_shard": by_shard, "by_query": by_query}
    by_query()
    passes = [
        {"order": o, **dict(zip(("cpu_ms_per_query", "steps_per_query"), run[o](), strict=True))}
        for o in ORDERS
    ]
    ixs.clear()
    out: dict = {"stats_docs": stats[0], "stats_terms": len(stats[2]), "passes": passes}
    for o in run:
        mine = [p for p in passes if p["order"] == o]
        out[o] = {
            "cpu_ms_per_query": statistics.fmean(p["cpu_ms_per_query"] for p in mine),
            "steps_per_query": statistics.fmean(p["steps_per_query"] for p in mine),
        }
    return out


def summary(payload: dict) -> list[dict]:
    """Per layout, arm and client count: the median over the arm's blocks of
    each row value (``shard_rs.shard_values``: q/s, p50, p99, server and shard
    vCPUs busy, shard CPU per query)."""
    out = []
    for lay in payload["layouts"]:
        for arm in payload["arms"]:
            for c in payload["clients"]:
                vals = [
                    shard_values(next(r for r in b["rows"] if r["concurrency"] == c))
                    for b in lay["blocks"]
                    if b["arm"] == arm["name"]
                ]
                row: dict = {
                    "shards": lay["shards"],
                    "arm": arm["name"],
                    "clients": c,
                    "blocks": len(vals),
                }
                for key in vals[0] if vals else ():
                    xs = [v[key] for v in vals]
                    row[key] = None if any(x is None for x in xs) else statistics.median(xs)
                out.append(row)
    return out


def ratios(run: dict) -> dict:
    """The comparisons the claims read: per arm and client count the shard CPU
    per query at the largest layout over the smallest (``split``), per layout
    and client count each arm over ``free`` (CPU per query and q/s), and per
    layout the in-process orders."""
    s = {(r["shards"], r["arm"], r["clients"]): r for r in run["summary"]}
    lo, hi = (
        min(lay["shards"] for lay in run["layouts"]),
        max(lay["shards"] for lay in run["layouts"]),
    )
    arms = [a["name"] for a in run["arms"]]

    def div(a: float | None, b: float | None) -> float | None:
        return None if a is None or not b else a / b

    out: dict = {"split": {}, "over_free": {}, "in_process": {}}
    for a in arms:
        for c in run["clients"]:
            cpu = [s.get((n, a, c), {}).get("shard_cpu_ms_per_query") for n in (hi, lo)]
            out["split"][f"{a}_{c}"] = div(*cpu)
            for n in (lo, hi):
                me, free = s.get((n, a, c), {}), s.get((n, "free", c), {})
                out["over_free"][f"{a}_{n}_{c}"] = {
                    k: div(me.get(k), free.get(k)) for k in ("shard_cpu_ms_per_query", "qps", "p99")
                }
    for lay in run["layouts"]:
        ip = lay.get("in_process")
        if ip:
            out["in_process"][lay["shards"]] = {
                "by_query_over_by_shard": div(
                    ip["by_query"]["cpu_ms_per_query"], ip["by_shard"]["cpu_ms_per_query"]
                ),
                "cpu_ms_per_query": {
                    o: ip[o]["cpu_ms_per_query"] for o in ("by_shard", "by_query")
                },
                "steps_per_query": ip["by_shard"]["steps_per_query"],
            }
    ips = out["in_process"]
    if lo in ips and hi in ips:
        out["in_process_split"] = {
            o: div(ips[hi]["cpu_ms_per_query"][o], ips[lo]["cpu_ms_per_query"][o])
            for o in ("by_shard", "by_query")
        }
        out["in_process_split"]["steps"] = div(
            ips[hi]["steps_per_query"], ips[lo]["steps_per_query"]
        )
    return out


# The prediction's claims (results/shard_place_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    (
        "exact",
        "every block agrees with one process up to tie order and answers every query",
        "eq",
        0,
    ),
    (
        "clean",
        "generator errors, two-phase or stale queries and statistics fetches in timed rows",
        "eq",
        0,
    ),
    ("placed", "shard processes not running se-shard on their arm's CPUs and threads", "eq", 0),
    ("split_free_1", "free, 1 client: shard CPU per query, 4 shards over 1", "ge", 1.40),
    ("split_free_8", "free, 8 clients: shard CPU per query, 4 shards over 1", "ge", 1.30),
    ("split_one_1", "one, 1 client: shard CPU per query, 4 shards over 1", "ge", 1.25),
    ("one_4_1", "4 shards, 1 client: one over free, shard CPU per query", "ge", 0.85),
    ("core_4_8", "4 shards, 8 clients: core over free, shard CPU per query", "ge", 0.90),
    ("t1_4_8_qps", "4 shards, 8 clients: t1 over free, q/s", "ge", 0.95),
    ("t1_1_8_qps", "1 shard, 8 clients: t1 over free, q/s", "le", 0.60),
    ("free_over_core_4_8_qps", "4 shards, 8 clients: free over core, q/s", "ge", 1.15),
    ("ip_by_query_split", "in process, by query: 4 shards over 1, CPU per query", "ge", 1.20),
    ("ip_by_shard_split", "in process, by shard: 4 shards over 1, CPU per query", "le", 1.10),
    ("ip_steps_split", "in process: 4 shards over 1, MaxScore steps per query", "ge", 1.20),
    ("ip_noise_1", "in process, 1 shard: by query over by shard, distance from 1", "le", 0.05),
    (
        "ip_locality",
        "in process: by query over by shard at 4 shards, over the same at 1 shard",
        "ge",
        1.10,
    ),
)


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    bad = dirty = wrong = 0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for c in b["check"]:
                bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += sum(w["not_200"] for w in b["warm"])
            for r in b["rows"]:
                dirty += (r.get("errors") or 0) + r["paths"]["two_phase"] + r["paths"]["stale"]
                dirty += r["paths"]["stats_fetches"]
            wrong += misplaced(b)
    q = ratios(run)
    of = q["over_free"]
    ip = q["in_process"]
    return {
        "exact": bad,
        "clean": dirty,
        "placed": wrong,
        "split_free_1": q["split"]["free_1"],
        "split_free_8": q["split"]["free_8"],
        "split_one_1": q["split"]["one_1"],
        "one_4_1": of["one_4_1"]["shard_cpu_ms_per_query"],
        "core_4_8": of["core_4_8"]["shard_cpu_ms_per_query"],
        "t1_4_8_qps": of["t1_4_8"]["qps"],
        "t1_1_8_qps": of["t1_1_8"]["qps"],
        "free_over_core_4_8_qps": 1 / of["core_4_8"]["qps"],
        "ip_by_query_split": q["in_process_split"]["by_query"],
        "ip_by_shard_split": q["in_process_split"]["by_shard"],
        "ip_steps_split": q["in_process_split"]["steps"],
        "ip_noise_1": abs(ip[1]["by_query_over_by_shard"] - 1),
        "ip_locality": ip[4]["by_query_over_by_shard"] / ip[1]["by_query_over_by_shard"],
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
    """Score ``results/NAME.json`` against the claims into
    ``NAME_outcome.json``, keeping the prose keys of an outcome already there."""
    results = results or loadgen.REPO / "results"
    run = json.loads((results / f"{name}.json").read_text())
    path = results / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(run)
    o: dict = {
        "run": f"results/{name}.json",
        "prediction": f"results/{name}_prediction.json",
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "claims": claims,
        "ratios": ratios(run),
        "summary": run["summary"],
    }
    for k in PROSE:
        if k in old:
            o[k] = old[k]
    path.write_text(json.dumps(o, indent=2) + "\n")
    return o


def persist(name: str, payload: dict) -> Path:
    """Save ``payload`` with its error counts, and copy it to ``SE_KEEP_DIR``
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


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "shard_place_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), help="name=cpus:threads")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--blocks", type=int, default=2, help="blocks per arm and layout")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--warmup", type=float, default=2)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--warm", type=int, help="queries in each block's untimed pass (default: all)")
    ap.add_argument("--no-in-process", action="store_true")
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default shard_place_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument(
        "--coord-cpus", help="taskset list for the coordinator and the reference process"
    )
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"
    args.concurrency = args.clients
    arms = [dict(zip(("name", "cpus", "threads"), parse_arm(a), strict=True)) for a in args.arms]
    if "free" not in {a["name"] for a in arms}:
        raise SystemExit("one arm must be named free: the others are compared with it")
    by_name = {a["name"]: a for a in arms}
    shard, coordinator = shard_binary(), coordinator_binary()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"shard_place_{args.dataset}"
    args.work_dir = work
    builds = build_indexes(docs, sorted({s for s in args.shards if s > 1}), work)
    del docs
    out_name = args.out = args.out or f"shard_place_{args.dataset}"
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
            "arms": arms,
            "block_order": block_order([a["name"] for a in arms], args.blocks),
            "coordinator": "one se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1",
            "shard_binary": rel(shard),
            "coordinator_binary": rel(coordinator),
            "build": os.environ.get("SE_BUILD_NOTE", "unknown"),
            "clients": args.clients,
            "closed_loop": {"seconds": args.seconds, "warmup_s": args.warmup},
            "warm_queries": len(queries[: args.warm]),
            "generator": args.generator,
            "generator_threads": args.gen_threads,
            "coord_cpus": args.coord_cpus,
            "client_cpus": args.client_cpus,
            "builds": builds,
            "layouts": layouts,
        }
        p["summary"] = summary(p)
        return p

    with Procs(args.coord_cpus) as ref_procs:
        ref = ref_procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")}
        )
        wait_healthy(ref)
        for s in args.shards:
            names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
            indexes = [work / f"{n}.idx" for n in names]
            lay: dict = {"shards": s, "blocks": []}
            if not args.no_in_process:
                lay["in_process"] = in_process(indexes, queries, args.k)
                print(f"{s} shard(s) in process: {lay['in_process']}", flush=True)
            layouts.append(lay)
            persist(out_name, payload())
            for order, name in enumerate(block_order([a["name"] for a in arms], args.blocks)):
                a = by_name[name]
                lay["blocks"].append(
                    block(name, a["cpus"], a["threads"], order, indexes, ref, queries, args)
                )
                persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
