"""A/B of two MaxScore settings in a serve process: CPU per query under load.

    uv run python -m search_engine.bench.served_ab nq --server-cpus 0-2 --client-cpus 3 \\
        --workers 3 --clients 1 32 --blocks 8 --seconds 30 --warmup 5 --out served_ab_nq

Builds one index, then runs ``--blocks`` server blocks. A block starts a fresh
server on that index (``--workers`` uvicorn workers pinned to
``--server-cpus``) with one arm's settings, waits until every worker has
loaded it, confirms the arm from ``/health``, warms it, and runs one
closed-loop row per client count with the compiled generator, counting the
server's CPU over the row from ``/proc``. The arms are plain MaxScore (``A``)
and the norm table with prefetch (``B``, ``SE_NORM_TABLE=1 SE_PREFETCH=8``).

Blocks come in pairs of one block per arm, in the order A B, B A, B A, A B,
so each arm leads half the pairs and a drift of the machine cannot favour
one. A pair's ratio is B's server CPU per query over A's, per client count;
the summary gives the ratio of every pair and its mean by which arm led.

Also recorded, not compared: each block's first search (on a fresh worker it
includes building the table), the resident memory of the server processes
after the load, the table's size and build time in this process, and whether
both arms returned the same hits for the first ``--check`` queries.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import httpx

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.evaluator_ab import norm_table_cost
from search_engine.bench.query_cost import served_row
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import (
    Procs,
    build_indexes,
    persist,
    wait_healthy,
    wait_ready_files,
)

BASE, NEW = "maxscore", "maxscore+nt+pf8"
ARM_ENV = {BASE: {}, NEW: {"SE_NORM_TABLE": "1", "SE_PREFETCH": "8"}}
EVALUATOR = {BASE: {"norm_table": False, "prefetch": 0}, NEW: {"norm_table": True, "prefetch": 8}}


def block_order(blocks: int) -> list[str]:
    """The arm of each block: pairs A B, B A, B A, A B, repeating, so each arm
    leads half the pairs of every four."""
    if blocks < 2 or blocks % 2:
        raise ValueError("--blocks must be an even number, at least 2")
    out: list[str] = []
    for pair in range(blocks // 2):
        out += [BASE, NEW] if pair % 4 in (0, 3) else [NEW, BASE]
    return out


def rss_bytes(pids: list[int]) -> int | None:
    """Resident memory of ``pids`` and all their descendants, from ``/proc``;
    None off Linux."""
    proc = Path("/proc")
    if not (proc / "self" / "status").exists():
        return None
    parent: dict[int, int] = {}
    rss: dict[int, int] = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            status = (d / "status").read_text()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        pid = int(d.name)
        parent[pid] = int(fields.get("PPid", "0"))
        rss[pid] = int(fields.get("VmRSS", "0 kB").split()[0]) * 1024
    wanted = set(pids)
    total = 0
    for pid, r in rss.items():
        p = pid
        while p and p not in wanted:
            p = parent.get(p, 0)
        if p:
            total += r
    return total


def hits_of(url: str, queries: list[str], k: int) -> list[list[tuple[str, float]]]:
    """The served hits of ``queries``, as (id, score) lists."""
    out = []
    with httpx.Client(timeout=60) as c:
        for q in queries:
            r = c.get(f"{url}/search", params={"q": q, "k": k, "mode": "bm25"})
            r.raise_for_status()
            out.append([(h["doc_id"], h["score"]) for h in r.json()["hits"]])
    return out


def summarize(blocks: list[dict], clients: list[int]) -> dict:
    """Pair consecutive blocks (one per arm) and give, per client count, B's
    server CPU per query over A's in every pair, the mean by which arm led,
    and the same for throughput (B's QPS over A's). ``arm_spread`` is each
    arm's highest CPU per query over its lowest across its own blocks: the
    noise a pair's ratio has to clear."""
    out: dict = {}
    for c in clients:
        pairs = []
        for i in range(0, len(blocks) - 1, 2):
            two = {b["arm"]: b for b in blocks[i : i + 2]}
            if set(two) != {BASE, NEW}:
                raise ValueError(f"blocks {i} and {i + 1} are not one of each arm")
            row = {
                arm: next(r for r in b["load"] if r["concurrency"] == c) for arm, b in two.items()
            }
            cpu_a = row[BASE]["server_cpu_ms_per_query"]
            cpu_b = row[NEW]["server_cpu_ms_per_query"]
            pairs.append(
                {
                    "first": blocks[i]["arm"],
                    "cpu_ms_per_query": {BASE: cpu_a, NEW: cpu_b},
                    "qps": {BASE: row[BASE]["qps"], NEW: row[NEW]["qps"]},
                    "cpu_ratio": cpu_b / cpu_a if cpu_a and cpu_b else None,
                    "qps_ratio": row[NEW]["qps"] / row[BASE]["qps"] if row[BASE]["qps"] else None,
                }
            )
        by_first: dict = {}
        for first in (BASE, NEW):
            mine = [p for p in pairs if p["first"] == first]
            cpu = [p["cpu_ratio"] for p in mine if p["cpu_ratio"] is not None]
            qps = [p["qps_ratio"] for p in mine if p["qps_ratio"] is not None]
            by_first[first] = {
                "pairs": len(mine),
                "cpu_ratio_mean": statistics.fmean(cpu) if cpu else None,
                "qps_ratio_mean": statistics.fmean(qps) if qps else None,
            }
        cpu_all = [p["cpu_ratio"] for p in pairs if p["cpu_ratio"] is not None]
        spread = {}
        for arm in (BASE, NEW):
            own = [p["cpu_ms_per_query"][arm] for p in pairs if p["cpu_ms_per_query"][arm]]
            spread[arm] = max(own) / min(own) if own else None
        out[f"c{c}"] = {
            "pairs": pairs,
            "by_first_arm": by_first,
            "arm_spread": spread,
            "cpu_ratio_mean": statistics.fmean(cpu_all) if cpu_all else None,
            "cpu_ratio_min": min(cpu_all) if cpu_all else None,
            "cpu_ratio_max": max(cpu_all) if cpu_all else None,
        }
    return out


def describe(summary: dict) -> list[str]:
    """One line per client count; CPU ratios read ``n/a`` where the server's
    CPU was not counted (off Linux)."""

    def f(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    out = []
    for c, s in summary.items():
        by = s["by_first_arm"]
        qps = [p["qps_ratio"] for p in s["pairs"] if p["qps_ratio"] is not None]
        out.append(
            f"{c}: server CPU per query, new over plain: mean {f(s['cpu_ratio_mean'])} "
            f"({f(s['cpu_ratio_min'])} to {f(s['cpu_ratio_max'])}); "
            f"plain first {f(by[BASE]['cpu_ratio_mean'])}, "
            f"new first {f(by[NEW]['cpu_ratio_mean'])}; "
            f"QPS ratio mean {f(statistics.fmean(qps) if qps else None)}"
        )
    return out


def run_stats(result: dict, clients: int, skip_pairs: int = 0) -> dict:
    """One run at one client count, from its blocks: the pairs' CPU ratios
    (mean, lowest, highest, and the mean by which arm led), the mean QPS
    ratio, each arm's spread, and each arm's means over its own blocks.
    ``skip_pairs`` sets the first pairs aside, to show what the run's first
    blocks contribute."""
    blocks = result["layouts"][2 * skip_pairs :]
    s = summarize(blocks, [clients])[f"c{clients}"]
    qps = [p["qps_ratio"] for p in s["pairs"] if p["qps_ratio"] is not None]
    arms = {}
    for arm in (BASE, NEW):
        rows = [
            next(r for r in b["load"] if r["concurrency"] == clients)
            for b in blocks
            if b["arm"] == arm
        ]
        cpu = [r["server_cpu_ms_per_query"] for r in rows if r["server_cpu_ms_per_query"]]
        lat = [r["external_latency_ms"] for r in rows if r.get("external_latency_ms")]
        arms[arm] = {
            "blocks": len(rows),
            "qps": statistics.fmean(r["qps"] for r in rows),
            "cpu_ms_per_query": statistics.fmean(cpu) if cpu else None,
            "p50_ms": statistics.fmean(x["p50"] for x in lat) if lat else None,
            "p99_ms": statistics.fmean(x["p99"] for x in lat) if lat else None,
        }
    return {
        "pairs": len(s["pairs"]),
        "cpu_ratio_mean": s["cpu_ratio_mean"],
        "cpu_ratio_min": s["cpu_ratio_min"],
        "cpu_ratio_max": s["cpu_ratio_max"],
        "cpu_ratio_by_first": {a: v["cpu_ratio_mean"] for a, v in s["by_first_arm"].items()},
        "pairs_by_first": {a: v["pairs"] for a, v in s["by_first_arm"].items()},
        "qps_ratio_mean": statistics.fmean(qps) if qps else None,
        "arm_spread": s["arm_spread"],
        "arms": arms,
    }


def arm_blocks(result: dict) -> dict:
    """What a block records once, by arm: the server processes' resident
    memory after the load (mean over the arm's blocks) and the first search
    on the fresh server (lowest, median, highest)."""
    out = {}
    for arm in (BASE, NEW):
        mine = [b for b in result["layouts"] if b["arm"] == arm]
        first = [b["first_search_ms"] for b in mine]
        out[arm] = {
            "blocks": len(mine),
            "rss_bytes_mean": statistics.fmean(b["server_rss_bytes"] for b in mine),
            "first_search_ms": {
                "min": min(first),
                "median": statistics.median(first),
                "max": max(first),
            },
        }
    return out


def l3_mib(lscpu: dict) -> float | None:
    """The L3 cache size in MiB from ``lscpu``'s line (``32 MiB (1 instance)``),
    or None when the line is missing or in another form."""
    m = re.match(r"\s*([0-9.]+)\s*(KiB|MiB|GiB)", str((lscpu or {}).get("L3 cache", "")))
    if not m:
        return None
    return float(m.group(1)) * {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}[m.group(2)]


def score_claims(result: dict) -> list[dict]:
    """The eight claims of ``results/served_ab_prediction.json``, scored from one
    run's payload. A claim whose number is missing (no CPU count, no L3 line)
    is not held, with ``value`` None."""
    c32, c1 = result["summary"]["c32"], result["summary"]["c1"]
    rows = [r for lay in result["layouts"] for r in lay["load"]]
    errors = sum(r["errors"] for r in rows)
    differing = result["hits_identical"]["differing"]
    by = {arm: v["cpu_ratio_mean"] for arm, v in c32["by_first_arm"].items()}
    ratios = [p["cpu_ratio"] for p in c32["pairs"]]
    qps = [p["qps_ratio"] for p in c32["pairs"]]
    qps_mean = statistics.fmean(qps) if qps and None not in qps else None
    mean32, mean1 = c32["cpu_ratio_mean"], c1["cpu_ratio_mean"]
    l3 = l3_mib(result["machine"].get("lscpu") or {})
    spread = c32["arm_spread"][BASE]
    if l3 is None or mean32 is None:
        cache = False
    elif l3 <= 64:
        cache = mean32 <= 0.90
    else:
        cache = 0.90 <= mean32 <= 0.97

    def claim(id_: str, held: bool, value: object) -> dict:
        return {"id": id_, "held": bool(held), "value": value}

    return [
        claim(
            "identical",
            differing == 0 and errors == 0,
            {"differing": differing, "generator_errors": errors},
        ),
        claim("cpu_c32_each_order", None not in by.values() and max(by.values()) <= 0.93, by),
        claim(
            "cpu_c32_every_pair",
            bool(ratios) and None not in ratios and max(ratios) < 1.0,
            {"min": c32["cpu_ratio_min"], "max": c32["cpu_ratio_max"]},
        ),
        claim("cpu_c32_mean", mean32 is not None and mean32 <= 0.96, mean32),
        claim("qps_c32", qps_mean is not None and qps_mean >= 1.04, qps_mean),
        claim("cpu_c1", mean1 is not None and mean1 <= 0.95, mean1),
        claim("cache_reading", cache, {"l3_mib": l3, "cpu_ratio_mean": mean32}),
        claim("noise_floor", spread is not None and spread <= 1.05, spread),
    ]


def score_repeat(result: dict) -> list[dict]:
    """The five expectations the addendum
    (``results/served_ab_prediction_addendum_2026_12_13.json``) set for the
    unscored repeat, from that run's payload."""
    first = {c["id"]: c for c in score_claims(result)}
    c32 = result["summary"]["c32"]
    mean = c32["cpu_ratio_mean"]
    by = first["cpu_c32_each_order"]["value"]
    without = run_stats(result, 32, skip_pairs=1)["cpu_ratio_by_first"]
    plain = [
        (next(r for r in b["load"] if r["concurrency"] == 32)["server_cpu_ms_per_query"], i)
        for i, b in enumerate(result["layouts"])
        if b["arm"] == BASE
    ]
    counted = [(cpu, i) for cpu, i in plain if cpu is not None]
    top = max(counted)[1] if counted else None

    def claim(id_: str, held: bool, value: object) -> dict:
        return {"id": id_, "held": bool(held), "value": value}

    return [
        claim("repeat_identical", first["identical"]["held"], first["identical"]["value"]),
        claim("repeat_mean", mean is not None and 0.91 <= mean <= 0.94, mean),
        claim("repeat_each_order", first["cpu_c32_each_order"]["held"], by),
        claim(
            "repeat_each_order_without_first_pair",
            None not in without.values() and max(without.values()) <= 0.93,
            without,
        ),
        claim("repeat_first_block", top == 0, {"most_expensive_plain_block": top}),
    ]


def decide(claims: list[dict]) -> str:
    """The prediction's decision rule, sentence by sentence. A missed noise
    floor asks for a repeat before anything else is read. The default is
    proposed only if ``identical`` and ``cpu_c32_each_order`` both hold; a pair
    that is not cheaper says the switches are not worth turning on for
    serving; if both of those apply the rule contradicts itself
    (``rule_conflicts``). "Opt-in, lever closed" is named only for a missed
    each-order claim with every pair cheaper and the mean held. Anything else
    is ``outside_the_rule``."""
    held = {c["id"]: c["held"] for c in claims}
    if not held["noise_floor"]:
        return "repeat"
    propose = held["identical"] and held["cpu_c32_each_order"]
    not_worth = not held["cpu_c32_every_pair"]
    if propose and not_worth:
        return "rule_conflicts"
    if propose:
        return "propose_default"
    if not_worth:
        return "not_worth_serving"
    if not held["cpu_c32_each_order"] and held["cpu_c32_mean"]:
        return "opt_in_lever_closed"
    return "outside_the_rule"


def run_block(
    arm: str,
    order: int,
    path: Path,
    work: Path,
    queries: list[str],
    args: argparse.Namespace,
) -> dict:
    ready_dir = work / f"ready-{order}"
    shutil.rmtree(ready_dir, ignore_errors=True)
    ready_dir.mkdir(parents=True)
    env = {
        "SE_LEXICAL_INDEX": str(path),
        "SE_EAGER_ENGINE": "1",
        "SE_READY_DIR": str(ready_dir),
        **ARM_ENV[arm],
    }
    # A block must not inherit the other arm's switches from this process.
    for name in ("SE_NORM_TABLE", "SE_PREFETCH"):
        env.setdefault(name, "")
    block: dict = {"arm": arm, "order": order, "workers": args.workers, "load": []}
    with Procs(args.server_cpus) as procs:
        url = procs.start("search_engine.serve:app", env, workers=args.workers)
        block["ready_s"] = wait_ready_files(ready_dir, args.workers)
        wait_healthy(url)
        block["evaluator"] = httpx.get(f"{url}/health", timeout=30).json().get("evaluator")
        if block["evaluator"] != EVALUATOR[arm]:
            raise RuntimeError(f"block {order} ({arm}) serves {block['evaluator']}")
        t0 = time.perf_counter()
        first = hits_of(url, queries[:1], args.k)
        block["first_search_ms"] = (time.perf_counter() - t0) * 1e3
        block["hits"] = first + hits_of(url, queries[1 : args.check], args.k)
        loadgen.run_closed(
            url, queries, "bm25", args.k, max(args.clients), args.warm, 0.0, cpus=args.client_cpus
        )
        for c in args.clients:
            row = served_row(url, queries, args, procs, c)
            block["load"].append(row)
            lat = row.get("external_latency_ms") or {}
            print(
                f"block {order} {arm} c={c}: {row['qps']:,.0f} qps, "
                f"server CPU {row['server_cpu_ms_per_query']} ms/query, "
                f"p50 {lat.get('p50')} p99 {lat.get('p99')} ms, errors {row.get('errors')}",
                flush=True,
            )
        block["server_rss_bytes"] = rss_bytes(procs.pids())
    return block


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--warmup", type=float, default=5.0, help="unmeasured start of every row")
    ap.add_argument(
        "--warm", type=float, default=10.0, help="unmeasured load before a block's rows"
    )
    ap.add_argument("--check", type=int, default=200, help="queries whose hits the arms must share")
    ap.add_argument("--server-cpus", default=None)
    ap.add_argument("--client-cpus", default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("data/served_ab"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"served_ab_{args.dataset}"
    arms = block_order(args.blocks)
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
        "arms": {"A": BASE, "B": NEW, "env": ARM_ENV},
        "block_arms": arms,
        "workers": args.workers,
        "clients": args.clients,
        "seconds": args.seconds,
        "warmup_s": args.warmup,
        "warm_s": args.warm,
        "server_cpus": args.server_cpus,
        "client_cpus": args.client_cpus,
        "builds": builds,
        "norm_table": None,
        "phase": "built",
        # the blocks, in the shape xproc_scale.persist counts generator errors in
        "layouts": [],
        "hits_identical": None,
        "summary": None,
    }
    persist(args.out, payload)

    ix = InvertedIndex.load(str(path))
    payload["norm_table"] = norm_table_cost(ix, (BASE, NEW), queries[0], args.k)
    del ix
    if args.client_cpus:
        os.sched_setaffinity(0, loadgen.cpu_set(args.client_cpus) & all_cpus)

    reference: list | None = None
    differing = 0
    for order, arm in enumerate(arms):
        block = run_block(arm, order, path, work, queries, args)
        hits = block.pop("hits")
        if reference is None:
            reference = hits
        else:
            differing += sum(a != b for a, b in zip(reference, hits, strict=True))
        payload["layouts"].append({"layout": f"block {order}: {arm}", **block})
        payload["hits_identical"] = {
            "queries": len(hits),
            "blocks_compared": order,
            "differing": differing,
        }
        payload["phase"] = f"block {order}"
        if order % 2:
            payload["summary"] = summarize(payload["layouts"], args.clients)
        persist(args.out, payload)
    payload["phase"] = "done"
    for line in describe(payload["summary"] or {}):
        print(line, flush=True)
    print(f"wrote {persist(args.out, payload)}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
