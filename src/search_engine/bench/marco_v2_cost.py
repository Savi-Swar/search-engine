"""What one BM25 query costs on an MS MARCO v2 index: per-query latency on one
thread and with every core busy, from a warm and from a cold page cache, with
the evaluator's work counters for each query.

    uv run python -m search_engine.bench.marco_v2_cost \\
        --index data/indexes/marco_v2_cost_build.idx --queries-dir data/msmarco_v2 \\
        --out marco_v2_cost

The queries are every query of the dev and dev2 files (judged or not), in file
order, at ``--k`` results. Each query's time and work come from
``InvertedIndex.profile_batch``: wall time inside Rust (query analysis,
postings, scoring, top-k) and the counters of the evaluator that ran. The
phases, in this order, each saved before the next starts:

* ``load``: the page cache is dropped first, so ``load`` reads the file from
  disk; ``load`` reads every posting once, which leaves most of the file
  cached (on the 50M index it read 4.72 GB of the 5.06 GB file, and the first
  warm pass read 0.33 GB more).
* ``one_thread_warm``: ``--rounds`` passes over all queries, one at a time.
* ``all_cores_warm``: ``--rounds`` passes with ``--threads`` threads, each
  calling ``profile_batch`` on every ``threads``-th query at once, so every
  query is timed while the other cores search; queries a second is all
  queries over the pass's wall time.
* ``one_thread_cold`` and ``all_cores_cold``: one pass each after
  ``release_pages`` (this process drops its mapping of the file's pages) and
  ``drop_caches`` (the kernel drops the page cache). Pages read by a query
  stay cached for the queries after it, so a cold pass gets warmer as it goes;
  the per-query times are kept in order.

Cold needs Linux and passwordless ``sudo`` (a GitHub runner has both); where
the drop fails the record says so (``cold: false``) and the cold phases are
not cold. Reads from disk are this process's ``read_bytes`` in
``/proc/self/io``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex
from search_engine.bench.evaluator_ab import (
    BASE,
    keep,
    paired_times,
    parse_arm,
    pearson,
    set_arm,
    tier_cost,
)
from search_engine.bench.index_scale import memory
from search_engine.bench.marco_v2_scale import SETS, load_queries
from search_engine.bench.util import machine

COUNTERS = (
    "terms",
    "postings_total",
    "postings_scored",
    "scored",
    "steps",
    "seeks",
    "postings_skipped",
    "doc_skips",
    "block_skips",
    "heap_pushes",
)
PCTS = (50, 90, 99, 99.9)


def proc_io() -> dict[str, int]:
    """This process's bytes read from storage and through read calls (Linux)."""
    try:
        text = Path("/proc/self/io").read_text()
    except OSError:
        return {}
    out = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in ("read_bytes", "rchar"):
            out[name] = int(value)
    return out


def cached_bytes() -> int | None:
    """The machine's page cache (``Cached`` in ``/proc/meminfo``)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            if name == "Cached":
                return int(rest.split()[0]) * 1024
    except OSError:
        pass
    return None


def drop_caches() -> dict[str, Any]:
    """Write back and drop the page cache (``sudo -n``); the return code, the
    stderr's last line, and the cache before and after."""
    before = cached_bytes()
    try:
        p = subprocess.run(
            ["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        rc, err = p.returncode, (p.stderr.strip().splitlines() or [""])[-1]
    except (OSError, subprocess.SubprocessError) as e:
        rc, err = None, str(e)
    return {"rc": rc, "stderr": err, "cached_before": before, "cached_after": cached_bytes()}


def go_cold(ix: InvertedIndex) -> dict[str, Any]:
    released = ix.release_pages()
    drop = drop_caches()
    return {
        "released": released,
        **drop,
        "cold": released and drop["rc"] == 0,
        "memory": memory(),
    }


def ms_summary(ns: list[int]) -> dict[str, Any]:
    """Milliseconds: mean, the percentiles in ``PCTS`` (nearest rank) and the max."""
    s = sorted(ns)
    n = len(s)
    out: dict[str, Any] = {"queries": n, "mean_ms": sum(s) / n / 1e6}
    for p in PCTS:
        rank = max(1, -(-p * n // 100))  # ceil(p * n / 100)
        out[f"p{p:g}_ms"] = s[int(rank) - 1] / 1e6
    out["max_ms"] = s[-1] / 1e6
    return out


def one_thread(ix: InvertedIndex, texts: list[str], k: int) -> dict[str, Any]:
    io0, c0, t0 = proc_io(), time.process_time(), time.perf_counter()
    rows = ix.profile_batch(texts, k=k, cpu=True)
    wall = time.perf_counter() - t0
    proc_cpu = time.process_time() - c0
    io1 = proc_io()
    return {
        "wall_s": wall,
        # each query's CPU on every thread it ran on (Rust's thread clocks),
        # and the whole process's over the pass (Python included), as a check
        "cpu_ns": [w.pop("cpu_ns") for _top, _ns, w in rows],
        "process_cpu_s": proc_cpu,
        "ns": [ns for _top, ns, _w in rows],
        "top": [top for top, _ns, _w in rows],
        "work": [w for _top, _ns, w in rows],
        "read_bytes": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
    }


def all_cores(ix: InvertedIndex, texts: list[str], k: int, threads: int) -> dict[str, Any]:
    """Every ``threads``-th query to each of ``threads`` threads, all at once
    (``profile_batch`` releases the GIL); the per-query results back in order."""
    slices = [list(range(i, len(texts), threads)) for i in range(threads)]
    io0, c0, t0 = proc_io(), time.process_time(), time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        parts = list(
            pool.map(lambda s: ix.profile_batch([texts[i] for i in s], k=k, cpu=True), slices)
        )
    wall = time.perf_counter() - t0
    proc_cpu = time.process_time() - c0
    io1 = proc_io()
    rows: list[Any] = [None] * len(texts)
    for s, part in zip(slices, parts, strict=True):
        for i, row in zip(s, part, strict=True):
            rows[i] = row
    return {
        "wall_s": wall,
        "qps": len(texts) / wall,
        "cpu_ns": [w.pop("cpu_ns") for _top, _ns, w in rows],
        "process_cpu_s": proc_cpu,
        "ns": [ns for _top, ns, _w in rows],
        "top": [top for top, _ns, _w in rows],
        "work": [w for _top, _ns, w in rows],
        "read_bytes": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
    }


def tail(ns: list[int], work: list[dict[str, int]]) -> dict[str, Any]:
    """Where the time goes: the share of all query time in the slowest 1% and
    10% of queries, their mean work against every query's, and how a query's
    time follows its postings."""
    order = sorted(range(len(ns)), key=lambda i: ns[i], reverse=True)
    total = sum(ns)

    def mean(idx: list[int], key: str) -> float:
        return sum(work[i][key] for i in idx) / len(idx)

    out: dict[str, Any] = {"all": {c: mean(order, c) for c in COUNTERS}}
    for share in (1, 10):
        top = order[: max(1, len(order) * share // 100)]
        out[f"slowest_{share}pct"] = {
            "queries": len(top),
            "share_of_time": sum(ns[i] for i in top) / total,
            **{c: mean(top, c) for c in COUNTERS},
        }
    xs = [float(n) for n in ns]
    for c in ("postings_total", "postings_scored", "terms"):
        out[f"pearson_ns_{c}"] = pearson(xs, [float(w[c]) for w in work])
    return out


def phase_record(r: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rec = {k: v for k, v in r.items() if k not in ("ns", "top", "work")}
    return {**rec, **ms_summary(r["ns"]), **(extra or {})}


def run(args: argparse.Namespace) -> dict[str, Any]:
    texts: list[str] = []
    qids: list[tuple[str, str]] = []
    for name, (qf, _rf) in SETS.items():
        for qid, text in load_queries(args.queries_dir / qf).items():
            qids.append((name, qid))
            texts.append(text)
    if args.max_queries:
        texts, qids = texts[: args.max_queries], qids[: args.max_queries]
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": "marco_v2_cost",
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        "index_file": str(args.index),
        "file_bytes": args.index.stat().st_size,
        "k": args.k,
        "threads": args.threads,
        "rounds": args.rounds,
        "queries": {name: sum(1 for n, _q in qids if n == name) for name in SETS},
        "phases": {},
    }
    raw: dict[str, Any] = {"set": [n for n, _q in qids], "qid": [q for _n, q in qids]}
    keep(args.out, payload, raw)

    # --- load from a cold page cache ---
    drop = drop_caches() if args.drop_caches else {"rc": None}
    io0, t0 = proc_io(), time.perf_counter()
    ix = InvertedIndex.load(str(args.index), k1=args.k1, b=args.b, lucene_norms=False)
    load_s = time.perf_counter() - t0
    io1 = proc_io()
    evaluator = "maxscore" if ix.maxscore else "block_max" if ix.block_max else "exhaustive"
    payload["index"] = {
        "docs": ix.num_docs,
        "terms": ix.num_terms,
        "postings": ix.num_postings,
        "is_mapped": ix.is_mapped,
        "is_packed": ix.is_packed,
        "evaluator": evaluator,
    }
    payload["phases"]["load"] = {
        "drop": drop,
        "cold": drop["rc"] == 0,
        "load_s": load_s,
        "read_bytes": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
        "memory": memory(),
    }
    payload["phase"] = "load"
    keep(args.out, payload, raw)

    first_top = None
    same = True

    def record(name: str, results: list[dict[str, Any]], extra: dict[str, Any]) -> None:
        nonlocal first_top, same
        for r in results:
            if first_top is None:
                first_top = r["top"]
            same = same and r["top"] == first_top
        works = [r["work"] for r in results]
        rounds = [phase_record(r) for r in results]
        best = min(range(len(results)), key=lambda i: results[i]["wall_s"])
        per_query = [
            sorted(r["ns"][i] for r in results)[len(results) // 2] for i in range(len(texts))
        ]
        payload["phases"][name] = {
            **extra,
            "rounds": rounds,
            "per_query_median": ms_summary(per_query),
            "tail": tail(per_query, works[0]),
            "work_same_every_round": all(w == works[0] for w in works),
            "fastest_round": best,
            "memory": memory(),
        }
        if "qps" in results[0]:
            qps = sorted(r["qps"] for r in results)
            payload["phases"][name]["qps_median"] = qps[len(qps) // 2]
        raw[name] = [r["ns"] for r in results]
        if "work" not in raw:
            raw["work"] = {c: [w[c] for w in works[0]] for c in COUNTERS}
            raw["path"] = [evaluator if w["terms"] else "none" for w in works[0]]
        payload["same_top_k_every_phase"] = same
        payload["phase"] = name
        keep(args.out, payload, raw)

    record(
        "one_thread_warm",
        [one_thread(ix, texts, args.k) for _ in range(args.rounds)],
        {"cold": False},
    )
    record(
        "all_cores_warm",
        [all_cores(ix, texts, args.k, args.threads) for _ in range(args.rounds)],
        {"cold": False},
    )
    c = go_cold(ix) if args.drop_caches else {"cold": False}
    record("one_thread_cold", [one_thread(ix, texts, args.k)], {"cold": c["cold"], "go_cold": c})
    c = go_cold(ix) if args.drop_caches else {"cold": False}
    record(
        "all_cores_cold",
        [all_cores(ix, texts, args.k, args.threads)],
        {"cold": c["cold"], "go_cold": c},
    )
    if args.arms:
        run_arms(ix, texts, args, payload, raw, first_top)
    payload["phase"] = "done"
    keep(args.out, payload, raw)
    return payload


# pivot_scan: the fused pivot (+fp) may count up to terms^2 more of it, nothing else
ARM_COUNTERS = (*COUNTERS, "range_skips", "block_checks", "pivot_scan", "ranges", "shares")


def run_arms(
    ix: InvertedIndex,
    texts: list[str],
    args: argparse.Namespace,
    payload: dict[str, Any],
    raw: dict[str, Any],
    base_top: list[Any] | None,
) -> None:
    """The evaluator arms on the same index and queries, warm. Plain MaxScore
    (``maxscore``) is the first arm. One thread: one rotation of the arms per
    round (round r starts at arm r), ``len(arms)`` rounds; then the same with
    every thread at once; then each other arm paired with plain MaxScore inside
    every query (base, arm, arm, base, swapping on every query), as
    ``evaluator_ab.paired_times``. Every arm's top-k is compared with plain
    MaxScore's from the warm phase on every pass. Saved after every pass."""
    arms = tuple(args.arms)
    if arms[0] != BASE:
        raise SystemExit(f"--arms must start with {BASE}")
    tiered = sorted({parse_arm(a)["tiers"] for a in arms} - {0})
    if len(tiered) > 1:
        # the cached tiers are rebuilt whenever the tier size changes
        raise SystemExit(f"--arms: one tier size at a time, not {tiered}")
    mid = [t for t in getattr(args, "mid_threads", None) or [] if 1 < t < args.threads]
    kinds: list[tuple[str, Any]] = [("one_thread", lambda: one_thread(ix, texts, args.k))]
    for t in mid:
        kinds.append((f"threads_{t}", lambda t=t: all_cores(ix, texts, args.k, t)))
    kinds.append(("all_cores", lambda: all_cores(ix, texts, args.k, args.threads)))
    payload["arms"] = {"order": list(arms), "paired": {}, "mid_threads": mid}
    raw["arms"] = {"work": {}, "paired": {}, "cpu": {}}
    for kind, _ in kinds:
        payload["arms"][kind] = {}
        raw["arms"][kind] = {}
        raw["arms"]["cpu"][kind] = {}
    if tiered:
        # built before any timed pass, and what that cost
        arm = next(a for a in arms if parse_arm(a)["tiers"])
        cost = tier_cost(ix, arm, texts[0], args.k)
        cost["bytes_over_index_file"] = cost["bytes"] / payload["file_bytes"]
        payload["arms"]["tiers"] = cost
        keep(args.out, payload, raw)
    n = len(arms)
    for kind, fn in kinds:
        for r in range(n):
            for arm in arms[r:] + arms[:r]:
                set_arm(ix, arm)
                res = fn()
                set_arm(ix, BASE)
                rec = payload["arms"][kind].setdefault(arm, {"passes": []})
                mism = sum(1 for a, b in zip(res["top"], base_top or [], strict=True) if a != b)
                rec["passes"].append(
                    {
                        "round": r,
                        "position": (arms[r:] + arms[:r]).index(arm),
                        "wall_s": res["wall_s"],
                        "qps": len(texts) / res["wall_s"],
                        "mismatches": mism,
                        "summary": ms_summary(res["ns"]),
                        "cpu_ms_per_query": sum(res["cpu_ns"]) / len(texts) / 1e6,
                        "process_cpu_ms_per_query": res["process_cpu_s"] * 1e3 / len(texts),
                    }
                )
                raw["arms"][kind].setdefault(arm, []).append(res["ns"])
                raw["arms"]["cpu"][kind].setdefault(arm, []).append(res["cpu_ns"])
                if arm not in raw["arms"]["work"]:
                    raw["arms"]["work"][arm] = {
                        c: [w.get(c, 0) for w in res["work"]] for c in ARM_COUNTERS
                    }
                payload["phase"] = f"arms_{kind}_{r}_{arm}"
                keep(args.out, payload, raw)
    for arm in arms[1:]:
        pt = paired_times(ix, texts, args.k, arm, 1, base_top or [])
        payload["arms"]["paired"][arm] = {"mismatches": pt["mismatches"]}
        raw["arms"]["paired"][arm] = {"ns": pt["ns"][0], "base_first": pt["base_first"][0]}
        payload["phase"] = f"arms_paired_{arm}"
        keep(args.out, payload, raw)


TARGET_QPS = 10_000
TARGET_P99_MS = 50.0


def summarize(run: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """What the README reads, computed from a finished run and its raw file:
    the cold pass against the warm one by query position, all cores against
    one thread, the tail by work counter, and the projection to the roadmap's
    10,000 queries a second at a p99 under 50 ms."""
    ph = run["phases"]
    n = len(raw["qid"])
    warm = [sorted(x)[len(x) // 2] for x in zip(*raw["one_thread_warm"], strict=True)]
    cold = raw["one_thread_cold"][0]
    by_position = {}
    for a, b in ((0, 100), (100, 1000), (1000, n)):
        if a >= n:  # a short run has no queries past its end
            continue
        by_position[f"{a}-{b}"] = sum(cold[a:b]) / sum(warm[a:b])
    one_qps = sorted(n / r["wall_s"] for r in ph["one_thread_warm"]["rounds"])
    one_qps_median = one_qps[len(one_qps) // 2]
    qps = ph["all_cores_warm"]["qps_median"]
    p99_loaded = ph["all_cores_warm"]["per_query_median"]["p99_ms"]
    work = raw["work"]
    order = sorted(range(n), key=lambda i: warm[i], reverse=True)

    def mean(idx: list[int], key: str) -> float:
        return sum(work[key][i] for i in idx) / len(idx)

    slow1 = order[: max(1, n // 100)]
    go = ph["one_thread_cold"]["go_cold"]
    # the noise for the cold numbers: each warm pass against the per-query median
    passes = [
        {
            "time_over_median": sum(p) / sum(warm),
            "first_100_over_median": sum(p[:100]) / sum(warm[:100]),
            "read_gb": r["read_bytes"] / 1e9,
        }
        for p, r in zip(raw["one_thread_warm"], ph["one_thread_warm"]["rounds"], strict=True)
    ]
    one_p99 = ph["one_thread_warm"]["per_query_median"]["p99_ms"]
    return {
        "queries": n,
        "cold": {
            "cache_before_gb": go["cached_before"] / 1e9 if "cached_before" in go else None,
            "cache_after_gb": go["cached_after"] / 1e9 if "cached_after" in go else None,
            "read_gb": ph["one_thread_cold"]["rounds"][0]["read_bytes"] / 1e9,
            "time_over_warm": sum(cold) / sum(warm),
            "time_over_warm_by_position": by_position,
            "warm_passes": passes,
        },
        "one_thread_qps": one_qps_median,
        "all_cores_qps": qps,
        "all_cores_over_one_thread": qps / one_qps_median,
        "threads": run["threads"],
        "tail": {
            "slowest_1pct_steps": mean(slow1, "steps"),
            "slowest_1pct_block_skips": mean(slow1, "block_skips"),
            "slowest_1pct_scored": mean(slow1, "scored"),
        },
        "projection": {
            "target_qps": TARGET_QPS,
            "target_p99_ms": TARGET_P99_MS,
            "replicas_for_target_qps": -(-TARGET_QPS // int(qps)),
            "p99_loaded_ms": p99_loaded,
            "p99_over_target": p99_loaded / TARGET_P99_MS,
            "p99_one_thread_ms": one_p99,
            "p99_one_thread_over_target": one_p99 / TARGET_P99_MS,
        },
    }


def main() -> None:
    if sys.argv[1:2] == ["summary"]:
        import gzip
        import json

        from search_engine.bench.evaluator_ab import RESULTS_DIR

        name = sys.argv[2] if len(sys.argv) > 2 else "marco_v2_cost"
        result = json.loads((RESULTS_DIR / f"{name}.json").read_text())
        with gzip.open(RESULTS_DIR / f"{name}_raw.json.gz") as f:
            raw = json.loads(f.read())
        path = RESULTS_DIR / f"{name}_summary.json"
        path.write_text(json.dumps(summarize(result, raw), indent=1) + "\n")
        print(path)
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--queries-dir", type=Path, required=True)
    ap.add_argument("--out", required=True, help="results/<out>.json")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=[],
        help="evaluator arms after the four phases, plain maxscore first (evaluator_ab syntax)",
    )
    ap.add_argument(
        "--mid-threads",
        type=int,
        nargs="*",
        default=[],
        help="with --arms: also pass the arms with this many threads at once (between 1 "
        "and --threads), a load between one client and every core",
    )
    ap.add_argument(
        "--no-drop-caches",
        dest="drop_caches",
        action="store_false",
        help="skip the page-cache drops (the cold phases are then not cold)",
    )
    out = run(ap.parse_args())
    for name in ("one_thread_warm", "all_cores_warm", "one_thread_cold", "all_cores_cold"):
        p = out["phases"][name]["per_query_median"]
        qps = out["phases"][name].get("qps_median")
        print(
            f"{name}: p50 {p['p50_ms']:.2f} ms, p99 {p['p99_ms']:.2f} ms"
            + (f", {qps:.0f} q/s" if qps else "")
        )


if __name__ == "__main__":
    main()
