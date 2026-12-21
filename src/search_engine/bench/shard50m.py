"""The Distributed index row at 50M: one client's p99 through 4 shards.

    cargo build --release -p shard -p coordinator -p loadgen
    uv run python -m search_engine.bench.shard50m            # a runner job
    uv run python -m search_engine.bench.shard50m outcome    # score it

MS MARCO v2's first 50M passages (non-commercial research terms: no passage
text or index leaves the run) cut into ``--shards`` contiguous ranges in file
order, one ``se-shard`` process each, behind ``se-coordinator``, against the
same coordinator over one ``se-shard`` holding the whole index. The plan and
its memory estimate are in DESIGN.md section 9 ("Plan: the sharded 50M p99").

Build: one worker process per shard at once, each fetching only the tar
members its range touches and writing parts of ``--part-docs`` passages;
shard j's parts merge into its file and all parts merged in order give the
whole index (the same file one serial parts build writes, by the merge
invariant, when the shard size is a multiple of the part size).

Arms, three coordinators over the same server processes:

- ``W``: the whole index in one ``se-shard``;
- ``S1``: the shards, every one at once (``SE_COORD_LEAD=0``);
- ``S2``: the shards in two rounds (``SE_COORD_LEAD=1``).

Every coordinator gets an untimed pass over every query. The one-client pass
then sends each query to the three, one request at a time, in a mirrored
order rotated per query (``pass_order``), so each arm is timed twice per query
and the paired ratios come from the same moment; every answer is checked
against ``W``'s and ``W``'s against the in-process search. Then closed-loop
rows at ``--clients`` per arm in two rounds (forward, then back). The JSON is
written after every phase and every ``--save-every`` queries.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import itertools
import json
import math
import os
import shutil
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import httpx

from search_engine import InvertedIndex
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import Sampler, disk, file_sha256, memory, phase
from search_engine.bench.marco_v2_scale import (
    BASE,
    SETS,
    TAR_URL,
    fetch_member,
    load_qrels,
    load_queries,
    members,
)
from search_engine.bench.shard_rs import binary as shard_binary
from search_engine.bench.util import RESULTS_DIR, machine
from search_engine.bench.xproc_scale import Procs, same_results, same_up_to_ties, wait_healthy
from search_engine.parts import write_parts

ARMS = ("W", "S1", "S2")
LEAD = {"W": "0", "S1": "0", "S2": "1"}
NAME = "shard50m"
EVALUATOR_ENV = {"SE_NORM_TABLE": "1", "SE_PREFETCH": "8"}

# (id, what, op, bound); the decisive ones are exact and s1_p99_ms
CLAIMS = [
    (
        "exact",
        "answers not equal up to tied scores: S1 and S2 against W, W against in-process",
        "eq",
        0,
    ),
    ("queries", "dev and dev2 queries with a judged passage in the 50M prefix", "eq", 8184),
    ("shard_docs", "summed |passages - 12.5M| over the shards", "eq", 0),
    ("s1_p99_ms", "one client's p99 through 4 shards, one round (the row's target)", "lt", 50.0),
    ("s1_over_w_p99", "S1's one-client p99 over W's", "le", 0.65),
    ("s1_over_w_median_paired", "median over queries of S1's time over W's", "le", 0.7),
    ("w_p99_ms", "W's one-client p99", "le", 140.0),
    ("s2_over_s1_p99", "S2's one-client p99 over S1's (two rounds lengthen the path)", "ge", 1.0),
    ("p99_repeat", "|S1's p99 from first timings over from second timings - 1|", "le", 0.1),
    ("major_faults", "major faults of the servers during the one-client pass", "le", 100),
    ("build_wall_s", "the parallel shard builds, wall seconds", "le", 700.0),
]
OPS = {
    "eq": lambda v, b: v == b,
    "le": lambda v, b: v <= b,
    "lt": lambda v, b: v < b,
    "ge": lambda v, b: v >= b,
}


# ---------------------------------------------------------------- the build


def file_counts(path: Path) -> dict[str, int]:
    """Passages per tar member: a JSON mapping, or a ``marco_v2_scale`` run's
    ``corpus.passages_by_file``."""
    d = json.loads(path.read_text())
    return d["corpus"]["passages_by_file"] if "corpus" in d else d


def plan_bounds(
    files: list[dict[str, Any]], counts: dict[str, int], bounds: list[tuple[int, int]]
) -> list[list[dict[str, Any]]]:
    """Per range ``[lo, hi)`` of the passage stream, the members it reads in
    order with ``skip`` (lines before the range) and ``take`` (its lines) and
    ``to_end`` (the range reaches the member's last line, so the worker can
    check the member's count). Ranges must be in order and not overlap."""
    if any(lo >= hi for lo, hi in bounds) or any(
        a[1] > b[0] for a, b in itertools.pairwise(bounds)
    ):
        raise ValueError(f"ranges out of order or empty: {bounds}")
    total = bounds[-1][1] if bounds else 0
    plan: list[list[dict[str, Any]]] = [[] for _ in bounds]
    start = 0
    for m in files:
        n = counts.get(m["name"])
        if n is None:
            break
        for j, (lo, hi) in enumerate(bounds):
            a, b = max(lo, start), min(hi, start + n)
            if a < b:
                plan[j].append(
                    {"member": m, "skip": a - start, "take": b - a, "to_end": b - start == n}
                )
        start += n
        if start >= total:
            break
    if start < total:
        raise ValueError(f"the counted members hold {start} passages, under {total}")
    return plan


def plan_ranges(
    files: list[dict[str, Any]], counts: dict[str, int], shards: int, total: int
) -> list[list[dict[str, Any]]]:
    """``plan_bounds`` for ``shards`` equal ranges of the first ``total``
    passages: shard j holds passages ``total // shards * j`` up to the next
    shard's first."""
    if total % shards:
        raise ValueError(f"{total} passages do not split into {shards} equal shards")
    size = total // shards
    return plan_bounds(files, counts, [(j * size, (j + 1) * size) for j in range(shards)])


def shard_docs(plan: list[dict[str, Any]], data: Path, src: str | Path, stats: dict[str, Any]):
    """(pid, passage) of one shard's plan; fetches each member, checks a member
    read to its end holds the counted lines, and deletes it once read."""
    for step in plan:
        m, skip, take = step["member"], step["skip"], step["take"]
        dest = data / m["name"]
        t = time.perf_counter()
        fetch_member(src, m, dest)
        stats["fetch_s"] += time.perf_counter() - t
        n = taken = 0
        with gzip.open(dest, "rt", encoding="utf-8") as f:
            for line in f:
                if n >= skip + take and not step["to_end"]:
                    break
                if n >= skip and taken < take:
                    rec = json.loads(line)
                    taken += 1
                    yield rec["pid"], rec["passage"]
                n += 1
        if taken != take or (step["to_end"] and n != skip + take):
            raise ValueError(f"{m['name']}: read {n} lines, took {taken} of {take}")
        stats["members"].append({"name": m["name"], "skip": skip, "take": take, "lines": n})
        dest.unlink()


def build_shard(
    j: int, plan: list[dict[str, Any]], src: str, data: str, work: str, part_docs: int
) -> dict[str, Any]:
    """One worker: shard ``j``'s parts. Runs in its own process."""
    source: str | Path = Path(src) if os.path.exists(src) else src
    stats: dict[str, Any] = {"shard": j, "fetch_s": 0.0, "members": []}
    t0, c0 = time.perf_counter(), time.process_time()
    parts: list[dict[str, Any]] = []
    paths = write_parts(
        shard_docs(plan, Path(data) / f"w{j}", source, stats),
        Path(work) / f"shard{j}",
        part_docs,
        on_part=lambda p: parts.append({k: v for k, v in p.items() if k != "path"}),
    )
    return {
        **stats,
        "parts": [str(p) for p in paths],
        "part_records": parts,
        "docs": sum(p["docs"] for p in parts),
        "wall_s": time.perf_counter() - t0,
        "cpu_s": time.process_time() - c0,
        "peak_rss_bytes": memory().get("peak_rss_bytes"),
    }


# ----------------------------------------------------------- the servers


def proc_faults(pid: int) -> dict[str, int] | None:
    """Major and minor page faults of ``pid`` so far, and its resident memory
    split (Linux ``/proc``; None elsewhere)."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    out = {"minflt": int(f[7]), "majflt": int(f[9])}
    for line in status.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "RssAnon", "RssFile"):
            out[key] = int(rest.split()[0]) * 1024
    return out


def snapshot(pids: dict[str, int]) -> dict[str, Any]:
    return {name: proc_faults(pid) for name, pid in pids.items()}


def fault_delta(a: dict[str, Any], b: dict[str, Any], key: str = "majflt") -> int | None:
    if any(a[n] is None or b[n] is None for n in a):
        return None
    return sum(b[n][key] - a[n][key] for n in a)


def start_coordinator(sp: Procs, shards: list[str], arm: str) -> str:
    env = {
        "SE_SHARDS": ";".join(shards),
        "SE_COORD_ONE_TRIP": "1",
        "SE_COORD_THREADS": "1",
        "SE_COORD_LEAD": LEAD[arm],
    }
    return sp.start("se-coordinator", env, command=[str(coordinator_binary())])


def warm_all(url: str, queries: list[str], k: int, threads: int) -> dict[str, Any]:
    """Every query once through ``url`` on ``threads`` clients, untimed."""
    bad = [0] * threads

    def run(i: int) -> None:
        with httpx.Client(timeout=120) as c:
            for q in queries[i::threads]:
                bad[i] += c.get(f"{url}/search", params={"q": q, "k": k}).status_code != 200

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(threads)))
    return {"queries": len(queries), "not_200": sum(bad), "seconds": time.perf_counter() - t0}


def pass_order(i: int, arms: tuple[str, ...] = ARMS) -> list[str]:
    """Query ``i``'s request order: the arms rotated by ``i``, then mirrored."""
    r = i % len(arms)
    first = list(arms[r:] + arms[:r])
    return first + first[::-1]


def as_hits(pairs: list[tuple[str, float]]) -> list[dict[str, Any]]:
    return [{"doc_id": d, "score": s} for d, s in pairs]


def one_client(
    urls: dict[str, str],
    queries: list[str],
    ref: list[list[tuple[str, float]]],
    k: int,
    save: Any,
    every: int,
) -> dict[str, Any]:
    """The paired one-client pass. ``ms[arm][i]`` holds query i's two times."""
    ms: dict[str, list[list[float]]] = {a: [] for a in urls}
    check = {
        "identical_to_w": {a: 0 for a in urls if a != "W"},
        "not_equal_to_w": {a: 0 for a in urls if a != "W"},
        "w_identical_to_in_process": 0,
        "w_not_equal_to_in_process": 0,
        "not_200": 0,
    }
    clients = {a: httpx.Client(timeout=120) for a in urls}
    try:
        for i, q in enumerate(queries):
            times: dict[str, list[float]] = {a: [] for a in urls}
            hits: dict[str, list[dict[str, Any]]] = {}
            for a in pass_order(i, tuple(urls)):
                t0 = time.perf_counter_ns()
                r = clients[a].get(f"{urls[a]}/search", params={"q": q, "k": k})
                body = r.text
                times[a].append((time.perf_counter_ns() - t0) / 1e6)
                if r.status_code != 200:
                    check["not_200"] += 1
                    continue
                hits.setdefault(a, json.loads(body)["hits"])
            for a in urls:
                ms[a].append(times[a])
            w = hits.get("W", [])
            want = as_hits(ref[i])
            check["w_identical_to_in_process"] += same_results(w, want, tol=0.0)
            check["w_not_equal_to_in_process"] += not same_up_to_ties(w, want, tol=0.0)
            for a in check["identical_to_w"]:
                got = hits.get(a, [])
                check["identical_to_w"][a] += same_results(got, w, tol=0.0)
                check["not_equal_to_w"][a] += not same_up_to_ties(got, w, tol=0.0)
            if (i + 1) % every == 0:
                save({"done": i + 1, "check": check}, ms)
    finally:
        for c in clients.values():
            c.close()
    return {"done": len(queries), "check": check, "ms": ms}


def pct(xs: list[float], q: float) -> float:
    """The ``q``-th percentile by nearest rank, as ``marco_v2_cost.ms_summary``."""
    s = sorted(xs)
    rank = max(1, math.ceil(q * len(s) / 100))
    return s[rank - 1]


def summarize_pass(ms: dict[str, list[list[float]]]) -> dict[str, Any]:
    """Per arm: each query's time is the mean of its two; p50, p99, p99.9,
    mean, and p99 of the first and of the second timings alone. Paired: per
    query each arm over W, median and the 99th percentile."""
    out: dict[str, Any] = {"arms": {}, "paired": {}}
    per = {a: [sum(t) / len(t) for t in v] for a, v in ms.items()}
    for a, v in ms.items():
        out["arms"][a] = {
            "queries": len(v),
            "p50_ms": pct(per[a], 50),
            "p99_ms": pct(per[a], 99),
            "p99.9_ms": pct(per[a], 99.9),
            "mean_ms": statistics.fmean(per[a]),
            "p99_first_ms": pct([t[0] for t in v], 99),
            "p99_second_ms": pct([t[-1] for t in v], 99),
        }
    for a in ms:
        if a == "W":
            continue
        r = [x / w for x, w in zip(per[a], per["W"], strict=True)]
        out["paired"][a] = {
            "median_ratio_to_w": statistics.median(r),
            "p99_ratio_to_w": out["arms"][a]["p99_ms"] / out["arms"]["W"]["p99_ms"],
            "p50_ratio_to_w": out["arms"][a]["p50_ms"] / out["arms"]["W"]["p50_ms"],
        }
    return out


# ---------------------------------------------------------------- the run


def kept_queries(
    ix: InvertedIndex, data: Path, queries_dir: Path | None
) -> list[tuple[str, str, str]]:
    """(set, qid, text) of dev and dev2 queries with a judged passage in the
    index, by set then qid as ``marco_v2_scale`` keeps them."""
    out = []
    for name, (qf, rf) in SETS.items():
        paths = []
        for f in (qf, rf):
            p = (queries_dir or data) / f
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(BASE + f, p.with_name(f + ".part"))
                p.with_name(f + ".part").replace(p)
            paths.append(p)
        qs, qrels = load_queries(paths[0]), load_qrels(paths[1])
        kept = sorted(
            (q for q, ps in qrels.items() if q in qs and any(ix.contains(p) for p in ps)),
            key=int,
        )
        out += [(name, q, qs[q]) for q in kept]
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    data, work = args.data_root, args.work_dir
    src: str | Path = args.tar or TAR_URL
    watched = [p for p in (Path("/"), Path.cwd()) if p.exists()] + [data, work]
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": NAME,
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        "cpus": os.cpu_count(),
        "limit": args.limit,
        "shards": args.shards,
        "part_docs": args.part_docs,
        "k": args.k,
        "split": "contiguous ranges in file order",
        "arms": {
            "W": "se-coordinator over one se-shard holding the whole index",
            "S1": "se-coordinator over the shards, every shard at once",
            "S2": "se-coordinator over the shards, SE_COORD_LEAD=1: shard 0, then the rest floored",
        },
        "servers": f"se-shard, SE_SHARD_THREADS={args.shard_threads}, "
        + ", ".join(f"{k}={v}" for k, v in EVALUATOR_ENV.items()),
        "coordinator": "se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1",
        "pinning": "none: every process may run on every vCPU",
        "memory": {"start": memory()},
        "disk": {"start": disk(watched)},
        "phases": {},
    }
    raw: dict[str, Any] = {}
    save = lambda: keep(args.out, payload, raw)  # noqa: E731
    save()

    # --- plan and build the shards' parts in parallel ---
    table = [m for m in members(src) if m["name"].endswith(".gz")]
    counts = file_counts(args.counts)
    plan = plan_ranges(table, counts, args.shards, args.limit)
    payload["plan"] = [
        [{"name": s["member"]["name"], "skip": s["skip"], "take": s["take"]} for s in p]
        for p in plan
    ]
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pool_ = ProcessPoolExecutor(args.shards, mp_context=get_context("spawn"))
    with Sampler(read=lambda: {}) as sampler, pool_ as pool:
        futs = [
            pool.submit(build_shard, j, plan[j], str(src), str(data), str(work), args.part_docs)
            for j in range(args.shards)
        ]
        workers = [f.result() for f in futs]
    payload["phases"]["build"] = {
        "wall_s": time.perf_counter() - t0,
        "workers": [{k: v for k, v in w.items() if k != "parts"} for w in workers],
        **sampler.summary(),
    }
    payload["shard_docs"] = [w["docs"] for w in workers]
    payload["phase"] = "built"
    payload["disk"]["built"] = disk(watched)
    save()

    # --- merge each shard, then the whole index from every part in order ---
    files = [work / f"s{args.shards}_{j}.idx" for j in range(args.shards)]
    merges = []
    for j, w in enumerate(workers):
        st, ph = phase(lambda w=w, j=j: InvertedIndex.merge_files(w["parts"], str(files[j])))
        merges.append({**st, **ph, "file_bytes": files[j].stat().st_size})
    whole = work / "whole.idx"
    with Sampler() as sampler:
        st, ph = phase(
            lambda: InvertedIndex.merge_files([p for w in workers for p in w["parts"]], str(whole))
        )
    payload["phases"]["merge_shards"] = merges
    payload["phases"]["merge_whole"] = {**st, **ph, **sampler.summary()}
    payload["whole"] = {"file_bytes": whole.stat().st_size, "sha256": file_sha256(whole)}
    for w in workers:
        shutil.rmtree(work / f"shard{w['shard']}", ignore_errors=True)
    shutil.rmtree(data, ignore_errors=True)
    payload["phase"] = "merged"
    payload["disk"]["merged"] = disk(watched)
    save()

    # --- the queries and the in-process reference, then drop the index ---
    gc.collect()
    ix, payload["phases"]["load"] = phase(lambda: InvertedIndex.load(str(whole)))
    kept = kept_queries(ix, args.queries_root, args.queries_dir)
    if args.max_queries:
        kept = kept[: args.max_queries]
    texts = [t for _s, _q, t in kept]
    payload["queries"] = {name: sum(s == name for s, _q, _t in kept) for name in SETS}
    ref, payload["phases"]["reference"] = phase(lambda ix=ix: ix.search_batch(texts, k=args.k))
    raw["qid"] = [f"{s}:{q}" for s, q, _t in kept]
    del ix
    gc.collect()
    payload["memory"]["after_reference"] = memory()
    payload["phase"] = "reference"
    save()

    # --- servers and coordinators ---
    with Procs(None) as sp:
        env = {"SE_SHARD_THREADS": str(args.shard_threads), **EVALUATOR_ENV}
        t = time.perf_counter()
        w_url = sp.start(
            "se-shard", {"SE_LEXICAL_INDEX": str(whole), **env}, command=[str(shard_binary())]
        )
        s_urls = [
            sp.start("se-shard", {"SE_LEXICAL_INDEX": str(p), **env}, command=[str(shard_binary())])
            for p in files
        ]
        ready = [wait_healthy(u, timeout=600) for u in [w_url, *s_urls]]
        coords = {
            "W": start_coordinator(sp, [w_url], "W"),
            "S1": start_coordinator(sp, s_urls, "S1"),
            "S2": start_coordinator(sp, s_urls, "S2"),
        }
        for u in coords.values():
            wait_healthy(u)
        pids = {"whole": sp.procs[w_url].pid}
        pids.update({f"shard{j}": sp.procs[u].pid for j, u in enumerate(s_urls)})
        cpids = {a: sp.procs[u].pid for a, u in coords.items()}
        payload["servers_started"] = {
            "seconds": time.perf_counter() - t,
            "ready_s": ready,
            "programs": {n: program(p) for n, p in {**pids, **cpids}.items()},
            "lead": {
                a: httpx.get(f"{u}/health", timeout=30).json().get("lead")
                for a, u in coords.items()
            },
            "memory": snapshot(pids),
        }
        payload["phase"] = "servers"
        save()

        payload["warm"] = {
            a: warm_all(u, texts, args.k, args.warm_threads) for a, u in coords.items()
        }
        payload["phase"] = "warm"
        save()

        before = snapshot(pids)

        def save_pass(state: dict[str, Any], ms: dict[str, list[list[float]]]) -> None:
            payload["one_client"] = {**state, "partial": True}
            raw["ms"] = ms
            save()

        with Sampler(read=lambda: {}) as sampler:
            got = one_client(coords, texts, ref, args.k, save_pass, args.save_every)
        after = snapshot(pids)
        raw["ms"] = got["ms"]
        payload["one_client"] = {
            "done": got["done"],
            "check": got["check"],
            **summarize_pass(got["ms"]),
            "major_faults": fault_delta(before, after),
            "minor_faults": fault_delta(before, after, "minflt"),
            "servers_after": after,
            **sampler.summary(),
        }
        payload["phase"] = "one_client"
        save()

        # --- loaded rows: two rounds, the arms forward then back ---
        largs = argparse.Namespace(
            k=args.k,
            seconds=args.seconds,
            warmup=args.warmup,
            client_cpus=None,
            gen_threads=args.gen_threads,
            generator="rust",
        )
        rows: list[dict[str, Any]] = []
        payload["loaded"] = rows
        for rnd in range(args.rounds):
            order = list(ARMS) if rnd % 2 == 0 else list(ARMS)[::-1]
            for a in order:
                for c in args.clients:
                    r = coordinators_row([coords[a]], [cpids[a]], texts, largs, sp, c)
                    r.update({"arm": a, "round": rnd, "clients": c})
                    lat = r["external_latency_ms"]
                    print(
                        f"  {a} round {rnd} c={c}: {r['qps']:.0f} q/s, "
                        f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, errors {r['errors']}",
                        flush=True,
                    )
                    rows.append(r)
                    save()
        payload["loaded_summary"] = loaded_summary(rows)
        payload["memory"]["servers_end"] = snapshot(pids)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    payload["disk"]["end"] = disk(watched)
    payload["phase"] = "done"
    save()
    return payload


def loaded_summary(rows: list[dict[str, Any]], arms: tuple[str, ...] = ARMS) -> dict[str, Any]:
    """Per arm and client count: the median over rounds of q/s, p50 and p99."""
    out: dict[str, Any] = {}
    for a in arms:
        for c in sorted({r["clients"] for r in rows}):
            got = [r for r in rows if r["arm"] == a and r["clients"] == c]
            if not got:
                continue
            lat = [r["external_latency_ms"] for r in got if r["external_latency_ms"]]
            out.setdefault(a, {})[str(c)] = {
                "rounds": len(got),
                "qps": statistics.median(r["qps"] for r in got),
                "p50_ms": statistics.median(x["p50"] for x in lat) if lat else None,
                "p99_ms": statistics.median(x["p99"] for x in lat) if lat else None,
                "p99_ms_each": [x["p99"] for x in lat],
                "errors": sum(r["errors"] for r in got),
            }
    return out


# --------------------------------------------------------------- scoring


def values(r: dict[str, Any]) -> dict[str, float]:
    oc, ch = r["one_client"], r["one_client"]["check"]
    arms, paired = oc["arms"], oc["paired"]
    s1 = arms["S1"]
    per = r["limit"] // r["shards"]
    return {
        "exact": sum(ch["not_equal_to_w"].values())
        + ch["w_not_equal_to_in_process"]
        + ch["not_200"],
        "queries": sum(r["queries"].values()),
        "shard_docs": sum(abs(d - per) for d in r["shard_docs"]),
        "s1_p99_ms": s1["p99_ms"],
        "s1_over_w_p99": paired["S1"]["p99_ratio_to_w"],
        "s1_over_w_median_paired": paired["S1"]["median_ratio_to_w"],
        "w_p99_ms": arms["W"]["p99_ms"],
        "s2_over_s1_p99": arms["S2"]["p99_ms"] / s1["p99_ms"],
        "p99_repeat": abs(s1["p99_first_ms"] / s1["p99_second_ms"] - 1),
        "major_faults": oc["major_faults"] if oc["major_faults"] is not None else float("inf"),
        "build_wall_s": r["phases"]["build"]["wall_s"],
    }


def score(r: dict[str, Any]) -> list[dict[str, Any]]:
    v = values(r)
    return [
        {"id": c, "what": w, "op": op, "bound": b, "value": v[c], "held": OPS[op](v[c], b)}
        for c, w, op, b in CLAIMS
    ]


def outcome(results: Path = RESULTS_DIR) -> dict[str, Any]:
    """Score ``shard50m.json`` against the frozen prediction into
    ``shard50m_outcome.json``, keeping its prose keys."""
    pred = json.loads((results / f"{NAME}_prediction.json").read_text())
    if [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] != [
        tuple(c) for c in CLAIMS
    ]:
        raise ValueError("the prediction's claims are not shard50m.CLAIMS")
    run_ = json.loads((results / f"{NAME}.json").read_text())
    claims = score(run_)
    path = results / f"{NAME}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {
        **{k: v for k, v in old.items() if k not in ("claims", "held", "of")},
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
    }
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def main() -> None:
    if sys.argv[1:2] == ["outcome"]:
        o = outcome(Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS_DIR)
        print(f"{o['held']} of {o['of']} held")
        for c in o["claims"]:
            mark = "held" if c["held"] else "MISSED"
            print(f"{mark} {c['id']}: {c['value']:.4g} {c['op']} {c['bound']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50_000_000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--part-docs", type=int, default=500_000)
    ap.add_argument("--tar", type=Path, help="a local tar (the tests'); default: the URL")
    ap.add_argument("--counts", type=Path, default=RESULTS_DIR / "marco_v2_scale.json")
    ap.add_argument("--data-root", type=Path, default=Path("data/msmarco_v2/shard50m"))
    ap.add_argument("--queries-root", type=Path, default=Path("data/msmarco_v2"))
    ap.add_argument("--queries-dir", type=Path, help="local query and qrels files")
    ap.add_argument("--work-dir", type=Path, default=Path("data/indexes/shard50m"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-queries", type=int, help="first N kept queries (a smoke run)")
    ap.add_argument("--shard-threads", type=int, default=3)
    ap.add_argument("--warm-threads", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--clients", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--keep", action="store_true", help="keep the index files")
    ap.add_argument("--out", default=NAME)
    args = ap.parse_args()
    shard_binary(), coordinator_binary()  # refuse early if not built
    run(args)


if __name__ == "__main__":
    main()
