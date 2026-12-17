"""Where se-shard's CPU per shard request goes under load, on one machine.

    CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \\
        cargo build --release -p shard -p coordinator -p loadgen
    uv run python -m search_engine.bench.shard_prof nq --shards 1 4 --clients 1 8 \\
        --server-cpus 0-2 --client-cpus 3 --perf "$(command -v perf)" --perf-sudo \\
        --out shard_prof_nq

``bench/shard_rs.py`` found that loaded ``se-shard`` shards spend more CPU per
query than the same search costs in one process on an idle vCPU (1.90 ms a
query at 4 shards and 8 clients), and could not say whether that excess is the
server's own work or the search itself running slower. This measures it.

The same setup as ``shard_rs``'s ``rs`` arm: one ``se-coordinator`` on one
runtime thread in front of ``se-shard`` shards (``--shard-threads`` search
threads each), pinned the same way. Per layout:

* **In process** (the driver, pinned to the generator's idle vCPU): each shard
  index searched one query at a time on one thread with ``profile_batch``,
  once with its own statistics (as ``shard_rs`` did) and once with the summed
  statistics of all the layout's shards, which is what a loaded shard scores
  with (the coordinator sends them); one untimed pass then thread CPU and
  steps per query, summed over the shards.
* **Blocks** (``--blocks``, fresh shards and coordinator each), each with an
  untimed pass over every query and a top-k check against one serve process
  over the whole corpus, then per client count two windows:

  - **timed**: a closed-loop row (``coord_workers.coordinators_row``); shard
    CPU per query is the server side's CPU less the coordinator's over the
    queries the coordinator handled, as in ``shard_rs``;
  - **sampled**: the same load while ``perf record`` samples the shard
    processes only (on-CPU samples) and ``perf stat`` counts their task
    clock, context switches, migrations, page faults, cycles and instructions
    (where the machine exposes them).

The samples are put in groups by symbol (``GROUPS``; the search is
``searchcore``, whose evaluation is never inlined) and, in the loaded windows,
by source file (the binary is built with line tables, which do not change the
generated code), so code inlined into another crate's function is still
counted where it was written. A group's milliseconds per shard request are its
share of the samples times the timed window's shard CPU per shard request.

Single machine, multi-process: shards, the coordinator and the generator share
the machine's vCPUs.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.coord_ab import warm
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row
from search_engine.bench.query_cost import parse_perf_report
from search_engine.bench.shard_rs import binary as shard_binary
from search_engine.bench.shard_rs import start_shard
from search_engine.bench.util import machine, save
from search_engine.bench.xproc_scale import DATA, Procs, build_indexes, check, wait_healthy

PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
STAT_EVENTS = ("task-clock", "context-switches", "cpu-migrations", "page-faults")
STAT_EVENTS += ("cycles", "instructions")

# Groups of on-CPU samples, by the symbol's object and name: the first group
# whose test matches. ``search`` is the evaluation and everything searchcore
# runs for a query, ``analysis`` its analyzer (tokenizer, stemmer).
KERNEL_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    (
        "kernel_net",
        (
            "tcp",
            "inet",
            "sock",
            "skb",
            "ip_",
            "ipv4",
            "net_",
            "netif",
            "napi",
            "dev_",
            "loopback",
            "nf_",
            "__ip",
            "sk_stream",
            "__sys_send",
            "__sys_recv",
            "__x64_sys_send",
            "__x64_sys_recv",
        ),
    ),
    (
        "kernel_sched",
        (
            "futex",
            "schedule",
            "switch",
            "wake",
            "enqueue",
            "dequeue",
            "pick_next",
            "update_curr",
            "_raw_spin",
            "sched",
            "idle",
            "select_task",
            "ttwu",
            "load_balance",
            "hrtimer",
        ),
    ),
    ("kernel_poll", ("ep_", "epoll", "poll")),
    ("kernel_syscall", ("entry_syscall", "syscall", "do_syscall", "syscall_exit", "entry_")),
]
# A Rust symbol's group is its leading crate's (``<hyper::...<shard::...>>`` is
# hyper's): ``search`` is searchcore's, ``analysis`` its analyzer and stemmer.
# A generic function of the standard library counts as ``rust_std`` wherever
# it was called from; the source-file view puts inlined code where it was
# written.
CRATE_GROUPS: dict[str, str] = {
    "searchcore": "search",
    "unicode_segmentation": "analysis",
    "shard": "shard",
    "se_shard": "shard",
    "bytes": "http",
    **dict.fromkeys(("hyper", "hyper_util", "http", "httparse", "http_body", "h1"), "http"),
    **dict.fromkeys(
        (
            "tokio",
            "mio",
            "futures",
            "futures_util",
            "futures_core",
            "parking_lot",
            "crossbeam",
            "crossbeam_utils",
            "socket2",
        ),
        "runtime",
    ),
    **dict.fromkeys(
        ("serde", "serde_core", "serde_json", "itoa", "ryu", "form_urlencoded", "percent_encoding"),
        "json",
    ),
    **dict.fromkeys(("core", "alloc", "std", "hashbrown", "memchr"), "rust_std"),
}
PRIMITIVES = {"str", "char", "bool", "f32", "f64", "u8", "u16", "u32", "u64", "u128", "usize"}
PRIMITIVES |= {"i8", "i16", "i32", "i64", "i128", "isize"}
ANALYSIS_MODULES = ("searchcore::analyzer", "searchcore::porter", "searchcore::query")
C_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("alloc", ("malloc", "free", "realloc", "calloc", "_int_", "tcache")),
    ("memory", ("memcpy", "memmove", "memset", "memcmp")),
]
USER_GROUPS = ["analysis", "search", "shard", "http", "runtime", "json", "alloc", "memory"]
USER_GROUPS += ["rust_std"]
GROUP_NAMES = USER_GROUPS + [g for g, _ in KERNEL_GROUPS]
GROUP_NAMES += ["kernel_other", "libc_other", "other"]

# By source file: the crate a path belongs to (cargo registry paths carry
# ``<crate>-<version>/``, the standard library ``library/<crate>/``).
FILE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("analysis", ("searchcore/src/analyzer", "searchcore/src/porter", "/unicode-segmentation-")),
    ("search", ("crates/searchcore/",)),
    ("shard", ("crates/shard/",)),
    ("http", ("/hyper-", "/hyper-util-", "/http-", "/httparse-", "/http-body", "/bytes-")),
    ("runtime", ("/tokio-", "/mio-", "/futures-", "/parking_lot", "/crossbeam")),
    ("json", ("/serde", "/itoa-", "/ryu-", "/form_urlencoded-", "/percent-encoding-")),
    (
        "rust_std",
        ("library/core/", "library/alloc/", "library/std/", "/rustc/", "/hashbrown-", "/memchr-"),
    ),
]


def _first(groups: list[tuple[str, tuple[str, ...]]], text: str, default: str) -> str:
    low = text.lower()
    for name, marks in groups:
        if any(m.lower() in low for m in marks):
            return name
    return default


def leading_crate(sym: str) -> str | None:
    """The first path segment of a Rust symbol (``<a::B as c::D>::f`` is
    ``a``), or None for a C symbol or an address."""
    m = re.match(r"<*([A-Za-z_][A-Za-z0-9_]*)::", sym)
    if m:
        return m.group(1)
    # a primitive type's impl: <str>::to_lowercase, <f64 as core::str::FromStr>::from_str
    m = re.match(r"<+(?:&(?:mut )?)?\[?([a-z0-9]+)[\]>; ]", sym)
    return "core" if m and m.group(1) in PRIMITIVES else None


def group_of(dso: str, sym: str) -> str:
    """The group of one ``perf report --sort dso,sym`` row."""
    if dso.startswith("[kernel") or dso == "[vdso]":
        return _first(KERNEL_GROUPS, sym, "kernel_other")
    crate = leading_crate(sym)
    if crate is not None:
        group = CRATE_GROUPS.get(crate, "other")
        if group == "search" and sym.lstrip("<").startswith(ANALYSIS_MODULES):
            return "analysis"
        return group
    c = _first(C_GROUPS, sym, "")
    if c:
        return c
    if "libc" in dso or "ld-linux" in dso or "libm" in dso:
        return "libc_other"
    return "other"


def file_group_of(dso: str, srcfile: str) -> str:
    """The group of one ``perf report --sort dso,srcfile`` row: kernel and
    shared objects by object, the binary's own code by source file."""
    if dso.startswith("[kernel") or dso == "[vdso]":
        return "kernel"
    if "libc" in dso or "ld-linux" in dso or "libm" in dso:
        return "libc"
    return _first(FILE_GROUPS, srcfile, "unknown" if srcfile in ("[unknown]", "??") else "other")


def by_group(text: str, column: str) -> tuple[dict[str, float], list[list]]:
    """Sample shares by group, and every row with its group, from one report
    sorted by ``dso,sym`` (``column="sym"``) or ``dso,srcfile``."""
    shares: dict[str, float] = {}
    rows = []
    for pct, cols in parse_perf_report(text):
        if len(cols) < 2:
            continue
        dso = cols[0]
        if column == "sym":
            rest = cols[2:] if cols[1] in ("[.]", "[k]") else cols[1:]
            name = " ".join(rest)
            g = group_of(dso, name)
        else:
            name = " ".join(cols[1:])
            g = file_group_of(dso, name)
        shares[g] = shares.get(g, 0.0) + pct / 100
        rows.append([pct / 100, dso, name, g])
    return shares, rows


def parse_perf_stat(text: str) -> dict[str, float | None]:
    """``perf stat -x,`` lines: event name to value (None where the machine
    does not count it)."""
    out: dict[str, float | None] = {}
    for line in text.splitlines():
        f = line.split(",")
        if len(f) < 3 or line.startswith("#"):
            continue
        event = f[2].split(":")[0]
        try:
            out[event] = float(f[0])
        except ValueError:
            out[event] = None
    return out


def count(text: str) -> int | None:
    """A count as ``perf report`` writes it in its header (``812``, ``20K``,
    ``1M``)."""
    scale = {"K": 1_000, "M": 1_000_000, "G": 1_000_000_000}.get(text[-1:].upper(), 1)
    try:
        return int(float(text[:-1] if scale > 1 else text) * scale)
    except ValueError:
        return None


def summed_stats(indexes: list[Path], queries: list[str]) -> tuple[int, int, dict[str, int]]:
    """The statistics a coordinator sends a layout's shards: documents, total
    length and document frequency of every query term, summed over the
    shards."""
    from search_engine._core import InvertedIndex

    docs = total = 0
    df: dict[str, int] = {}
    for path in indexes:
        ix = InvertedIndex.load(str(path))
        docs, total = docs + ix.num_docs, total + ix.total_len
        seen: dict[str, int] = {}
        for q in queries:
            seen.update(ix.term_stats(q))
        for t, n in seen.items():
            df[t] = df.get(t, 0) + n
        del ix
    return docs, total, df


def in_process(indexes: list[Path], queries: list[str], k: int) -> dict:
    """Each index searched in this process, one thread, one query at a time,
    with its own statistics and with the layout's summed statistics: one
    untimed pass, then thread CPU and steps per query, summed over the indexes."""
    from search_engine._core import InvertedIndex

    stats = summed_stats(indexes, queries)
    out: dict = {"stats_docs": stats[0], "stats_terms": len(stats[2])}
    for name, st in (("own", None), ("summed", stats)):
        cpu_ms = steps = 0.0
        each = []
        for path in indexes:
            ix = InvertedIndex.load(str(path))
            ix.profile_batch(queries, k, cpu=True, stats=st)
            rows = ix.profile_batch(queries, k, cpu=True, stats=st)
            c = sum(w["cpu_ns"] for _, _, w in rows) / len(rows) / 1e6
            s = sum(w["steps"] for _, _, w in rows) / len(rows)
            each.append({"index": path.name, "cpu_ms_per_query": c, "steps_per_query": s})
            cpu_ms, steps = cpu_ms + c, steps + s
            del ix
        out[name] = {"cpu_ms_per_query": cpu_ms, "steps_per_query": steps, "each": each}
    return out


def sampled(
    coord: str,
    coord_pid: int,
    shard_pids: list[int],
    queries: list[str],
    args: argparse.Namespace,
    sp: Procs,
    clients: int,
    tag: str,
    srcfile: bool,
) -> dict:
    """The load of one closed-loop row while ``perf record`` and ``perf stat``
    watch the shard processes; the row, the counters and the reports."""
    run = copy.copy(args)
    run.seconds, run.warmup = args.perf_seconds, 0.0
    if not args.perf:
        return {"row": coordinators_row([coord], [coord_pid], queries, run, sp, clients)}
    sudo = ["sudo", "-n"] if args.perf_sudo else []
    pids = ",".join(map(str, shard_pids))
    data = args.work_dir / f"{tag}.data"
    hold = ["--", "sleep", str(args.perf_seconds + 2)]
    rec = [*sudo, str(args.perf), "record", "-F", str(args.perf_rate), "-p", pids]
    rec += ["-o", str(data), *hold]
    cnt = [*sudo, str(args.perf), "stat", "-x,", "-e", ",".join(STAT_EVENTS), "-p", pids]
    cnt += hold
    # perf stat writes its counts to stderr; under sudo a file would be root's
    pipes = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "text": True}
    spies = [subprocess.Popen(rec, **pipes), subprocess.Popen(cnt, **pipes)]
    time.sleep(1.0)
    row = coordinators_row([coord], [coord_pid], queries, run, sp, clients)
    errs = [s.communicate(timeout=args.perf_seconds + 120)[1] for s in spies]
    rcs = [s.returncode for s in spies]
    out: dict = {"row": row, "record_rc": rcs[0], "stat_rc": rcs[1]}
    out["stat"] = parse_perf_stat(errs[1])
    if rcs[0] != 0 or not data.exists():
        return out

    def report(sort: str) -> str:
        cmd = [*sudo, str(args.perf), "report", "-i", str(data), "--stdio", "--no-children"]
        cmd += ["--sort", sort, "--percent-limit", "0.02", "--full-source-path"]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        return done.stdout

    by_sym = report("dso,sym")
    out["event"] = next(
        (ln.split("'")[1] for ln in by_sym.splitlines() if "of event '" in ln), None
    )
    out["samples"] = next(
        (count(ln.split()[2]) for ln in by_sym.splitlines() if ln.startswith("# Samples:")),
        None,
    )
    out["groups"], rows = by_group(by_sym, "sym")
    out["top_symbols"] = rows[: args.top]
    texts = [by_sym]
    if srcfile:
        by_file = report("dso,srcfile")
        out["file_groups"], frows = by_group(by_file, "srcfile")
        out["top_files"] = frows[: args.top]
        texts.append(by_file)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        with gzip.open(Path(keep) / f"{args.out}_{tag}_perf.txt.gz", "wt") as f:
            f.write("\n\n".join(texts))
    data.unlink(missing_ok=True)
    return out


def block(
    order: int,
    indexes: list[Path],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
) -> dict:
    with Procs(args.server_cpus) as sp:
        shards = [start_shard(sp, "rust", p, args.shard_threads) for p in indexes]
        ready = max(wait_healthy(u) for u in shards)
        env = {"SE_SHARDS": ";".join(shards), "SE_COORD_ONE_TRIP": "1", "SE_COORD_THREADS": "1"}
        coord = sp.start("se-coordinator", env, command=[str(coordinator_binary())])
        wait_healthy(coord)
        pid = sp.procs[coord].pid
        shard_pids = [sp.procs[u].pid for u in shards]
        out: dict = {"order": order, "shards_ready_s": ready}
        out["programs"] = [program(p) for p in shard_pids]
        out["coordinator_program"] = program(pid)
        out["warm"] = [warm(coord, queries, args.k)]
        out["check"] = [check(ref, coord, queries[: args.check], args.k)]
        out["windows"] = []
        for c in args.clients:
            timed = coordinators_row([coord], [pid], queries, args, sp, c)
            tag = f"s{len(indexes)}_b{order}_c{c}"
            s = sampled(coord, pid, shard_pids, queries, args, sp, c, tag, c == max(args.clients))
            w = {"clients": c, "timed": timed, "sampled": s}
            w["values"] = window_values(w, len(indexes))
            print(f"  block {order} c={c}: {w['values']}", flush=True)
            out["windows"].append(w)
        return out


def error_counts(payload: dict) -> dict:
    """The generator's closed-loop errors and retries in every window's two
    rows, by layout and block."""
    out = {}
    for lay in payload.get("layouts", []):
        for b in lay["blocks"]:
            rows = [r for w in b["windows"] for r in (w["timed"], w["sampled"]["row"])]
            out[f"{lay['shards']} shard(s) #{b['order']}"] = {
                "rows": len(rows),
                "closed_errors": sum(r.get("errors", 0) or 0 for r in rows),
                "retries": sum(r.get("generator_retries", 0) or 0 for r in rows),
            }
    return out


def persist(name: str, payload: dict) -> Path:
    """Save ``payload`` with its error counts, and copy it to ``SE_KEEP_DIR``
    (or ``OUT``, which the offload runner uploads) when set."""
    payload = {**payload, "generator_errors": error_counts(payload)}
    path = save(name, payload)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(keep) / path.name)
    bad = {k: v for k, v in payload["generator_errors"].items() if v["closed_errors"]}
    print(f"saved {path}; blocks with generator errors: {bad or 'none'}", flush=True)
    return path


def per_request(r: dict, shards: int) -> float | None:
    """Shard CPU ms per shard request in one row: the server side's CPU less
    the coordinator's, over the queries the coordinator handled times the
    shards each query went to."""
    handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
    if r["server_cpu_s"] is None or r["coordinator_cpu_s"] is None or not handled:
        return None
    return 1e3 * (r["server_cpu_s"] - r["coordinator_cpu_s"]) / (handled * shards)


def window_values(w: dict, shards: int) -> dict:
    """One window's numbers: shard CPU per shard request (timed, and while
    sampled), each group's ms per shard request, the perf stat counts per
    shard request."""
    t, s = w["timed"], w["sampled"]
    ms = per_request(t, shards)
    v: dict = {
        "qps": t["qps"],
        "p99": (t.get("external_latency_ms") or {}).get("p99"),
        "shard_ms_per_request": ms,
        "shard_ms_per_request_sampled": per_request(s["row"], shards),
        "stats_fetches": t["paths"].get("stats_fetches", 0)
        + s["row"]["paths"].get("stats_fetches", 0),
        "errors": t["errors"] + s["row"]["errors"],
    }
    groups = s.get("groups")
    if groups and ms is not None:
        total = sum(groups.values())
        v["sampled_share"] = total
        v["ms"] = {g: ms * groups.get(g, 0.0) / total for g in GROUP_NAMES}
        v["search_ms"] = v["ms"]["search"] + v["ms"]["analysis"]
        v["outside_search_ms"] = ms - v["search_ms"]
        v["kernel_ms"] = sum(x for g, x in v["ms"].items() if g.startswith("kernel"))
    fg = s.get("file_groups")
    if fg and ms is not None:
        total = sum(fg.values())
        v["file_ms"] = {g: ms * x / total for g, x in fg.items()}
    stat = s.get("stat") or {}
    handled = s["row"]["paths"]["one_trip"] + s["row"]["paths"]["two_phase"]
    if handled:
        n = handled * shards
        v["per_request"] = {e: (None if stat.get(e) is None else stat[e] / n) for e in STAT_EVENTS}
        c, i = stat.get("cycles"), stat.get("instructions")
        v["ipc"] = i / c if c and i else None
    return v


def median_of(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summary(payload: dict) -> list[dict]:
    """Per layout and client count, the median over blocks of each window's
    values, and the search's slowdown under load: its ms per query (search
    and analysis ms per shard request times shards) over the in-process
    search with the summed statistics."""
    out = []
    for lay in payload["layouts"]:
        n = lay["shards"]
        ip = lay.get("in_process") or {}
        for c in payload["clients"]:
            ws = [w["values"] for b in lay["blocks"] for w in b["windows"] if w["clients"] == c]
            if not ws:
                continue
            row: dict = {"shards": n, "clients": c, "blocks": len(ws)}
            for key in (
                "qps",
                "p99",
                "shard_ms_per_request",
                "shard_ms_per_request_sampled",
                "search_ms",
                "outside_search_ms",
                "kernel_ms",
                "ipc",
            ):
                row[key] = median_of([w.get(key) for w in ws])
            row["ms"] = {g: median_of([w.get("ms", {}).get(g) for w in ws]) for g in GROUP_NAMES}
            files = sorted({g for w in ws for g in w.get("file_ms", {})})
            row["file_ms"] = {
                g: median_of([w.get("file_ms", {}).get(g) for w in ws]) for g in files
            }
            row["per_request"] = {
                e: median_of([(w.get("per_request") or {}).get(e) for w in ws]) for e in STAT_EVENTS
            }
            row["errors"] = sum(w["errors"] for w in ws)
            row["stats_fetches"] = sum(w["stats_fetches"] for w in ws)
            ms = row["shard_ms_per_request"]
            row["search_share"] = row["search_ms"] / ms if row["search_ms"] and ms else None
            summed = (ip.get("summed") or {}).get("cpu_ms_per_query")
            own = (ip.get("own") or {}).get("cpu_ms_per_query")
            row["in_process_ms_per_request"] = summed / n if summed else None
            row["in_process_own_ms_per_request"] = own / n if own else None
            row["search_slowdown"] = (
                row["search_ms"] * n / summed if row["search_ms"] and summed else None
            )
            out.append(row)
    return out


CLAIMS = (
    ("exact", "every block agrees with one process, up to tie order", "eq", 0),
    (
        "clean",
        "errors, two-phase or stale queries, statistics fetches and other programs, all windows",
        "eq",
        0,
    ),
    ("sampled", "8-client windows without a perf record of at least 5,000 samples", "eq", 0),
    ("search_share_1", "1 shard, 8 clients: the search's share of shard CPU", "ge", 0.90),
    ("search_share_4", "4 shards, 8 clients: the search's share of shard CPU", "ge", 0.85),
    ("outside_1", "1 shard, 8 clients: ms per shard request outside the search", "le", 0.25),
    ("outside_4", "4 shards, 8 clients: ms per shard request outside the search", "le", 0.25),
    ("outside_4_much", "4 shards, 8 clients: ms per shard request outside the search", "le", 0.15),
    ("slowdown_1_8", "1 shard, 8 clients: loaded search over in-process search", "ge", 1.15),
    ("slowdown_4_8", "4 shards, 8 clients: loaded search over in-process search", "ge", 1.15),
    ("slowdown_1_1", "1 shard, 1 client: loaded search over in-process search", "le", 1.10),
    ("slowdown_4_1", "4 shards, 1 client: loaded search over in-process search", "ge", 1.10),
    ("kernel_4", "4 shards, 8 clients: the kernel's share of shard CPU", "le", 0.10),
    ("stats_close_4", "4 shards in process: |summed over own statistics - 1|", "le", 0.10),
    (
        "views_agree_4",
        "4 shards, 8 clients: |search share by symbol - by source file|",
        "le",
        0.05,
    ),
    ("perf_light_4", "4 shards, 8 clients: shard CPU while sampled over timed", "le", 1.10),
)
SAMPLES_MIN = 5_000


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    top = max(run["clients"])
    bad = dirty = unsampled = 0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for c in b["check"]:
                bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += sum(w["not_200"] for w in b["warm"])
            dirty += sum(not (p or "").startswith("se-shard") for p in b["programs"])
            for w in b["windows"]:
                for r in (w["timed"], w["sampled"]["row"]):
                    dirty += r["errors"] + r["paths"]["two_phase"] + r["paths"]["stale"]
                    dirty += r["paths"]["stats_fetches"]
                sp = w["sampled"]
                if w["clients"] == top:
                    unsampled += bool(
                        sp.get("record_rc") != 0
                        or not sp.get("groups")
                        or (sp.get("samples") or 0) < SAMPLES_MIN
                    )
    ip = {lay["shards"]: lay["in_process"] for lay in run["layouts"]}
    at = s[(4, 8)]
    files = at["file_ms"]
    by_file = (files.get("search", 0) + files.get("analysis", 0)) / sum(files.values())
    return {
        "exact": bad,
        "clean": dirty,
        "sampled": unsampled,
        "search_share_1": s[(1, 8)]["search_share"],
        "search_share_4": at["search_share"],
        "outside_1": s[(1, 8)]["outside_search_ms"],
        "outside_4": at["outside_search_ms"],
        "outside_4_much": at["outside_search_ms"],
        "slowdown_1_8": s[(1, 8)]["search_slowdown"],
        "slowdown_4_8": at["search_slowdown"],
        "slowdown_1_1": s[(1, 1)]["search_slowdown"],
        "slowdown_4_1": s[(4, 1)]["search_slowdown"],
        "kernel_4": at["kernel_ms"] / at["shard_ms_per_request"],
        "stats_close_4": abs(
            ip[4]["summed"]["cpu_ms_per_query"] / ip[4]["own"]["cpu_ms_per_query"] - 1
        ),
        "views_agree_4": abs(at["search_share"] - by_file),
        "perf_light_4": at["shard_ms_per_request_sampled"] / at["shard_ms_per_request"],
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
        o = outcome(rest[0] if rest else "shard_prof_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--shard-threads", type=int, default=3, help="SE_SHARD_THREADS of se-shard")
    ap.add_argument("--perf", type=Path, default=None, help="path of perf; omit to skip")
    ap.add_argument("--perf-sudo", action="store_true")
    ap.add_argument("--perf-rate", type=int, default=999)
    ap.add_argument("--perf-seconds", type=float, default=20)
    ap.add_argument("--top", type=int, default=40, help="report rows kept per window")
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default shard_prof_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"
    args.concurrency = args.clients
    shard, coordinator = shard_binary(), coordinator_binary()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"shard_prof_{args.dataset}"
    args.work_dir = work
    split = sorted({s for s in args.shards if s > 1})
    builds = build_indexes(docs, split, work)
    del docs
    out_name = args.out = args.out or f"shard_prof_{args.dataset}"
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
            "shards": f"se-shard, SE_LEXICAL_INDEX, SE_SHARD_THREADS={args.shard_threads}",
            "coordinator": "one se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1",
            "shard_binary": rel(shard),
            "coordinator_binary": rel(coordinator),
            "build": os.environ.get("SE_BUILD_NOTE", "unknown"),
            "shard_threads": args.shard_threads,
            "clients": args.clients,
            "blocks_per_layout": args.blocks,
            "closed_loop": {"seconds": args.seconds, "warmup_s": args.warmup},
            "perf": None
            if not args.perf
            else {
                "record": f"perf record -F {args.perf_rate} -p <shard pids> (on-CPU samples)",
                "stat": "perf stat -x, -e " + ",".join(STAT_EVENTS) + " -p <shard pids>",
                "seconds": args.perf_seconds,
                "srcfile": f"loaded windows only ({max(args.clients)} clients)",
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
            persist(out_name, payload())
            for order in range(args.blocks):
                lay["blocks"].append(block(order, indexes, ref, queries, args))
                persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
