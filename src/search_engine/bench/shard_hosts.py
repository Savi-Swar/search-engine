"""Four shard runners: the Distributed index row's p99 with a core per shard.

    # on each runner, after ``bench/tunnel.py up`` (see .github/workflows/shard-hosts.yml)
    uv run python -m search_engine.bench.shard_hosts shard --index J
    uv run python -m search_engine.bench.shard_hosts hub
    uv run python -m search_engine.bench.shard_hosts outcome

The plan is in DESIGN.md section 9 ("Plan: four shard runners"). MS MARCO v2's
first 50M passages (non-commercial research terms: no passage text or index
leaves the run) in four contiguous 12.5M ranges, as ``bench/shard50m.py``.

- ``shard --index J`` (runner shardJ): builds its range with four worker
  processes over part-aligned sub-ranges, merges them into one file (its
  sha256 recorded), times it in process over every query on one thread, then
  serves it with ``se-shard`` on its tunnel address and runs a control server
  (``/info``, ``/proc``, ``POST /stop``) and a 48-byte TCP echo until stopped.
- ``hub``: builds everything as ``shard50m`` does, times each local shard file
  the same way, waits for every remote shard (same sha256 as its local twin),
  and times every dev and dev2 query through three ``se-coordinator``s from
  one client: ``W`` (the whole index on the hub), ``S1L`` (the four local
  shards) and ``S1R`` (the four remote shards over the tunnel), in
  ``shard50m.pass_order``. Around the timed passes it measures each tunnel
  with TCP ping-pongs and ``GET /health``; S1R is reported gross and net of
  the slowest shard's median ping-pong. Then loaded rows per arm.

``--local`` runs the shard roles as processes on this machine over loopback
(the tests' end-to-end run); no tunnel is involved.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import httpx

from search_engine import InvertedIndex
from search_engine.bench import evaluator_ab, shard50m, tunnel, util
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import Sampler, disk, file_sha256, memory, phase
from search_engine.bench.marco_v2_scale import BASE, SETS, TAR_URL, load_queries, members
from search_engine.bench.shard_rs import binary as shard_binary
from search_engine.bench.util import RESULTS_DIR, machine
from search_engine.bench.xproc_scale import Procs, wait_healthy

NAME = "shard_hosts"
ARMS = ("W", "S1L", "S1R")
SHARD_PORT, CONTROL_PORT = 8100, 40200
EVALUATOR_ENV = shard50m.EVALUATOR_ENV

# (id, what, op, bound); decisive: exact and s1r_net_p99_ms
CLAIMS = [
    (
        "exact",
        "answers not equal up to tied scores: S1L, S1R against W, W against in-process",
        "eq",
        0,
    ),
    ("queries", "every dev and dev2 query", "eq", 8184),
    ("same_files", "remote shard files whose sha256 differs from the hub's", "eq", 0),
    (
        "s1r_net_p99_ms",
        "one client's p99 through four shard runners, net of the slowest tunnel's median ping-pong",
        "lt",
        50.0,
    ),
    (
        "s1r_net_over_s1l_p99",
        "that net p99 over the p99 through four shards on the hub",
        "le",
        0.9,
    ),
    ("s1l_p99_ms", "one client's p99 through four shards on the hub", "le", 70.0),
    ("w_p99_ms", "one client's p99 through the whole index on the hub", "le", 140.0),
    (
        "s1r_loaded_net_p99_ms",
        "S1R's p99 at 4 clients (median of rounds), net of the slowest tunnel's median ping-pong",
        "le",
        65.0,
    ),
    ("p99_repeat", "|S1R's p99 from first timings over from second timings - 1|", "le", 0.1),
    ("major_faults", "major faults of the hub's servers during the one-client pass", "le", 100),
]
OPS = shard50m.OPS


def cpu_facts() -> dict[str, Any]:
    """CPU model, vCPUs and Azure region (from the instance metadata service;
    None off Azure)."""
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    region = None
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/metadata/instance/compute/location"
            "?api-version=2021-02-01&format=text",
            headers={"Metadata": "true"},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            region = r.read().decode().strip() or None
    except OSError:
        pass
    return {"cpu_model": model, "cpus": os.cpu_count(), "region": region}


def all_queries(root: Path, queries_dir: Path | None) -> list[tuple[str, str, str]]:
    """(set, qid, text) of every dev and dev2 query, by set then qid."""
    out = []
    for name, (qf, _rf) in SETS.items():
        p = (queries_dir or root) / qf
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(BASE + qf, p.with_name(qf + ".part"))
            p.with_name(qf + ".part").replace(p)
        qs = load_queries(p)
        out += [(name, q, qs[q]) for q in sorted(qs, key=int)]
    return out


def sub_bounds(lo: int, hi: int, part_docs: int, workers: int) -> list[tuple[int, int]]:
    """``[lo, hi)`` cut at part boundaries into ``workers`` runs of whole
    parts, the first ones a part longer, so every part starts where a serial
    build's would."""
    if lo % part_docs:
        raise ValueError(f"{lo} is not at a part boundary of {part_docs}")
    parts = -(-(hi - lo) // part_docs)
    workers = min(workers, parts)
    out, at = [], lo
    for w in range(workers):
        n = parts // workers + (w < parts % workers)
        out.append((at, min(hi, at + n * part_docs)))
        at = out[-1][1]
    return out


def calibrate(path: Path, texts: list[str], k: int) -> dict[str, Any]:
    """One thread, every query once on the loaded file, untimed pass first:
    the summed and p99 milliseconds, the speed of this CPU on this shard."""
    ix = InvertedIndex.load(str(path))
    for q in texts[:200]:
        ix.search(q, k=k)
    ms = []
    for q in texts:
        t = time.perf_counter_ns()
        ix.search(q, k=k)
        ms.append((time.perf_counter_ns() - t) / 1e6)
    del ix
    gc.collect()
    return {
        "queries": len(ms),
        "total_ms": sum(ms),
        "p50_ms": shard50m.pct(ms, 50),
        "p99_ms": shard50m.pct(ms, 99),
    }


def build_range(
    j: int, args: argparse.Namespace, src: str | Path, table: list[dict], counts: dict
) -> tuple[Path, dict[str, Any]]:
    """Shard ``j``'s file built by ``args.workers`` processes; its record."""
    size = args.limit // args.shards
    bounds = sub_bounds(j * size, (j + 1) * size, args.part_docs, args.workers)
    plan = shard50m.plan_bounds(table, counts, bounds)
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pool = ProcessPoolExecutor(len(bounds), mp_context=get_context("spawn"))
    with Sampler(read=lambda: {}) as sampler, pool:
        futs = [
            pool.submit(
                shard50m.build_shard,
                100 * j + w,
                plan[w],
                str(src),
                str(args.data_root),
                str(work),
                args.part_docs,
            )
            for w in range(len(bounds))
        ]
        workers = [f.result() for f in futs]
    build = {
        "bounds": bounds,
        "wall_s": time.perf_counter() - t0,
        "workers": [{k: v for k, v in w.items() if k != "parts"} for w in workers],
        **sampler.summary(),
    }
    path = work / f"s{args.shards}_{j}.idx"
    st, ph = phase(
        lambda: InvertedIndex.merge_files([p for w in workers for p in w["parts"]], str(path))
    )
    for w in workers:
        shutil.rmtree(work / f"shard{w['shard']}", ignore_errors=True)
    rec = {
        "build": build,
        "merge": {**st, **ph},
        "docs": sum(w["docs"] for w in workers),
        "file_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    return path, rec


# ------------------------------------------------------------------ shard


class Control:
    """The shard runner's control server: ``GET /info``, ``GET /proc``,
    ``POST /stop``."""

    def __init__(self, host: str, port: int, info: dict, pid: int) -> None:
        self.info, self.pid, self.stop = info, pid, threading.Event()
        ctl = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: object) -> None:
                pass

            def _send(self, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/info":
                    self._send(ctl.info)
                elif self.path == "/proc":
                    self._send(
                        {
                            "faults": shard50m.proc_faults(ctl.pid),
                            "cpu_s": proc_cpu_s(ctl.pid),
                            "tcp": tcp_counters(),
                        }
                    )
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                if self.path == "/stop":
                    self._send({"stopping": True})
                    ctl.stop.set()
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer((host, port), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()


def save_json(results: Path, name: str, obj: dict[str, Any]) -> Path:
    """A shard runner's record: ``results/NAME.json``, copied to
    ``SE_KEEP_DIR`` or ``OUT`` when set (as ``evaluator_ab.keep``)."""
    results.mkdir(parents=True, exist_ok=True)
    path = util.write_atomic(results / f"{name}.json", (json.dumps(obj, indent=1) + "\n").encode())
    dest = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if dest:
        Path(dest).mkdir(parents=True, exist_ok=True)
        util.write_atomic(Path(dest) / path.name, path.read_bytes())
    return path


def tcp_counters() -> dict[str, int] | None:
    """This machine's TCP ``OutSegs`` and ``RetransSegs`` (``/proc/net/snmp``)."""
    try:
        lines = [x.split() for x in Path("/proc/net/snmp").read_text().splitlines()]
    except OSError:
        return None
    tcp = [x for x in lines if x and x[0] == "Tcp:"]
    if len(tcp) < 2:
        return None
    row = dict(zip(tcp[0][1:], tcp[1][1:], strict=True))
    return {"out_segs": int(row["OutSegs"]), "retrans_segs": int(row["RetransSegs"])}


def counter_delta(a: dict | None, b: dict | None) -> dict[str, int] | None:
    return None if a is None or b is None else {k: b[k] - a[k] for k in a}


def proc_cpu_s(pid: int) -> float | None:
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def run_shard(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "parent_pid", None):
        exit_with_parent(args.parent_pid)
    j = args.index
    role = f"shard{j}"
    host = args.host or tunnel.tunnel_ip(role)
    src: str | Path = args.tar or TAR_URL
    out: dict[str, Any] = {
        "role": role,
        "machine": machine(),
        "facts": cpu_facts(),
        "phase": "start",
    }
    save = lambda: save_json(args.results_dir, f"{args.out}_{role}", out)  # noqa: E731
    save()
    table = [m for m in members(src) if m["name"].endswith(".gz")]
    path, out["shard"] = build_range(j, args, src, table, shard50m.file_counts(args.counts))
    shutil.rmtree(args.data_root, ignore_errors=True)
    texts = [t for _s, _q, t in all_queries(args.queries_root, args.queries_dir)]
    if args.max_queries:
        texts = texts[: args.max_queries]
    out["calibration"] = calibrate(path, texts, args.k)
    out["phase"] = "built"
    save()
    env = {
        **os.environ,
        "SE_LEXICAL_INDEX": str(path),
        "SE_SHARD_THREADS": str(args.remote_threads),
        **EVALUATOR_ENV,
    }
    log = Path(args.results_dir) / f"{args.out}_{role}_se-shard.log"
    out["shard_log"] = log.name
    proc = start_logged(
        [str(shard_binary()), "--host", host, "--port", str(args.shard_port)], env, log
    )
    try:
        try:
            out["ready_s"] = wait_healthy(f"http://{host}:{args.shard_port}", timeout=600)
        except Exception:
            # the shard never answered: what it said is the first thing to read
            print(f"{role}: se-shard not healthy; last lines of {log}:", file=sys.stderr)
            print(log_tail(log), file=sys.stderr, flush=True)
            out["phase"] = "shard not healthy"
            save()
            raise
        out["program"] = program(proc.pid)
        tunnel.echo_server(host, args.echo_port)
        info = {
            "role": role,
            "ready": True,
            "url": f"http://{host}:{args.shard_port}",
            "facts": out["facts"],
            "cpu": out["machine"].get("cpu"),
            "shard": {
                k: v for k, v in out["shard"].items() if k in ("docs", "file_bytes", "sha256")
            },
            "build_wall_s": out["shard"]["build"]["wall_s"],
            "calibration": out["calibration"],
        }
        ctl = Control(host, args.control_port, info, proc.pid)
        out["phase"] = "serving"
        save()
        print(f"{role} serving at {info['url']}", flush=True)
        stopped = ctl.stop.wait(args.serve_s)
        out["stopped_by_hub"] = stopped
        out["faults_end"] = shard50m.proc_faults(proc.pid)
        out["cpu_s_end"] = proc_cpu_s(proc.pid)
        time.sleep(0.5)  # the stop answer leaves first
        ctl.close()
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
    if not args.keep:
        shutil.rmtree(args.work_dir, ignore_errors=True)
    out["phase"] = "done"
    save()
    return out


# -------------------------------------------------------------------- hub


def wait_remote(control: str, timeout: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            r = httpx.get(f"{control}/info", timeout=5)
            if r.status_code == 200 and r.json().get("ready"):
                return {**r.json(), "waited_s": time.perf_counter() - t0}
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise TimeoutError(f"{control} not ready after {timeout:.0f}s")


def http_floor(url: str, n: int) -> dict[str, Any]:
    """``n`` ``GET /health`` round trips on one connection."""
    ms = []
    with httpx.Client(timeout=30) as c:
        c.get(f"{url}/health")
        for _ in range(n):
            t = time.perf_counter_ns()
            c.get(f"{url}/health")
            ms.append((time.perf_counter_ns() - t) / 1e6)
    return tunnel.rtt_summary(ms)


def network(remotes: list[dict], locals_: list[str], n: int) -> dict[str, Any]:
    out: dict[str, Any] = {"pingpong": {}, "health": {}, "health_local": {}}
    for r in remotes:
        host = r["url"].split("//")[1].split(":")[0]
        out["pingpong"][r["role"]] = tunnel.pingpong(host, n, r["echo_port"])
        out["health"][r["role"]] = http_floor(r["url"], n)
    for i, u in enumerate(locals_):
        out["health_local"][f"shard{i}"] = http_floor(u, n)
    return out


def start_coordinator(sp: Procs, shards: list[str]) -> str:
    env = {
        "SE_SHARDS": ";".join(shards),
        "SE_COORD_ONE_TRIP": "1",
        "SE_COORD_THREADS": "1",
        "SE_COORD_LEAD": "0",
    }
    return sp.start("se-coordinator", env, command=[str(coordinator_binary())])


def slowest_tunnel_ms(net_before: dict, net_after: dict) -> float:
    """The largest, over shards, of the mean of the before and after median
    ping-pong."""
    return max(
        (net_before["pingpong"][s]["p50_ms"] + net_after["pingpong"][s]["p50_ms"]) / 2
        for s in net_before["pingpong"]
    )


def run_hub(args: argparse.Namespace) -> dict[str, Any]:
    data, work = args.data_root, args.work_dir
    src: str | Path = args.tar or TAR_URL
    watched = [p for p in (Path("/"), Path.cwd()) if p.exists()] + [data, work]
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": NAME,
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        "facts": cpu_facts(),
        "limit": args.limit,
        "shards": args.shards,
        "part_docs": args.part_docs,
        "k": args.k,
        "local_shards": bool(args.local),
        "arms": {
            "W": "se-coordinator over one se-shard holding the whole index, on the hub",
            "S1L": "se-coordinator over the four shards on the hub (shard50m's S1)",
            "S1R": "se-coordinator on the hub over the four shards on their own runners",
        },
        "servers": f"se-shard, SE_SHARD_THREADS={args.shard_threads} on the hub, "
        f"{args.remote_threads} on a shard runner, "
        + ", ".join(f"{k}={v}" for k, v in EVALUATOR_ENV.items()),
        "coordinator": "se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1, SE_COORD_LEAD=0",
        "memory": {"start": memory()},
        "disk": {"start": disk(watched)},
        "phases": {},
    }
    raw: dict[str, Any] = {}
    save = lambda: keep(args.out, payload, raw)  # noqa: E731
    save()

    # --- the whole build, as shard50m ---
    table = [m for m in members(src) if m["name"].endswith(".gz")]
    counts = shard50m.file_counts(args.counts)
    plan = shard50m.plan_ranges(table, counts, args.shards, args.limit)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pool = ProcessPoolExecutor(args.shards, mp_context=get_context("spawn"))
    with Sampler(read=lambda: {}) as sampler, pool:
        futs = [
            pool.submit(
                shard50m.build_shard, j, plan[j], str(src), str(data), str(work), args.part_docs
            )
            for j in range(args.shards)
        ]
        workers = [f.result() for f in futs]
    payload["phases"]["build"] = {
        "wall_s": time.perf_counter() - t0,
        "workers": [{k: v for k, v in w.items() if k != "parts"} for w in workers],
        **sampler.summary(),
    }
    payload["shard_docs"] = [w["docs"] for w in workers]
    files = [work / f"s{args.shards}_{j}.idx" for j in range(args.shards)]
    merges = []
    for j, w in enumerate(workers):
        st, ph = phase(lambda w=w, j=j: InvertedIndex.merge_files(w["parts"], str(files[j])))
        merges.append(
            {**st, **ph, "file_bytes": files[j].stat().st_size, "sha256": file_sha256(files[j])}
        )
    whole = work / "whole.idx"
    st, ph = phase(
        lambda: InvertedIndex.merge_files([p for w in workers for p in w["parts"]], str(whole))
    )
    payload["phases"]["merge_shards"] = merges
    payload["phases"]["merge_whole"] = {**st, **ph}
    payload["whole"] = {"file_bytes": whole.stat().st_size, "sha256": file_sha256(whole)}
    for w in workers:
        shutil.rmtree(work / f"shard{w['shard']}", ignore_errors=True)
    shutil.rmtree(data, ignore_errors=True)
    payload["phase"] = "merged"
    save()

    # --- every query; local calibration; the in-process reference ---
    kept = all_queries(args.queries_root, args.queries_dir)
    if args.max_queries:
        kept = kept[: args.max_queries]
    texts = [t for _s, _q, t in kept]
    payload["queries"] = {name: sum(s == name for s, _q, _t in kept) for name in SETS}
    raw["qid"] = [f"{s}:{q}" for s, q, _t in kept]
    payload["calibration_local"] = [calibrate(f, texts, args.k) for f in files]
    gc.collect()
    ix, payload["phases"]["load"] = phase(lambda: InvertedIndex.load(str(whole)))
    ref, payload["phases"]["reference"] = phase(lambda ix=ix: ix.search_batch(texts, k=args.k))
    del ix
    gc.collect()
    payload["phase"] = "reference"
    save()

    local_children: list[subprocess.Popen] = []
    controls = [
        f"http://{remote_host(args, j)}:{args.control_port + (j if args.local else 0)}"
        for j in range(args.shards)
    ]
    try:
        with Procs(None) as sp:
            env = {"SE_SHARD_THREADS": str(args.shard_threads), **EVALUATOR_ENV}
            binary = [str(shard_binary())]
            w_url = sp.start("se-shard", {"SE_LEXICAL_INDEX": str(whole), **env}, command=binary)
            l_urls = [
                sp.start("se-shard", {"SE_LEXICAL_INDEX": str(p), **env}, command=binary)
                for p in files
            ]
            for u in [w_url, *l_urls]:
                wait_healthy(u, timeout=600)
            pids = {"whole": sp.procs[w_url].pid}
            pids.update({f"local{j}": sp.procs[u].pid for j, u in enumerate(l_urls)})

            # --- the remote shards ---
            if args.local:
                local_children = start_local_shards(args)
            remotes = []
            for j, c in enumerate(controls):
                info = wait_remote(c, args.remote_wait_s)
                info["control"] = c
                info["echo_port"] = args.echo_port + (j if args.local else 0)
                remotes.append(info)
            payload["remotes"] = remotes
            payload["same_files"] = [
                r["shard"]["sha256"] == merges[j]["sha256"] for j, r in enumerate(remotes)
            ]
            r_urls = [r["url"] for r in remotes]
            coords = {
                "W": start_coordinator(sp, [w_url]),
                "S1L": start_coordinator(sp, l_urls),
                "S1R": start_coordinator(sp, r_urls),
            }
            for u in coords.values():
                wait_healthy(u)
            cpids = {a: sp.procs[u].pid for a, u in coords.items()}
            payload["programs"] = {n: program(p) for n, p in {**pids, **cpids}.items()}
            payload["phase"] = "servers"
            save()

            payload["warm"] = {
                a: shard50m.warm_all(u, texts, args.k, args.warm_threads) for a, u in coords.items()
            }
            payload["network_before"] = network(remotes, l_urls, args.pings)
            payload["phase"] = "warm"
            save()

            before = shard50m.snapshot(pids)
            tcp0 = tcp_counters()
            remote0 = [httpx.get(f"{r['control']}/proc", timeout=30).json() for r in remotes]

            def save_pass(state: dict[str, Any], ms: dict[str, list[list[float]]]) -> None:
                payload["one_client"] = {**state, "partial": True}
                raw["ms"] = ms
                save()

            got = shard50m.one_client(coords, texts, ref, args.k, save_pass, args.save_every)
            after = shard50m.snapshot(pids)
            tcp1 = tcp_counters()
            remote1 = [httpx.get(f"{r['control']}/proc", timeout=30).json() for r in remotes]
            payload["tcp_during_pass"] = {
                "hub": counter_delta(tcp0, tcp1),
                "remotes": [
                    counter_delta(a.get("tcp"), b.get("tcp"))
                    for a, b in zip(remote0, remote1, strict=True)
                ],
            }
            payload["network_after"] = network(remotes, l_urls, args.pings)
            raw["ms"] = got["ms"]
            payload["one_client"] = {
                "done": got["done"],
                "check": got["check"],
                **shard50m.summarize_pass(got["ms"]),
                "major_faults": shard50m.fault_delta(before, after),
                "minor_faults": shard50m.fault_delta(before, after, "minflt"),
            }
            payload["phase"] = "one_client"
            save()

            largs = argparse.Namespace(
                k=args.k, seconds=args.seconds, warmup=args.warmup, client_cpus=None,
                gen_threads=args.gen_threads, generator="rust",
            )  # fmt: skip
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
                            f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, "
                            f"errors {r['errors']}",
                            flush=True,
                        )
                        rows.append(r)
                        save()
            payload["loaded_summary"] = shard50m.loaded_summary(rows, ARMS)
            payload["remote_end"] = [
                httpx.get(f"{r['control']}/proc", timeout=30).json() for r in remotes
            ]
            payload["summary"] = summary(payload)
    finally:
        # Stop every role, ready or not: the hub used to stop only the roles in
        # payload["remotes"], set once all were ready, so a hub that failed or
        # was stopped while waiting left the ready ones serving to --serve-s.
        stopped = []
        for c in controls:
            try:
                stopped.append(httpx.post(f"{c}/stop", timeout=10).status_code == 200)
            except httpx.HTTPError:
                stopped.append(False)
        for p, ok in zip(local_children, stopped, strict=False):
            if ok:  # a stopped role stops its se-shard and saves its results
                with contextlib.suppress(subprocess.TimeoutExpired):
                    p.wait(30)
            reap_group(p)  # a role that never took the stop, or a crashed role's se-shard
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    payload["disk"]["end"] = disk(watched)
    payload["phase"] = "done"
    save()
    return payload


def start_logged(cmd: list[str], env: dict[str, str], log: Path) -> subprocess.Popen:
    """Start ``cmd`` with its stderr appended to ``log`` (stdout discarded),
    so a shard that fails or crashes leaves its own account behind."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=f)


def log_tail(log: Path, lines: int = 40) -> str:
    try:
        return "\n".join(log.read_text(errors="replace").splitlines()[-lines:])
    except OSError as e:
        return f"(no log: {e})"


def group_members(pgid: int) -> list[int]:
    """The pids in process group ``pgid``, from ``ps`` (macOS and Linux)."""
    try:
        text = subprocess.run(
            ["ps", "-A", "-o", "pid=,pgid="], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == str(pgid):
            pids.append(int(parts[0]))
    return pids


def signal_group(p: subprocess.Popen, sig: int) -> bool:
    """Send ``sig`` to the process group of ``p``, a child this run started in
    its own session. False when the group is gone. macOS refuses ``killpg``
    with EPERM when every process left in the group is a zombie (the leader,
    exited but not yet waited for): reap the leader and try again, and if the
    group is still refused, signal its members one by one."""
    try:
        os.killpg(p.pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    p.poll()
    try:
        os.killpg(p.pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    members = group_members(p.pid)
    for pid in members:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)
    return bool(members)


def reap_group(p: subprocess.Popen) -> None:
    """TERM, 2 s, KILL to the process group of a child this run started, then
    wait for the child itself."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not signal_group(p, sig):
            break
        time.sleep(2)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(5)


@contextlib.contextmanager
def term_runs_cleanup() -> Iterator[None]:
    """Make SIGTERM raise ``SystemExit(143)`` once, so the ``finally`` blocks
    and ``with`` exits that stop this run's children run. Python's default
    SIGTERM ends the process without them: a hub stopped that way left its
    se-shard and coordinator processes running, and its shard roles serving
    until ``--serve-s``. A second SIGTERM during the cleanup is ignored (KILL
    still ends it) by a handler that does nothing, not by ``SIG_IGN``, which a
    child started during the cleanup would inherit. Main thread only; the old
    handler is restored."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def ignore(_signum: int, _frame: object) -> None:
        pass

    def on_term(signum: int, _frame: object) -> None:
        signal.signal(signal.SIGTERM, ignore)
        raise SystemExit(128 + signum)

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def exit_with_parent(parent: int, poll_s: float = 0.25, grace_s: float = 1.0) -> threading.Thread:
    """For a shard role a hub started on this machine (``--local``): once the
    hub is gone (this process re-parented, whatever ended the hub), stop this
    role's process group, its se-shard and build workers with it: TERM to the
    others, ``grace_s``, then KILL to the whole group, this process included.
    The role must lead its own group (the hub starts it in a new session)."""
    me = os.getpid()
    if os.getpgrp() != me:
        raise RuntimeError("--parent-pid needs the role to lead its own process group")

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(poll_s)
        print(f"hub {parent} gone: stopping process group {me}", file=sys.stderr, flush=True)
        for pid in group_members(me):
            if pid != me:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGTERM)
        time.sleep(grace_s)
        os.killpg(me, signal.SIGKILL)

    th = threading.Thread(target=watch, name="parent-watch", daemon=True)
    th.start()
    return th


def remote_host(args: argparse.Namespace, j: int) -> str:
    return "127.0.0.1" if args.local else tunnel.tunnel_ip(f"shard{j}")


def start_local_shards(args: argparse.Namespace) -> list[subprocess.Popen]:
    """``--local``: the shard roles as processes on this machine (tests)."""
    procs = []
    for j in range(args.shards):
        cmd = [
            sys.executable, "-m", "search_engine.bench.shard_hosts", "shard",
            "--index", str(j), "--host", "127.0.0.1",
            "--shard-port", str(args.shard_port + j), "--control-port", str(args.control_port + j),
            "--echo-port", str(args.echo_port + j),
            "--limit", str(args.limit), "--shards", str(args.shards),
            "--part-docs", str(args.part_docs), "--workers", str(args.workers),
            "--counts", str(args.counts), "--data-root", str(args.data_root.parent / f"r{j}"),
            "--queries-root", str(args.queries_root),
            "--work-dir", str(args.work_dir.parent / f"r{j}"),
            "--remote-threads", str(args.remote_threads), "--serve-s", str(args.remote_wait_s * 2),
            "--results-dir", str(evaluator_ab.RESULTS_DIR),
            "--out", args.out, "--parent-pid", str(os.getpid()),
        ]  # fmt: skip
        if args.tar:
            cmd += ["--tar", str(args.tar)]
        if args.queries_dir:
            cmd += ["--queries-dir", str(args.queries_dir)]
        if args.max_queries:
            cmd += ["--max-queries", str(args.max_queries)]
        # its own process group, so cleanup reaches its se-shard and build workers
        procs.append(subprocess.Popen(cmd, env=os.environ.copy(), start_new_session=True))
    return procs


# ---------------------------------------------------------------- scoring


def summary(r: dict[str, Any]) -> dict[str, Any]:
    oc = r["one_client"]
    tun = slowest_tunnel_ms(r["network_before"], r["network_after"])
    s1r = oc["arms"]["S1R"]["p99_ms"]
    loaded = r.get("loaded_summary", {}).get("S1R", {}).get("4", {})
    lp99 = loaded.get("p99_ms")
    cal = [
        rem["calibration"]["total_ms"] / loc["total_ms"]
        for rem, loc in zip(r["remotes"], r["calibration_local"], strict=True)
    ]
    return {
        "slowest_tunnel_pingpong_p50_ms": tun,
        "s1r_gross_p99_ms": s1r,
        "s1r_net_p99_ms": s1r - tun,
        "s1r_loaded_gross_p99_ms": lp99,
        "s1r_loaded_net_p99_ms": None if lp99 is None else lp99 - tun,
        "remote_over_hub_cpu_time": cal,
        "remote_cpus": [rem.get("cpu") for rem in r["remotes"]],
        "hub_cpu": r["machine"].get("cpu"),
    }


def values(r: dict[str, Any]) -> dict[str, float]:
    oc, ch, s = r["one_client"], r["one_client"]["check"], r["summary"]
    arms = oc["arms"]
    s1r = arms["S1R"]
    loaded = s["s1r_loaded_net_p99_ms"]
    return {
        "exact": sum(ch["not_equal_to_w"].values())
        + ch["w_not_equal_to_in_process"]
        + ch["not_200"],
        "queries": sum(r["queries"].values()),
        "same_files": sum(not x for x in r["same_files"]),
        "s1r_net_p99_ms": s["s1r_net_p99_ms"],
        "s1r_net_over_s1l_p99": s["s1r_net_p99_ms"] / arms["S1L"]["p99_ms"],
        "s1l_p99_ms": arms["S1L"]["p99_ms"],
        "w_p99_ms": arms["W"]["p99_ms"],
        "s1r_loaded_net_p99_ms": float("inf") if loaded is None else loaded,
        "p99_repeat": abs(s1r["p99_first_ms"] / s1r["p99_second_ms"] - 1),
        "major_faults": oc["major_faults"] if oc["major_faults"] is not None else float("inf"),
    }


def score(r: dict[str, Any]) -> list[dict[str, Any]]:
    v = values(r)
    return [
        {"id": c, "what": w, "op": op, "bound": b, "value": v[c], "held": OPS[op](v[c], b)}
        for c, w, op, b in CLAIMS
    ]


def outcome(results: Path = RESULTS_DIR) -> dict[str, Any]:
    """Score ``shard_hosts.json`` against the frozen prediction into
    ``shard_hosts_outcome.json``, keeping its prose keys."""
    pred = json.loads((results / f"{NAME}_prediction.json").read_text())
    if [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] != [
        tuple(c) for c in CLAIMS
    ]:
        raise ValueError("the prediction's claims are not shard_hosts.CLAIMS")
    claims = score(json.loads((results / f"{NAME}.json").read_text()))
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


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["hub", "shard"])
    ap.add_argument("--index", type=int, help="the shard runner's shard")
    ap.add_argument("--host", help="the address to serve on (default: the tunnel's)")
    ap.add_argument("--local", action="store_true", help="hub: start the shard roles here")
    ap.add_argument("--limit", type=int, default=50_000_000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--part-docs", type=int, default=500_000)
    ap.add_argument("--workers", type=int, default=4, help="build processes on a shard runner")
    ap.add_argument("--tar", type=Path)
    ap.add_argument("--counts", type=Path, default=RESULTS_DIR / "marco_v2_scale.json")
    ap.add_argument("--data-root", type=Path, default=Path("data/msmarco_v2/shard_hosts"))
    ap.add_argument("--queries-root", type=Path, default=Path("data/msmarco_v2"))
    ap.add_argument("--queries-dir", type=Path)
    ap.add_argument("--work-dir", type=Path, default=Path("data/indexes/shard_hosts"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--shard-threads", type=int, default=3, help="se-shard threads on the hub")
    ap.add_argument("--remote-threads", type=int, default=4, help="se-shard threads on a runner")
    ap.add_argument("--shard-port", type=int, default=SHARD_PORT)
    ap.add_argument("--control-port", type=int, default=CONTROL_PORT)
    ap.add_argument("--echo-port", type=int, default=tunnel.ECHO_PORT)
    ap.add_argument("--serve-s", type=float, default=4800, help="a shard runner's longest wait")
    ap.add_argument("--remote-wait-s", type=float, default=2400)
    ap.add_argument("--warm-threads", type=int, default=4)
    ap.add_argument("--pings", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--clients", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default=NAME)
    ap.add_argument("--parent-pid", type=int, help="shard: stop with this hub (--local sets it)")
    return ap


def main() -> None:
    if sys.argv[1:2] == ["outcome"]:
        o = outcome(Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS_DIR)
        print(f"{o['held']} of {o['of']} held")
        for c in o["claims"]:
            mark = "held" if c["held"] else "MISSED"
            print(f"{mark} {c['id']}: {c['value']:.4g} {c['op']} {c['bound']}")
        return
    args = parser().parse_args()
    shard_binary()
    with term_runs_cleanup():
        if args.role == "shard":
            if args.index is None:
                raise SystemExit("shard needs --index")
            run_shard(args)
        else:
            coordinator_binary()
            run_hub(args)


if __name__ == "__main__":
    main()
