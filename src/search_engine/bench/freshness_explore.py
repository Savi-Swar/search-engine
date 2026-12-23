"""Exploration, not scored: where the time goes between writing a document to a
served live index and finding it with ``/search`` over HTTP.

    uv run --no-sync python -m search_engine.bench.freshness_explore run \\
        --docs data/arxiv/train-0.parquet --base 200000 --preload 50000 \\
        --seconds 90 --write-rate 10 --search-rate 50 --out freshness_rate10_explore

The plan this feeds is DESIGN.md section 10, "Plan: updates visible within 60 s".

Documents are arXiv metadata (title and abstract, CC0) from the pinned 2021
snapshot (``scripts/fetch_arxiv.py``), papers with a ``cs.*`` primary category,
in file order; a ``.jsonl`` of ``{"_id", "title", "text"}`` works too (tests).
The first ``--base`` documents become a saved base index (as the demo's 2M
build is), the next ``--preload`` one crawled segment on top of it (what the
demo's crawler has added over time); later documents are the update stream.
Every streamed document gets a unique token appended (``zq<arm>x<seq>``, one
analyzed term), so a search for the token finds that document and no other.

Each arm copies the preloaded directory and starts its own server: serve's own
app (``serve.create_app`` over ``Engine.from_env`` with ``SE_LIVE_INDEX`` and
``SE_LIVE_BASE``) on a free port, plus two routes this exploration adds,
``POST /_explore/merge`` (``LiveIndex.merge``; serve has no merge route) and
``GET /_explore/state``. Then, for ``--seconds``:

- writers send ``POST /index`` at ``--write-rate`` documents a second in
  requests of ``--batch`` documents, open loop: each request has a scheduled
  time, and a request that waits (behind a merge, say) is late, not skipped;
- refresh policy per arm: ``each`` sends ``refresh: true`` with every write
  (serve's only automatic refresh); ``interval`` sends ``refresh: false`` and a
  refresher calls ``POST /refresh`` every ``--refresh-interval`` seconds
  (``--refresher``: after the last one returned, or on a fixed grid);
- merge policy per arm: ``none``, or ``merge8``: after a refresh, merge when
  more than 8 segments sit on the base (``Crawler.poll``'s rule, the only
  merge policy in the code);
- searchers send ``GET /search`` for base titles at ``--search-rate`` a second,
  open loop (0 for an idle server);
- a prober searches for the tokens of every document sent and not yet seen,
  every ``--probe-ms``, up to ``PROBE_TOKENS`` tokens a request.

After the writers stop, the prober keeps going until every document is seen or
``--drain`` seconds pass. Per document: scheduled, sent, accepted (the POST
returned) and first seen (the probe response that first held it); per search:
scheduled, sent, received; per refresh and merge: start, end, seconds.
Results go to ``results/<out>.json`` (and ``$OUT`` or ``SE_KEEP_DIR``) after
every arm. Servers are reaped (TERM, 2 s, KILL) whatever happens.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from search_engine.bench.util import machine, percentiles

RESULTS = Path(__file__).resolve().parents[3] / "results"
MAX_SEGMENTS = 8  # Crawler's default max_segments
PROBE_TOKENS = 200  # tokens per probe request (keeps the URL under ~4 KB)
POLICIES = ("each", "interval")
MERGES = ("none", "merge8")


# -- documents ----------------------------------------------------------------


def iter_docs(path: Path, cs_only: bool = False) -> Iterator[tuple[str, str, str]]:
    """``(id, title, text)`` in file order: a ``.jsonl`` as it is; a parquet
    of the arXiv snapshot, or a directory of them in name order, every
    category (the demo's mix) or with ``cs_only`` the ``cs.*`` primary papers
    as ``bench.embed._iter_rows`` filters them. Rows without text are skipped."""
    if path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                d = json.loads(line)
                yield str(d["_id"]), d.get("title", ""), d["text"]
        return
    import pyarrow.parquet as pq

    for shard in sorted(path.glob("*.parquet")) if path.is_dir() else [path]:
        table = pq.read_table(shard, columns=["id", "title", "abstract", "categories"])
        for batch in table.to_batches(65536):
            cols = batch.to_pydict()
            for i, title, abstract, cats in zip(
                cols["id"], cols["title"], cols["abstract"], cols["categories"], strict=True
            ):
                primary = (cats[0] if isinstance(cats, list) else str(cats).split()[0]) or ""
                text = " ".join((abstract or "").split())
                if text and (primary.startswith("cs.") or not cs_only):
                    yield str(i), " ".join((title or "").split()), text


def token(arm: int, seq: int) -> str:
    """One analyzed term, unique to a streamed document (tested)."""
    return f"zq{arm}x{seq:06d}"


# -- the server -------------------------------------------------------------


def serve_main(port: int) -> None:
    """serve's app over a live index, plus the two exploration routes."""
    import uvicorn

    from search_engine import serve

    e = serve.Engine.from_env()
    assert e.live is not None, "SE_LIVE_INDEX is required"
    live = e.live
    app = serve.create_app(engine=e)

    def crawled() -> int:
        return sum(1 for s in live.segments if s is not live.base)

    @app.post("/_explore/merge")
    def merge() -> dict[str, Any]:
        before = crawled()
        secs = live.merge()
        return {"merge_s": secs, "segments_before": before, "segments": crawled()}

    @app.get("/_explore/state")
    def state() -> dict[str, Any]:
        return {
            "segments": crawled(),
            "pending": len(live.pending),
            "generation": live.generation,
            "docs": live.num_docs,
        }

    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    finally:
        live.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def reap(p: subprocess.Popen) -> None:
    """TERM, 2 s, KILL to the process group of a server this run started."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(2)


class Client:
    """One keep-alive HTTP connection (one per thread)."""

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.port, self.timeout = port, timeout
        self.conn: http.client.HTTPConnection | None = None

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            try:
                self.conn.request(method, path, data, headers)
                r = self.conn.getresponse()
                raw = r.read()
                return r.status, json.loads(raw) if raw else None
            except (OSError, http.client.HTTPException):
                self.conn.close()
                self.conn = None
                if attempt:
                    raise
        raise AssertionError("unreachable")


def start_server(
    args: argparse.Namespace, live_dir: Path, base: Path
) -> tuple[subprocess.Popen, int]:
    port = free_port()
    env = {**os.environ, "SE_LIVE_INDEX": str(live_dir), "SE_LIVE_BASE": str(base)}
    for k in ("SE_CRAWL_INTERVAL", "SE_PUBLIC", "SE_LEXICAL_INDEX", "SE_DENSE_INDEX", "SE_DOCS"):
        env.pop(k, None)
    cmd = [sys.executable, "-B", "-m", "search_engine.bench.freshness_explore", "serve"]
    cmd += ["--port", str(port)]
    if args.server_cpus:
        cmd = ["taskset", "-c", args.server_cpus, *cmd]
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    deadline = time.monotonic() + args.start_timeout
    c = Client(port, timeout=5)
    while time.monotonic() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode}")
        try:
            if c.request("GET", "/health")[0] == 200:
                return p, port
        except OSError:
            pass
        time.sleep(0.2)
    reap(p)
    raise RuntimeError("server did not answer /health in time")


# -- one arm ------------------------------------------------------------------


@dataclass
class Arm:
    name: str
    policy: str  # each | interval
    merge: str  # none | merge8
    search_rate: float

    def __post_init__(self) -> None:
        if self.policy not in POLICIES or self.merge not in MERGES:
            raise ValueError(f"bad arm {self}")


def parse_arms(spec: str, search_rate: float) -> list[Arm]:
    """``name:policy:merge[:search_rate]`` separated by commas."""
    arms = []
    for item in spec.split(","):
        parts = item.split(":")
        rate = float(parts[3]) if len(parts) > 3 else search_rate
        arms.append(Arm(parts[0], parts[1], parts[2], rate))
    return arms


@dataclass
class Doc:
    seq: int
    tok: str
    sched: float
    sent: float | None = None
    accepted: float | None = None
    seen: float | None = None
    probe_sent: float | None = None  # send time of the probe that first held it


@dataclass
class Run:
    port: int
    t0: float
    stop_writes: threading.Event = field(default_factory=threading.Event)
    stop_all: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    sent: dict[str, Doc] = field(default_factory=dict)  # sent, not yet seen
    events: list[dict[str, Any]] = field(default_factory=list)
    errors: dict[str, int] = field(default_factory=dict)

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def error(self, kind: str) -> None:
        with self.lock:
            self.errors[kind] = self.errors.get(kind, 0) + 1


def open_loop(
    run: Run,
    times: list[float],
    work: Callable[[Client, int], None],
    threads: int,
    stop: threading.Event,
) -> list[threading.Thread]:
    """Run ``work(client, i)`` at each scheduled time (seconds after ``run.t0``)
    on ``threads`` workers; a late item runs as soon as a worker is free."""
    q: queue.Queue[int | None] = queue.Queue()

    def dispatch() -> None:
        for i, t in enumerate(times):
            while (d := t - run.now()) > 0:
                if stop.wait(min(d, 0.05)):
                    break
            if stop.is_set():
                break
            q.put(i)
        for _ in range(threads):
            q.put(None)

    def worker() -> None:
        c = Client(run.port)
        while (i := q.get()) is not None:
            try:
                work(c, i)
            except Exception:  # counted; the run goes on
                run.error(getattr(work, "__name__", "work"))

    ts = [threading.Thread(target=dispatch, daemon=True)]
    ts += [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    return ts


def run_arm(
    args: argparse.Namespace,
    arm_no: int,
    arm: Arm,
    port: int,
    stream: list[tuple[str, str, str]],
    queries: list[str],
) -> dict[str, Any]:
    rng = random.Random(args.seed + arm_no)
    # warm the server's search path (each query once, untimed)
    warm = Client(port)
    for q in queries[: args.warm]:
        warm.request("GET", "/search?" + urllib.parse.urlencode({"q": q, "k": 10}))
    run = Run(port, time.perf_counter())
    n_req = int(args.seconds * args.write_rate / args.batch)
    w_times = [i * args.batch / args.write_rate for i in range(n_req)]
    if n_req * args.batch > len(stream):
        raise SystemExit(f"stream has {len(stream)} documents, the arm needs {n_req * args.batch}")
    docs: list[Doc] = []
    for i in range(n_req):
        for j in range(args.batch):
            seq = i * args.batch + j
            docs.append(Doc(seq, token(arm_no, seq), w_times[i]))

    def write(c: Client, i: int) -> None:
        batch = docs[i * args.batch : (i + 1) * args.batch]
        body = {
            "docs": [
                {
                    "_id": f"fx{arm_no}-{d.seq}",
                    "title": stream[d.seq][1],
                    "text": f"{stream[d.seq][2]} {d.tok}",
                }
                for d in batch
            ],
            "refresh": arm.policy == "each",
        }
        t = run.now()
        with run.lock:
            for d in batch:
                d.sent = t
                run.sent[d.tok] = d
        status, out = c.request("POST", "/index", body)
        t_acc = run.now()
        if status != 200:
            run.error(f"index_{status}")
            return
        for d in batch:
            d.accepted = t_acc
        if arm.policy == "each":
            ev = {"kind": "refresh", "start": t, "end": t_acc, "server_s": out["refresh_s"]}
            with run.lock:
                run.events.append(ev)

    write.__name__ = "write"
    s_times: list[float] = []
    if arm.search_rate > 0:
        # Poisson arrivals at the stated rate
        t = 0.0
        while t < args.seconds:
            t += rng.expovariate(arm.search_rate)
            s_times.append(t)
    searches: list[list[float]] = [[] for _ in s_times]
    s_queries = [rng.choice(queries) for _ in s_times]

    def search(c: Client, i: int) -> None:
        t = run.now()
        status, _ = c.request(
            "GET", "/search?" + urllib.parse.urlencode({"q": s_queries[i], "k": 10})
        )
        searches[i] = [s_times[i], t, run.now(), status]

    search.__name__ = "search"

    def refresher() -> None:
        c = Client(port)
        nxt = args.refresh_interval
        while not run.stop_all.is_set():
            if run.stop_all.wait(max(0.0, nxt - run.now())):
                break
            nxt += args.refresh_interval
            t = run.now()
            status, out = c.request("POST", "/refresh")
            if status != 200:
                run.error(f"refresh_{status}")
                continue
            ev = {"kind": "refresh", "start": t, "end": run.now(), "server_s": out["refresh_s"]}
            with run.lock:
                run.events.append(ev)
            if arm.merge == "merge8" and out["segments"] - 1 > MAX_SEGMENTS:
                # out["segments"] counts the base too
                maybe_merge(c)
            if args.refresher == "fixed-delay":
                # as crawl.Poller: the next tick is an interval after this one
                # (and its merge) returned, so ticks missed during a long
                # merge are not made up back to back
                nxt = run.now() + args.refresh_interval

    def maybe_merge(c: Client) -> None:
        t = run.now()
        status, out = c.request("POST", "/_explore/merge")
        if status != 200:
            run.error(f"merge_{status}")
            return
        ev = {"kind": "merge", "start": t, "end": run.now(), "server_s": out["merge_s"]}
        ev["segments_before"] = out["segments_before"]
        with run.lock:
            run.events.append(ev)

    def each_merger() -> None:
        # policy each + merge8: the same rule, checked once a second
        c = Client(port)
        while not run.stop_all.wait(1.0):
            _, st = c.request("GET", "/_explore/state")
            if st["segments"] > MAX_SEGMENTS:
                maybe_merge(c)

    probes: list[list[float]] = []

    def prober() -> None:
        c = Client(port)
        while not run.stop_all.is_set():
            t_round = run.now()
            with run.lock:
                toks = list(run.sent)
            for lo in range(0, len(toks), PROBE_TOKENS):
                chunk = toks[lo : lo + PROBE_TOKENS]
                t = run.now()
                q = urllib.parse.urlencode({"q": " ".join(chunk), "k": len(chunk)})
                try:
                    status, out = c.request("GET", "/search?" + q)
                except OSError:
                    run.error("probe")
                    continue
                t_end = run.now()
                probes.append([t, t_end, len(chunk)])
                if status != 200:
                    run.error(f"probe_{status}")
                    continue
                hit_ids = {h["doc_id"] for h in out["hits"]}
                with run.lock:
                    for tok in chunk:
                        d = run.sent.get(tok)
                        if d is not None and f"fx{arm_no}-{d.seq}" in hit_ids:
                            d.seen, d.probe_sent = t_end, t
                            del run.sent[tok]
            if run.stop_writes.is_set() and all(d.seen is not None for d in docs):
                run.stop_all.set()
                break
            run.stop_all.wait(max(0.0, args.probe_ms / 1e3 - (run.now() - t_round)))

    states: list[dict[str, Any]] = []

    def sampler() -> None:
        c = Client(port)
        while not run.stop_all.wait(1.0):
            try:
                _, st = c.request("GET", "/_explore/state")
            except OSError:
                continue
            states.append({"t": run.now(), **st})

    stop_search = threading.Event()
    threads = open_loop(run, w_times, write, args.writer_threads, run.stop_all)
    s_threads = open_loop(run, s_times, search, args.search_threads, stop_search)
    aux = [threading.Thread(target=f, daemon=True) for f in (prober, sampler)]
    if arm.policy == "interval":
        aux.append(threading.Thread(target=refresher, daemon=True))
    elif arm.merge == "merge8":
        aux.append(threading.Thread(target=each_merger, daemon=True))
    for t in aux:
        t.start()
    for t in threads:
        t.join(args.seconds + args.drain + 60)
    run.stop_writes.set()
    writes_done = run.now()
    deadline = writes_done + args.drain
    while not run.stop_all.is_set() and run.now() < deadline:
        time.sleep(0.05)
    stop_search.set()
    run.stop_all.set()
    for t in s_threads + aux:
        t.join(30)

    return summarize(arm, args, docs, searches, probes, run, states, writes_done)


# -- summaries -------------------------------------------------------------------


def overlaps(a0: float, a1: float, windows: list[tuple[float, float]]) -> bool:
    return any(a0 < w1 and w0 < a1 for w0, w1 in windows)


def pct(xs: list[float]) -> dict[str, float] | None:
    return {k: round(v, 6) for k, v in percentiles(xs).items()} if xs else None


def by_bins(
    done: list[list[float]], states: list[dict[str, Any]], seconds: float, width: float = 10.0
) -> list[dict[str, Any]]:
    """Search service time per ``width`` seconds of the arm (by send time), with
    the most segments the state sampler saw in that bin."""
    out = []
    for b in range(int(-(-seconds // width))):
        lo, hi = b * width, (b + 1) * width
        rows = [s for s in done if lo <= s[1] < hi]
        segs = [st["segments"] for st in states if lo <= st["t"] < hi]
        out.append(
            {
                "from_s": lo,
                "ms": pct([(r[2] - r[1]) * 1e3 for r in rows]),
                "segments_max": max(segs, default=None),
            }
        )
    return out


def summarize(
    arm: Arm,
    args: argparse.Namespace,
    docs: list[Doc],
    searches: list[list[float]],
    probes: list[list[float]],
    run: Run,
    states: list[dict[str, Any]],
    writes_done: float,
) -> dict[str, Any]:
    seen = [d for d in docs if d.seen is not None]
    merges = [(e["start"], e["end"]) for e in run.events if e["kind"] == "merge"]
    refreshes = [(e["start"], e["end"]) for e in run.events if e["kind"] == "refresh"]
    done = [s for s in searches if s and s[3] == 200]
    in_merge = [s for s in done if overlaps(s[1], s[2], merges)]
    in_refresh = [
        s for s in done if not overlaps(s[1], s[2], merges) and overlaps(s[1], s[2], refreshes)
    ]
    other = [s for s in done if not overlaps(s[1], s[2], merges + refreshes)]

    def lat(rows: list[list[float]], frm: int) -> dict[str, float] | None:
        return pct([(r[2] - r[frm]) * 1e3 for r in rows])

    ev_s = {
        kind: pct([e["server_s"] for e in run.events if e["kind"] == kind])
        for kind in ("refresh", "merge")
    }
    return {
        "arm": arm.name,
        "policy": arm.policy,
        "merge": arm.merge,
        "search_rate": arm.search_rate,
        "write_rate": args.write_rate,
        "batch": args.batch,
        "seconds": args.seconds,
        "writes_done_s": round(writes_done, 3),
        "docs": len(docs),
        "docs_seen": len(seen),
        "visible_s": {
            # the honest one: from the time the write was due to the first
            # probe response that held it (a write held up by a merge counts)
            "scheduled_to_seen": pct([d.seen - d.sched for d in seen]),
            "sent_to_seen": pct([d.seen - d.sent for d in seen if d.sent is not None]),
            "accepted_to_seen": pct(
                [max(0.0, d.seen - d.accepted) for d in seen if d.accepted is not None]
            ),
            "scheduled_to_accepted": pct(
                [d.accepted - d.sched for d in docs if d.accepted is not None]
            ),
            "over_60s": sum(1 for d in seen if d.seen - d.sched > 60) + len(docs) - len(seen),
        },
        "search_ms": {
            "n_scheduled": len(searches),
            "n_ok": len(done),
            "from_scheduled": lat(done, 0),
            "service": lat(done, 1),
            "service_during_merge": lat(in_merge, 1),
            "service_during_refresh": lat(in_refresh, 1),
            "service_otherwise": lat(other, 1),
            "service_by_10s": by_bins(done, states, args.seconds),
        },
        "probe": {
            "requests": len(probes),
            "interval_ms": args.probe_ms,
            "service_ms": pct([(p[1] - p[0]) * 1e3 for p in probes]),
        },
        "events": {
            "refreshes": sum(1 for e in run.events if e["kind"] == "refresh"),
            "merges": len(merges),
            "refresh_server_s": ev_s["refresh"],
            "merge_server_s": ev_s["merge"],
            "merge_list": [
                {k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}
                for e in run.events
                if e["kind"] == "merge"
            ],
            "segments_max": max((s["segments"] for s in states), default=None),
        },
        "errors": dict(run.errors),
        "raw": {
            # seq, scheduled, sent, accepted, seen, probe sent (seconds after start)
            "docs": [
                [
                    d.seq,
                    *(
                        None if x is None else round(x, 4)
                        for x in (d.sched, d.sent, d.accepted, d.seen, d.probe_sent)
                    ),
                ]
                for d in docs
            ],
            # scheduled, sent, received, status
            "searches": [[round(x, 4) for x in s[:3]] + [s[3]] for s in searches if s],
            "events": [
                {k: round(v, 5) if isinstance(v, float) else v for k, v in e.items()}
                for e in sorted(run.events, key=lambda e: e["start"])
            ],
            "states": [
                {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}
                for s in states
            ],
        },
    }


# -- the run ----------------------------------------------------------------------


def save_json(results: Path, name: str, obj: dict[str, Any]) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)
    dest = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if dest:
        Path(dest).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(dest) / path.name)
    return path


def run_main(args: argparse.Namespace) -> dict[str, Any]:
    from search_engine import InvertedIndex
    from search_engine.live import LiveIndex

    if args.client_cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(c) for c in args.client_cpus.split(",")})
    arms = parse_arms(args.arms, args.search_rate)
    need_stream = int(args.seconds * args.write_rate)
    need = args.base + args.preload + need_stream
    t = time.perf_counter()
    docs = []
    for d in iter_docs(Path(args.docs), args.cs_only):
        docs.append(d)
        if len(docs) >= need:
            break
    if len(docs) < need:
        raise SystemExit(f"{args.docs}: {len(docs)} documents, need {need}")
    load_s = time.perf_counter() - t
    base_docs = docs[: args.base]
    preload = docs[args.base : args.base + args.preload]
    stream = docs[args.base + args.preload :]
    rng = random.Random(args.seed)
    queries = [d[1] for d in rng.sample(base_docs, min(args.queries, len(base_docs))) if d[1]]

    out: dict[str, Any] = {
        "kind": "exploration, not scored",
        "plan": "DESIGN.md section 10, 'Plan: updates visible within 60 s'",
        "machine": machine(),
        "config": {
            k: v
            for k, v in vars(args).items()
            if k not in ("cmd", "work_dir", "results_dir") and not callable(v)
        },
        "source": "arXiv metadata 2021 snapshot (CC0), "
        + ("cs.* primary" if args.cs_only else "every category")
        + ", file order"
        if not str(args.docs).endswith(".jsonl")
        else str(args.docs),
        "max_segments": MAX_SEGMENTS,
        "phase": "setup",
        "arms": [],
    }
    work = Path(tempfile.mkdtemp(prefix="fresh-", dir=args.work_dir))
    try:
        t = time.perf_counter()
        ix = InvertedIndex()
        for i, title, text in base_docs:
            ix.add(i, f"{title} {text}".strip())
        ix.build()
        base = work / "base.idx"
        ix.save(str(base))
        del ix
        base_s = time.perf_counter() - t
        t = time.perf_counter()
        template = work / "template"
        with LiveIndex.open(template, base=base) as li:
            for i, title, text in preload:
                li.add(i, f"{title} {text}".strip())
            li.refresh()
        out["setup"] = {
            "load_docs_s": round(load_s, 3),
            "base_docs": len(base_docs),
            "base_build_s": round(base_s, 3),
            "base_file_bytes": base.stat().st_size,
            "preload_docs": len(preload),
            "preload_build_s": round(time.perf_counter() - t, 3),
            "stream_docs_available": len(stream),
            "queries": len(queries),
        }
        out["phase"] = "arms"
        save_json(Path(args.results_dir), args.out, out)
        for n, arm in enumerate(arms):
            live_dir = work / f"arm{n}"
            shutil.copytree(template, live_dir)
            (live_dir / "LOCK").unlink(missing_ok=True)
            p, port = start_server(args, live_dir, base)
            try:
                row = run_arm(args, n, arm, port, stream, queries)
            finally:
                reap(p)
            out["arms"].append(row)
            v = row["visible_s"]["scheduled_to_seen"] or {"p50": -1, "p99": -1, "max": -1}
            print(
                f"{arm.name}: {row['docs_seen']}/{row['docs']} seen, visible p50 "
                f"{v['p50']:.3f} s p99 {v['p99']:.3f} s max {v['max']:.3f} s; "
                f"search p99 {(row['search_ms']['service'] or {}).get('p99')} ms; "
                f"merges {row['events']['merges']} errors {row['errors']}",
                flush=True,
            )
            save_json(Path(args.results_dir), args.out, out)
            shutil.rmtree(live_dir, ignore_errors=True)
        out["phase"] = "done"
        print(f"wrote {save_json(Path(args.results_dir), args.out, out)}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="(internal) the server an arm talks to")
    s.add_argument("--port", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--docs", default="data/arxiv", help="parquet, directory of them, or .jsonl")
    r.add_argument("--cs-only", action="store_true", help="cs.* primary papers only")
    r.add_argument("--base", type=int, default=1_000_000)
    r.add_argument("--preload", type=int, default=50_000)
    r.add_argument("--seconds", type=float, default=90.0)
    r.add_argument("--write-rate", type=float, default=10.0, help="documents a second")
    r.add_argument("--batch", type=int, default=1, help="documents per POST /index")
    r.add_argument("--search-rate", type=float, default=50.0, help="background searches a second")
    r.add_argument("--refresh-interval", type=float, default=1.0)
    r.add_argument(
        "--refresher",
        choices=("fixed-delay", "fixed-rate"),
        default="fixed-delay",
        help="fixed-delay: next refresh an interval after the last returned (crawl.Poller's "
        "rule); fixed-rate: on a fixed grid, missed ticks made up at once (the runs at "
        "aec8e56, before this option)",
    )
    r.add_argument("--probe-ms", type=float, default=50.0)
    r.add_argument("--drain", type=float, default=60.0)
    r.add_argument(
        "--arms",
        default="idle_each:each:none:0,each:each:none,interval:interval:merge8",
        help="name:policy:merge[:search_rate],...",
    )
    r.add_argument("--writer-threads", type=int, default=8)
    r.add_argument("--search-threads", type=int, default=16)
    r.add_argument("--queries", type=int, default=2000)
    r.add_argument("--warm", type=int, default=200)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--server-cpus", default="", help="taskset list for the server (Linux)")
    r.add_argument("--client-cpus", default="", help="comma list for this process (Linux)")
    r.add_argument("--start-timeout", type=float, default=300.0)
    r.add_argument("--work-dir", default=None)
    r.add_argument("--results-dir", default=str(RESULTS))
    r.add_argument("--out", default="freshness_explore")
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    ap = parser()
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        serve_main(args.port)
        return None
    if not args.out.endswith("_explore"):
        ap.error("--out must end with _explore (exploration files only)")
    return run_main(args)


if __name__ == "__main__":
    main()
