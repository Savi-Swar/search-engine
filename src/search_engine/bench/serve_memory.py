"""Memory and latency of the demo API server, from a cold start.

    uv run python -m search_engine.bench.serve_memory --dir data/demo \\
        --queries data/beir/scidocs/queries.jsonl --label mapped --out serve_memory_mapped

Starts ``uvicorn search_engine.serve:app`` the way ``scripts/demo-tunnel.sh``
configures it (live index over ``bm25.idx``, ``docs.jsonl`` snippets, speller,
autocomplete), without the crawler, the click log or public mode, on a copy of
the live directory so the running demo is never touched. Before the server
starts, every data file is dropped from the page cache (``memprobe.evict``) and
the share still cached is recorded. Then it sends the first ``--n`` queries of
the file one at a time to ``/search`` (BM25, ``k = 10``) three times: the first
pass reads the index from disk as it goes (cold), the later ones find it in
memory (warm).

``--dense`` also loads the directory's dense index (``dense.hnsw`` with
``dense_ids.npy`` or ``dense_ids.json``, and the query encoder on
``--dense-device``), and ``--mode dense`` or ``--mode hybrid`` sends the
queries to that mode. The dense files are dropped from the page cache and
their cached share recorded like the others.

Memory is the server's footprint (``memprobe.memory``: what Activity Monitor
shows, dirty and compressed pages, not clean file-backed page cache), its peak,
and its resident set, after loading and after each pass. Latency is measured
by the client over HTTP on the same machine, next to the server's own
``took_ms``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from search_engine.bench.load import load_queries
from search_engine.bench.memprobe import cache_resident, evict, memory
from search_engine.bench.util import machine, percentiles, save

MB = 2**20


def tilde(path: str | Path) -> str:
    """``path`` with the home directory written as ``~``, for committed results."""
    home = str(Path.home())
    return "~" + str(path)[len(home) :] if str(path).startswith(home) else str(path)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def index_version(path: Path) -> int:
    with path.open("rb") as f:
        head = f.read(8)
    return int.from_bytes(head[4:8], "little")


def mem_mb(pid: int) -> dict[str, float]:
    return {k: round(v / MB, 1) for k, v in memory(pid).items()}


def dense_files(d: Path) -> tuple[Path, Path]:
    """The dense index in a demo directory and its id table: the mapped
    ``.npy`` when there is one (what ``demo-tunnel.sh`` picks), else the JSON."""
    ids = d / "dense_ids.npy"
    return d / "dense.hnsw", ids if ids.exists() else d / "dense_ids.json"


def run_pass(client: httpx.Client, queries: list[str], k: int, mode: str = "bm25") -> dict:
    external, internal = [], []
    errors = 0
    digest = hashlib.sha256()
    for q in queries:
        t = time.perf_counter()
        r = client.get("/search", params={"q": q, "k": k, "mode": mode})
        external.append((time.perf_counter() - t) * 1000)
        if r.status_code != 200:
            errors += 1
            continue
        body = r.json()
        internal.append(body["took_ms"])
        # Same ids in the same order with scores equal to 4 decimals, for every
        # query, gives the same digest: how the two builds' answers are compared.
        hits = [(h["doc_id"], round(h["score"], 4)) for h in body["hits"]]
        digest.update(json.dumps([q, hits]).encode())
    return {
        "queries": len(queries),
        "errors": errors,
        "external_latency_ms": percentiles(external),
        "server_took_ms": percentiles(internal),
        "results_sha256": digest.hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True, help="a build_demo directory")
    ap.add_argument("--index", type=Path, help="base index (default DIR/bm25.idx)")
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--dense", action="store_true", help="load DIR's dense index too")
    ap.add_argument("--dense-device", default="cpu", help="torch device of the query encoder")
    ap.add_argument(
        "--server-src",
        type=Path,
        help="run the server on the package in this src/ directory (another checkout)",
    )
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode != "bm25" and not args.dense:
        ap.error(f"--mode {args.mode} needs --dense")

    index = args.index or args.dir / "bm25.idx"
    docs = args.dir / "docs.jsonl"
    files = [index, docs, args.dir / "speller.bin", args.dir / "autocomplete.bin"]
    sidecar = docs.with_name(docs.name + ".ids")
    if sidecar.exists():
        files.append(sidecar)
    if args.dense:
        files.extend(dense_files(args.dir))
    files = [f for f in files if f.exists()]
    queries = load_queries(args.queries)[: args.n]

    live = Path(tempfile.mkdtemp(prefix="serve-memory-"))
    shutil.copytree(args.dir / "live", live, dirs_exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SE_") or k in ("SE_BG_WORK", "SE_RUN_ENV", "SE_SLOT_GATE")
    }
    env.update(
        SE_LIVE_INDEX=str(live),
        SE_LIVE_BASE=str(index),
        SE_DOCS=str(docs),
        SE_SPELLER=str(args.dir / "speller.bin"),
        SE_AUTOCOMPLETE=str(args.dir / "autocomplete.bin"),
    )

    if args.dense:
        dense_index, dense_ids = dense_files(args.dir)
        env.update(
            SE_DENSE_INDEX=str(dense_index),
            SE_DENSE_IDS=str(dense_ids),
            SE_DENSE_DEVICE=args.dense_device,
        )

    if args.server_src:
        env["PYTHONPATH"] = str(args.server_src.resolve())
    server_tree = args.server_src.resolve().parent if args.server_src else Path.cwd()
    server_commit = subprocess.run(
        ["git", "-C", str(server_tree), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(server_tree), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    ).stdout.strip()

    probe = "import hashlib, search_engine._core as c; " + (
        "print(c.__file__, hashlib.sha256(open(c.__file__, 'rb').read()).hexdigest())"
    )
    ext_path, ext_sha = subprocess.run(
        [sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True
    ).stdout.split()

    for f in files:
        evict(f)
    cached_before = {f.name: round(cache_resident(f), 4) for f in files}
    box_before = machine()
    port = free_port()
    t0 = time.perf_counter()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "search_engine.serve:app", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60)
        health = None
        while time.perf_counter() - t0 < 600:
            if server.poll() is not None:
                raise SystemExit(f"server exited: {server.stderr.read().decode()[-2000:]}")
            try:
                health = client.get("/health").json()
                break
            except httpx.TransportError:
                time.sleep(0.2)
        if health is None:
            raise SystemExit("server did not come up in 600 s")
        startup_s = time.perf_counter() - t0
        stages = {"after_load": mem_mb(server.pid)}
        passes = []
        for i in range(args.passes):
            p = run_pass(client, queries, args.k, args.mode)
            p["pass"] = i + 1
            passes.append(p)
            stages[f"after_pass_{i + 1}"] = mem_mb(server.pid)
            print(
                f"pass {i + 1}: p50 {p['external_latency_ms']['p50']:.2f} ms, "
                f"p99 {p['external_latency_ms']['p99']:.2f} ms, "
                f"footprint {stages[f'after_pass_{i + 1}']['footprint']:.0f} MB",
                flush=True,
            )
        cached_after = {f.name: round(cache_resident(f), 4) for f in files}
    finally:
        server.terminate()
        server.wait(timeout=60)
        shutil.rmtree(live, ignore_errors=True)

    payload = {
        "label": args.label,
        "server_code": {
            "commit": server_commit,
            "uncommitted_changes": bool(dirty),
            "extension": tilde(ext_path),
            "extension_sha256": ext_sha,
        },
        "index_file": {"name": index.name, "version": index_version(index)},
        "file_bytes": {f.name: f.stat().st_size for f in files},
        "queries": {
            "file": tilde(args.queries),
            "n": len(queries),
            "k": args.k,
            "mode": args.mode,
        },
        "dense": (
            {
                "index_version": index_version(dense_files(args.dir)[0]),
                "ids_file": dense_files(args.dir)[1].name,
                "encoder_device": args.dense_device,
            }
            if args.dense
            else None
        ),
        "server_health": health,
        "startup_s": startup_s,
        "page_cache_share_before_start": cached_before,
        "page_cache_share_after": cached_after,
        "memory_mb": stages,
        "passes": passes,
        "box_before": box_before,
        "machine": machine(),
    }
    print(f"startup {startup_s:.1f} s; after load {stages['after_load']}")
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
