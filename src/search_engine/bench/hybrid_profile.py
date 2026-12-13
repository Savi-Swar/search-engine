"""Where the page's hybrid request spends its time, and which part stops it scaling.

    uv run --group bench python -m search_engine.bench.hybrid_profile scidocs \\
        --out hybrid_profile_scidocs

Meant for a 4-core offload runner, not the laptop. Over a BEIR corpus (SciDocs,
whose queries are the demo load's) it builds the BM25 index, encodes every
document with the demo's bi-encoder on the CPU and builds the HNSW, then:

1. **Stages, one thread.** For each query, the wall and process-CPU time of
   every step of the public page's interleaved request (``/search?mode=hybrid&
   interleave=bm25,hybrid``): BM25 at k = 10 (the "bm25" list), BM25 at depth
   100 and the query encoding and HNSW at ``ef`` = 128, depth 100 (the
   "hybrid" list), reciprocal rank fusion, the team draft, the click-log
   write, and building and serialising the response.
2. **Stages under concurrency, in process.** T threads call one stage in a
   loop; calls per second by T. A stage whose rate stops rising with T while
   cores are idle is serialised (the GIL, a lock or a shared thread pool).
   Encoding and the whole request are measured with torch's default intra-op
   threads and again with one.
3. **Over HTTP.** The real server (one uvicorn process, as the demo runs it,
   with the demo's environment) driven by ``bench.load`` at each
   ``--concurrency`` with the page's request; once with torch's defaults and
   once with ``OMP_NUM_THREADS=1``. During one extra window at the highest
   concurrency, py-spy samples the server: all non-idle samples, and the
   samples whose thread holds the GIL, each grouped by the stage on the stack.

The corpus is far smaller than the demo's 2M documents, so the BM25 and HNSW
shares here are lower bounds for the demo; the encoder, fusion, click log and
response do not depend on corpus size. Results go to ``results/<out>.json``
and, when ``$OUT`` is set (an offload run), a copy there.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from search_engine.bench.util import machine, save

STAGES = (
    "bm25_k10",
    "bm25_depth100",
    "encode",
    "hnsw_depth100",
    "rrf",
    "team_draft",
    "click_log",
    "response",
)
# Leaf-first: the first rule that matches a frame names the sample's stage.
CATEGORIES = (
    ("encode", ("torch", "sentence_transformers", "transformers/", "tokenizers")),
    ("hnsw", ("search_dense",)),
    ("bm25", ("search_bm25", "live.py")),
    ("rrf", ("fusion.py",)),
    ("team_draft", ("team_draft",)),
    ("click_log", ("clicks.py",)),
    ("docstore", ("docstore.py",)),
    ("response", ("pydantic", "jsonable_encoder", "serialize_response", "json/encoder")),
    ("handler", ("search_engine/serve.py",)),
    ("http_and_loop", ("starlette", "uvicorn", "h11", "httptools", "anyio", "asyncio", "fastapi")),
)


def categorise(stack: str) -> str:
    frames = stack.split(";")
    for frame in reversed(frames):
        for name, keys in CATEGORIES:
            if any(k in frame for k in keys):
                return name
    return "other"


def summarise_pyspy(raw: str) -> dict:
    """py-spy ``--format raw`` (collapsed stacks, ``frames count`` per line):
    samples per stage and the most sampled leaf frames."""
    by_stage: Counter[str] = Counter()
    leaves: Counter[str] = Counter()
    total = 0
    for line in raw.splitlines():
        stack, _, n = line.rpartition(" ")
        if not stack or not n.isdigit():
            continue
        c = int(n)
        total += c
        by_stage[categorise(stack)] += c
        leaves[stack.split(";")[-1]] += c
    return {
        "samples": total,
        "share_by_stage": {k: v / total for k, v in by_stage.most_common()} if total else {},
        "top_leaves": [[k, v / total] for k, v in leaves.most_common(15)] if total else [],
    }


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * p))]


def brief(r: dict) -> dict:
    ext, srv = r.get("external_latency_ms") or {}, r.get("server_took_ms") or {}
    return {
        "qps": r.get("qps"),
        "p50_ms": ext.get("p50"),
        "p99_ms": ext.get("p99"),
        "server_p99_ms": srv.get("p99"),
        "errors": r.get("errors"),
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stage_times(fns: dict[str, Callable[[int], object]], n: int) -> dict:
    """Per stage: median and p99 wall ms, and mean process-CPU ms (all threads,
    so torch's intra-op workers count), over queries 0..n-1."""
    out = {}
    for name, fn in fns.items():
        fn(0)  # warm
        wall, cpu = [], []
        for i in range(n):
            c0, t0 = time.process_time(), time.perf_counter()
            fn(i)
            wall.append((time.perf_counter() - t0) * 1e3)
            cpu.append((time.process_time() - c0) * 1e3)
        out[name] = {
            "wall_ms_p50": statistics.median(wall),
            "wall_ms_p99": pct(wall, 0.99),
            "wall_ms_mean": statistics.fmean(wall),
            "cpu_ms_mean": statistics.fmean(cpu),
        }
    return out


def concurrent_rate(fn: Callable[[int], object], n: int, threads: int, seconds: float) -> dict:
    stop = time.perf_counter() + seconds
    counts = [0] * threads

    def work(t: int) -> None:
        rng = random.Random(t)
        while time.perf_counter() < stop:
            fn(rng.randrange(n))
            counts[t] += 1

    c0, t0 = time.process_time(), time.perf_counter()
    ts = [threading.Thread(target=work, args=(t,)) for t in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    el = time.perf_counter() - t0
    return {
        "threads": threads,
        "calls_per_s": sum(counts) / el,
        "cores_busy": (time.process_time() - c0) / el,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", default="scidocs", nargs="?")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--stage-queries", type=int, default=300)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 32])
    ap.add_argument("--thread-seconds", type=float, default=4)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--no-pyspy", action="store_true")
    ap.add_argument("--out", default="hybrid_profile_scidocs")
    args = ap.parse_args(argv)

    import torch

    from search_engine import Hnsw, InvertedIndex, beir
    from search_engine.bench import load
    from search_engine.clicks import ClickLog, team_draft
    from search_engine.dense import Encoder
    from search_engine.fusion import rrf
    from search_engine.serve import Engine, Hit, SearchResponse

    t_start = time.perf_counter()
    d = beir.download(args.dataset)
    ids, texts = [], []
    ix = InvertedIndex()
    for doc_id, text in beir.iter_corpus(d):
        ix.add(doc_id, text)
        ids.append(doc_id)
        texts.append(text)
    ix.build()
    queries = list(beir.load_queries(d).values())
    enc = Encoder(args.model, device="cpu")
    t0 = time.perf_counter()
    emb = enc.encode(texts, batch_size=64)
    encode_corpus_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    hnsw = Hnsw(emb, m=16, ef_construction=200)
    build_hnsw_s = time.perf_counter() - t0
    qvec = enc.encode(queries, query=True)
    torch_threads = torch.get_num_threads()
    print(
        f"{len(ids)} docs, {len(queries)} queries; encode {encode_corpus_s:.0f} s, "
        f"hnsw {build_hnsw_s:.0f} s; torch threads {torch_threads}",
        flush=True,
    )

    work = Path(tempfile.mkdtemp(prefix="hybrid_profile_"))
    shutil.copy(d / "corpus.jsonl", work / "docs.jsonl")
    clicks = ClickLog(work / "clicks_inproc.jsonl")
    from search_engine.docstore import DocStore

    docs = DocStore(work / "docs.jsonl")
    e = Engine(lexical=ix, dense=hnsw, dense_ids=ids, encoder=enc, docs=docs, clicks=clicks)  # type: ignore[arg-type]
    nq = min(args.stage_queries, len(queries))
    b10 = [ix.search(queries[i], 10) for i in range(len(queries))]
    b100 = [ix.search(queries[i], 100) for i in range(len(queries))]
    dense_lists = []
    for i in range(len(queries)):
        r, dist = hnsw.search(np.ascontiguousarray(qvec[i]), k=100, ef=128)
        dense_lists.append([(ids[j], 1.0 - x) for j, x in zip(r, dist, strict=True)])
    fused = [rrf([b100[i], dense_lists[i]])[:10] for i in range(len(queries))]
    rng = random.Random(0)
    drafts = [
        team_draft([x for x, _ in b10[i]], [x for x, _ in fused[i]], 10, rng)
        for i in range(len(queries))
    ]

    def response(i: int) -> str:
        docs_i, teams = drafts[i]
        hits = [
            Hit(
                doc_id=x,
                score=float(10 - j),
                title=e.docs.get(x, {}).get("title", ""),
                snippet=e.docs.get(x, {}).get("text", "")[:300],
                team=t,
            )
            for j, (x, t) in enumerate(zip(docs_i, teams, strict=True))
        ]
        return SearchResponse(
            query=queries[i],
            mode="hybrid",
            hits=hits,
            took_ms=1.0,
            query_id="x",
            interleave=["bm25", "hybrid"],
        ).model_dump_json()

    fns: dict[str, Callable[[int], object]] = {
        "bm25_k10": lambda i: e.search_bm25(queries[i], 10),
        "bm25_depth100": lambda i: e.search_bm25(queries[i], 100),
        "encode": lambda i: enc.encode([queries[i]], query=True),
        "hnsw_depth100": lambda i: hnsw.search(np.ascontiguousarray(qvec[i]), k=100, ef=128),
        "rrf": lambda i: rrf([b100[i], dense_lists[i]]),
        "team_draft": lambda i: team_draft(
            [x for x, _ in b10[i]], [x for x, _ in fused[i]], 10, random.Random(i)
        ),
        "click_log": lambda i: clicks.log_impression(
            queries[i], "bm25", "hybrid", drafts[i][0], drafts[i][1]
        ),
        "response": response,
    }

    def request(i: int) -> str:
        """The interleaved handler's work, without HTTP."""
        q = queries[i]
        a = [x for x, _ in e.search(q, "bm25", 10)]
        b = [x for x, _ in e.search(q, "hybrid", 10)]
        dr = team_draft(a, b, 10, random.Random(i))
        clicks.log_impression(q, "bm25", "hybrid", dr[0], dr[1])
        return response(i)

    stages = stage_times({**fns, "whole_request": request}, nq)
    print(json.dumps({k: round(v["wall_ms_p50"], 3) for k, v in stages.items()}), flush=True)

    conc: dict[str, list[dict]] = {}
    for name in ("bm25_depth100", "encode", "hnsw_depth100", "whole_request"):
        fn = request if name == "whole_request" else fns[name]
        conc[name] = [concurrent_rate(fn, nq, t, args.thread_seconds) for t in args.threads]
    torch.set_num_threads(1)
    for name in ("encode", "whole_request"):
        fn = request if name == "whole_request" else fns[name]
        conc[f"{name}_torch_1_thread"] = [
            concurrent_rate(fn, nq, t, args.thread_seconds) for t in args.threads
        ]
    stages_1 = stage_times({"encode": fns["encode"], "whole_request": request}, nq)
    torch.set_num_threads(torch_threads)
    for k, rows in conc.items():
        print(k, [(r["threads"], round(r["calls_per_s"]), round(r["cores_busy"], 2)) for r in rows])

    # -- over HTTP: the real server, the page's request ----------------------
    ix.save(str(work / "bm25.idx"))
    hnsw.save(str(work / "dense.hnsw"))
    (work / "dense_ids.json").write_text(json.dumps(ids))
    qfile = work / "queries.jsonl"
    qfile.write_text("".join(json.dumps({"text": q}) + "\n" for q in queries))
    pyspy = shutil.which("py-spy") or str(Path(sys.executable).parent / "py-spy")
    http: dict[str, list[dict]] = {}
    profiles: dict[str, dict] = {}
    for variant, extra in (("torch_default", {}), ("omp_1_thread", {"OMP_NUM_THREADS": "1"})):
        port = free_port()
        env = {
            **os.environ,
            "SE_LEXICAL_INDEX": str(work / "bm25.idx"),
            "SE_DENSE_INDEX": str(work / "dense.hnsw"),
            "SE_DENSE_IDS": str(work / "dense_ids.json"),
            "SE_DENSE_MODEL": args.model,
            "SE_DENSE_DEVICE": "cpu",
            "SE_DOCS": str(work / "docs.jsonl"),
            "SE_CLICK_LOG": str(work / f"clicks_{variant}.jsonl"),
            "SE_INTERLEAVE": "bm25,hybrid",
            **extra,
        }
        server = subprocess.Popen(
            [
                *(sys.executable, "-m", "uvicorn", "search_engine.serve:app"),
                *("--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"),
            ],
            env=env,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            import httpx

            for _ in range(600):
                try:
                    if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise SystemExit("server did not come up")
            rows = []
            for c in args.concurrency:
                r = asyncio.run(
                    load.run(
                        url,
                        queries,
                        "hybrid",
                        10,
                        c,
                        args.seconds,
                        args.warmup,
                        interleave="bm25,hybrid",
                    )
                )
                rows.append({"concurrency": c, **r})
                print(variant, c, brief(r), flush=True)
            http[variant] = rows
            if variant == "torch_default" and not args.no_pyspy:
                c = max(args.concurrency)
                for label, flags in (("all", []), ("gil", ["--gil"])):
                    raw = work / f"pyspy_{label}.txt"
                    cmd = [pyspy, "record", "--pid", str(server.pid), "--duration"]
                    cmd += [str(int(args.seconds)), "--rate", "100", "--format", "raw"]
                    cmd += ["--nonblocking", "-o", str(raw), *flags]
                    if os.geteuid() != 0:
                        cmd = ["sudo", "-n", *cmd]
                    spy = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
                    r = asyncio.run(
                        load.run(
                            url,
                            queries,
                            "hybrid",
                            10,
                            c,
                            args.seconds,
                            1.0,
                            interleave="bm25,hybrid",
                        )
                    )
                    spy.wait(timeout=args.seconds + 60)
                    prof = (
                        summarise_pyspy(raw.read_text()) if raw.exists() else {"error": "no output"}
                    )
                    prof["load"] = brief(r)
                    profiles[label] = prof
                    print(
                        "py-spy",
                        label,
                        json.dumps(prof.get("share_by_stage", prof)),
                        flush=True,
                    )
        finally:
            server.terminate()
            server.wait(timeout=30)

    payload = {
        "machine": machine(),
        "dataset": args.dataset,
        "documents": len(ids),
        "queries": len(queries),
        "model": args.model,
        "torch_threads_default": torch_threads,
        "encode_corpus_s": encode_corpus_s,
        "build_hnsw_s": build_hnsw_s,
        "stages_one_thread": stages,
        "stages_one_thread_torch_1": stages_1,
        "concurrency_in_process": conc,
        "http": http,
        "pyspy_highest_concurrency": profiles,
        "seconds_total": time.perf_counter() - t_start,
    }
    path = save(args.out, payload)
    if out := os.environ.get("OUT"):
        shutil.copy(path, Path(out) / path.name)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
