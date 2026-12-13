"""The ONNX Runtime query encoder against torch: same vectors, same ranking, how much faster.

    uv run --no-sync python -m search_engine.bench.onnx_encoder_eval quality
    uv run --no-sync python -m search_engine.bench.onnx_encoder_eval speed

Both parts export bge-small with ``search_engine.onnx_encoder`` (fp32 and the
dynamic int8 copy) and first check **equivalence** on all of BEIR SciDocs'
queries: the cosine between each query's torch vector and its ONNX vector.

``quality``: the SciDocs corpus is encoded once with torch (the demo's corpus
vectors are torch's) into one HNSW; each query encoder then ranks the judged
test queries, dense alone (HNSW ``ef`` 128, top 100) and hybrid (reciprocal
rank fusion of BM25's top 100 and the dense top 100, as the demo does), and
nDCG@10 and recall@100 are reported per encoder. Only the query side changes.

``speed``: on one machine in one job, (1) batch-1 query encoding, median and
p99 ms over the queries, the three encoders in rotation; (2) calls per second
by thread count in one process; (3) the real server (``search_engine.serve``,
one uvicorn process) over the first ``--docs`` SciDocs documents, driven by
``bench.load`` with the page's interleaved request at each ``--concurrency``,
the arms in the order torch, fp32, int8, int8, fp32, torch so every gain can
be read in both run orders. The corpus subset only shrinks BM25 and HNSW,
which the runner profile measured at under 2% of the request.

Results go to ``results/onnx_encoder_<part>.json`` and a copy to ``$OUT``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from search_engine.bench.util import machine, save

ENCODERS = ("torch", "fp32", "int8")


def cosines(a: np.ndarray, b: np.ndarray) -> dict:
    c = np.sum(a * b, axis=1)
    return {
        "min": float(c.min()),
        "mean": float(c.mean()),
        "max_abs_diff": float(np.abs(a - b).max()),
    }


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * p))]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rate(fn: Callable[[int], object], n: int, threads: int, seconds: float) -> dict:
    stop = time.perf_counter() + seconds
    counts = [0] * threads

    def work(t: int) -> None:
        i = t
        while time.perf_counter() < stop:
            fn(i % n)
            i += threads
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
    ap.add_argument("part", choices=["quality", "speed"])
    ap.add_argument("--dataset", default="scidocs")
    ap.add_argument("--docs", type=int, default=5000, help="speed: corpus subset size")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 32])
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["torch=torch", "fp32=fp32", "int8=int8"],
        help="speed: label=encoder[,ENV=VALUE...]; encoder is torch, fp32 or int8",
    )
    ap.add_argument(
        "--order", nargs="+", help="speed: arm labels in run order (default: arms, then reversed)"
    )
    ap.add_argument("--server-cpus", help="speed: taskset list for the server, e.g. 0,1 (Linux)")
    ap.add_argument("--client-cpus", help="speed: CPUs for this process, the load generator")
    ap.add_argument("--skip-encode-bench", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    from search_engine import Hnsw, InvertedIndex, beir
    from search_engine.dense import DEFAULT_MODEL, Encoder
    from search_engine.onnx_encoder import OnnxEncoder, export, quantize

    t_start = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="onnx_eval_"))
    onnx_dir = work / "onnx"
    t0 = time.perf_counter()
    export(onnx_dir)
    quantize(onnx_dir)
    export_s = time.perf_counter() - t0
    sizes = {p.name: p.stat().st_size for p in onnx_dir.iterdir()}
    enc: dict[str, object] = {
        "torch": Encoder(DEFAULT_MODEL, device="cpu"),
        "fp32": OnnxEncoder(onnx_dir, "fp32"),
        "int8": OnnxEncoder(onnx_dir, "int8"),
    }
    d = beir.download(args.dataset)
    all_queries = list(beir.load_queries(d).values())
    qv = {name: e.encode(all_queries, batch_size=64, query=True) for name, e in enc.items()}  # type: ignore[attr-defined]
    equivalence = {
        "queries": len(all_queries),
        "fp32_vs_torch": cosines(qv["torch"], qv["fp32"]),
        "int8_vs_torch": cosines(qv["torch"], qv["int8"]),
    }
    print("equivalence", json.dumps(equivalence), flush=True)
    payload: dict = {
        "machine": machine(),
        "dataset": args.dataset,
        "model": DEFAULT_MODEL,
        "export_seconds": export_s,
        "onnx_files_bytes": sizes,
        "equivalence": equivalence,
    }

    if args.part == "quality":
        from search_engine.evaluation import ndcg_at_k, recall_at_k
        from search_engine.fusion import rrf

        ids, texts = [], []
        ix = InvertedIndex()
        for doc_id, text in beir.iter_corpus(d):
            ix.add(doc_id, text)
            ids.append(doc_id)
            texts.append(text)
        ix.build()
        t0 = time.perf_counter()
        emb = enc["torch"].encode(texts, batch_size=64)  # type: ignore[attr-defined]
        payload["encode_corpus_torch_s"] = time.perf_counter() - t0
        hnsw = Hnsw(emb, m=16, ef_construction=200)
        queries, qrels = beir.judged_queries(d, beir.split_for(args.dataset))
        qids = list(queries)
        bm25 = {q: ix.search(queries[q], 100) for q in qids}
        metrics = {}
        for name, e in enc.items():
            vecs = e.encode([queries[q] for q in qids], batch_size=64, query=True)  # type: ignore[attr-defined]
            dense, hybrid = {}, {}
            for q, v in zip(qids, vecs, strict=True):
                r, dist = hnsw.search(np.ascontiguousarray(v), k=100, ef=128)
                dense[q] = [(ids[j], 1.0 - x) for j, x in zip(r, dist, strict=True)]
                hybrid[q] = rrf([bm25[q], dense[q]])[:100]
            metrics[name] = {
                "dense_ndcg10": ndcg_at_k(dense, qrels, 10),
                "dense_recall100": recall_at_k(dense, qrels, 100),
                "hybrid_ndcg10": ndcg_at_k(hybrid, qrels, 10),
                "hybrid_recall100": recall_at_k(hybrid, qrels, 100),
            }
            print(name, json.dumps(metrics[name]), flush=True)
        payload |= {"documents": len(ids), "judged_queries": len(qids), "metrics": metrics}
        payload["delta_vs_torch"] = {
            name: {k: metrics[name][k] - metrics["torch"][k] for k in metrics[name]}
            for name in ("fp32", "int8")
        }

    else:
        from search_engine.bench import load

        if not args.skip_encode_bench:
            n = len(all_queries)
            single: dict[str, list[float]] = {k: [] for k in ENCODERS}
            for name in ENCODERS:  # warm each
                enc[name].encode(all_queries[:8], batch_size=1, query=True)  # type: ignore[attr-defined]
            for i in range(min(n, 600)):
                for name in ENCODERS if i % 2 == 0 else reversed(ENCODERS):
                    t0 = time.perf_counter()
                    enc[name].encode([all_queries[i]], batch_size=1, query=True)  # type: ignore[attr-defined]
                    single[name].append((time.perf_counter() - t0) * 1e3)
            payload["encode_batch1_ms"] = {
                k: {
                    "p50": statistics.median(v),
                    "p99": pct(v, 0.99),
                    "mean": statistics.fmean(v),
                    "n": len(v),
                }
                for k, v in single.items()
            }
            print("batch1", json.dumps(payload["encode_batch1_ms"]), flush=True)
            payload["encode_rate_by_threads"] = {
                name: [
                    rate(
                        lambda i, e=enc[name]: e.encode([all_queries[i]], batch_size=1, query=True),  # type: ignore[attr-defined]
                        n,
                        t,
                        4.0,
                    )
                    for t in args.threads
                ]
                for name in ENCODERS
            }
            for name, rows in payload["encode_rate_by_threads"].items():
                print(
                    name,
                    [
                        (r["threads"], round(r["calls_per_s"]), round(r["cores_busy"], 2))
                        for r in rows
                    ],
                    flush=True,
                )

        # The real server over a corpus subset, torch corpus vectors, one HNSW for all arms.
        lines = (d / "corpus.jsonl").read_text().splitlines()[: args.docs]
        (work / "docs.jsonl").write_text("\n".join(lines) + "\n")
        ids, texts = [], []
        ix = InvertedIndex()
        for line in lines:
            doc = json.loads(line)
            text = f"{doc.get('title') or ''} {doc.get('text') or ''}".strip()
            ix.add(doc["_id"], text)
            ids.append(doc["_id"])
            texts.append(text)
        ix.build()
        ix.save(str(work / "bm25.idx"))
        Hnsw(enc["torch"].encode(texts, batch_size=64), m=16, ef_construction=200).save(  # type: ignore[attr-defined]
            str(work / "dense.hnsw")
        )
        (work / "dense_ids.json").write_text(json.dumps(ids))
        del enc
        import httpx

        arms: dict[str, tuple[str, dict[str, str]]] = {}
        for spec in args.arms:
            label, _, rest = spec.partition("=")
            encoder, *kvs = rest.split(",")
            assert encoder in ENCODERS, spec
            arms[label] = (encoder, dict(kv.split("=", 1) for kv in kvs))
        order = args.order or [*arms, *reversed(arms)]
        if args.client_cpus:
            os.sched_setaffinity(0, {int(c) for c in args.client_cpus.split(",")})
        topology = subprocess.run(["lscpu", "-e"], capture_output=True, text=True).stdout
        payload |= {
            "arms": {k: {"encoder": e, "env": v} for k, (e, v) in arms.items()},
            "order": order,
            "server_cpus": args.server_cpus,
            "client_cpus": args.client_cpus,
            "cpu_topology": topology.splitlines(),
        }
        import psutil

        http = []
        for i, label in enumerate(order):
            arm, arm_env = arms[label]
            port = free_port()
            env = {
                **os.environ,
                "SE_LEXICAL_INDEX": str(work / "bm25.idx"),
                "SE_DENSE_INDEX": str(work / "dense.hnsw"),
                "SE_DENSE_IDS": str(work / "dense_ids.json"),
                "SE_DENSE_DEVICE": "cpu",
                "SE_DOCS": str(work / "docs.jsonl"),
                "SE_CLICK_LOG": str(work / f"clicks_{i}.jsonl"),
                "SE_INTERLEAVE": "bm25,hybrid",
            }
            if arm != "torch":
                env |= {"SE_DENSE_ONNX": str(onnx_dir), "SE_DENSE_ONNX_VARIANT": arm}
            env |= arm_env
            pin = ["taskset", "-c", args.server_cpus] if args.server_cpus else []
            server = subprocess.Popen(
                [
                    *pin,
                    *(sys.executable, "-m", "uvicorn", "search_engine.serve:app"),
                    *("--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"),
                ],
                env=env,
            )
            url = f"http://127.0.0.1:{port}"
            try:
                for _ in range(600):
                    try:
                        if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.5)
                else:
                    raise SystemExit(f"server for {arm} did not come up")
                rss_kb = int(
                    subprocess.run(
                        ["ps", "-o", "rss=", "-p", str(server.pid)], capture_output=True, text=True
                    ).stdout.strip()
                    or 0
                )
                proc = psutil.Process(server.pid)
                for c in args.concurrency:
                    cpu0, w0 = sum(proc.cpu_times()[:2]), time.perf_counter()
                    r = asyncio.run(
                        load.run(
                            url,
                            all_queries,
                            "hybrid",
                            10,
                            c,
                            args.seconds,
                            3.0,
                            interleave="bm25,hybrid",
                        )
                    )
                    server_cores = (sum(proc.cpu_times()[:2]) - cpu0) / (time.perf_counter() - w0)
                    ext, srv = r["external_latency_ms"] or {}, r["server_took_ms"] or {}
                    row = {
                        "order": i,
                        "arm": label,
                        "encoder": arm,
                        "concurrency": c,
                        "qps": r["qps"],
                        "p50_ms": ext.get("p50"),
                        "p99_ms": ext.get("p99"),
                        "server_p99_ms": srv.get("p99"),
                        "errors": r["errors"],
                        "server_rss_mb_at_start": rss_kb / 1024,
                        "server_cpu_cores": server_cores,
                        "client_cpu_pct": r.get("client_cpu_pct"),
                    }
                    http.append(row)
                    print(json.dumps(row), flush=True)
            finally:
                server.terminate()
                server.wait(timeout=30)
        payload |= {"server_docs": len(ids), "http": http}

    payload["seconds_total"] = time.perf_counter() - t_start
    path = save(args.out or f"onnx_encoder_{args.part}", payload)
    if out := os.environ.get("OUT"):
        shutil.copy(path, Path(out) / path.name)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
