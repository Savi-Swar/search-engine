"""Hand-built HNSW against brute force (recall) and hnswlib (build time, memory, QPS).

    uv run python -m search_engine.bench.hnsw --vectors data/vectors/arxiv_cs_100000.npy

Ground truth is exact cosine search over the same float32 vectors. We sweep
``ef`` and report recall@10, QPS with all cores busy (batch search over the
query set, 5 repeats, median and min-max), and single-threaded p50/p99
latency. hnswlib is run with the same M and ef_construction. Build time and
peak RSS are measured in fresh subprocesses so neither library sees the
other's allocations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from search_engine.bench.util import (
    QUIET_BUSY_CORES,
    load_flag,
    machine,
    percentiles,
    repeat,
    save,
    wait_for_quiet,
)
from search_engine.evaluation import recall_at_k_ann

K = 10


def rows(flat: list[int], k: int) -> list[list[int]]:
    return [flat[i : i + k] for i in range(0, len(flat), k)]


def ground_truth(x: np.ndarray, q: np.ndarray, k: int, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    out = np.empty((len(q), k), dtype=np.int64)
    # block over queries so the similarity matrix stays small
    for s in range(0, len(q), 64):
        sims = qn[s : s + 64] @ xn.T
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
        out[s : s + 64] = np.take_along_axis(part, order, axis=1)
    np.save(cache, out)
    return out


BUILD_SCRIPT = r"""
import json, sys, time, resource
import numpy as np
lib, path, m, efc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
x = np.load(path)
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t0 = time.perf_counter()
if lib == "ours":
    from search_engine import Hnsw
    idx = Hnsw(x, m=m, ef_construction=efc, metric="cosine")
    extra = {"max_level": idx.max_level, "memory_bytes_reported": idx.memory_bytes}
elif lib == "faiss":
    import faiss
    xn = np.ascontiguousarray(x / np.linalg.norm(x, axis=1, keepdims=True), dtype=np.float32)
    idx = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = efc
    idx.add(xn)
    extra = {}
else:
    import hnswlib
    idx = hnswlib.Index(space="cosine", dim=x.shape[1])
    idx.init_index(max_elements=len(x), ef_construction=efc, M=m)
    idx.set_num_threads(0 or __import__("os").cpu_count())
    idx.add_items(x, np.arange(len(x)))
    extra = {}
build = time.perf_counter() - t0
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out = {"build_seconds": build, "peak_rss_bytes": rss1, "rss_before_build_bytes": rss0, **extra}
print(json.dumps(out))
"""


def build_in_subprocess(lib: str, vectors: Path, m: int, efc: int) -> dict:
    out = subprocess.check_output(
        [sys.executable, "-c", BUILD_SCRIPT, lib, str(vectors), str(m), str(efc)], text=True
    )
    return json.loads(out.strip().splitlines()[-1])


def bench_ours(
    x: np.ndarray,
    q: np.ndarray,
    truth: np.ndarray,
    m: int,
    efc: int,
    efs: list[int],
    repeats: int,
    graph: Path | None = None,
) -> dict:
    from search_engine import Hnsw

    t0 = time.perf_counter()
    idx = Hnsw(x, m=m, ef_construction=efc, metric="cosine")
    build = time.perf_counter() - t0
    points = []
    for ef in efs:
        ids, _ = idx.search_batch(q, k=K, ef=ef)
        rec = recall_at_k_ann(rows(ids, K), truth.tolist())

        def qps(ef: int = ef) -> float:
            t = time.perf_counter()
            idx.search_batch(q, k=K, ef=ef)
            return len(q) / (time.perf_counter() - t)

        idx.search_batch(q[:200], k=K, ef=ef)  # warm-up
        lat = []
        for row in q[:1000]:
            t = time.perf_counter()
            idx.search(row, k=K, ef=ef)
            lat.append((time.perf_counter() - t) * 1e3)
        qps_stats = repeat(qps, repeats)
        points.append(
            {"ef": ef, "recall@10": rec, "qps": qps_stats, "latency_ms": percentiles(lat)}
        )
    out = {
        "build_seconds_in_process": build,
        "max_level": idx.max_level,
        "reachability": {
            name: getattr(idx, name, None)
            for name in ("unreachable_before_repair", "repaired", "self_links_removed")
        },
        "points": points,
    }
    if graph is not None:
        # After timing, so the write never overlaps a measurement. The graph whose
        # recall is reported stays on disk to be re-examined later (data/ is
        # gitignored); its sha256 ties it to this results file.
        graph.parent.mkdir(parents=True, exist_ok=True)
        idx.save(str(graph))
        out["graph"] = {"path": str(graph), "sha256": sha256_file(graph)}
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def bench_hnswlib(
    x: np.ndarray, q: np.ndarray, truth: np.ndarray, m: int, efc: int, efs: list[int], repeats: int
) -> dict:
    import os

    import hnswlib

    t0 = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=x.shape[1])
    idx.init_index(max_elements=len(x), ef_construction=efc, M=m)
    idx.set_num_threads(os.cpu_count() or 1)
    idx.add_items(x, np.arange(len(x)))
    build = time.perf_counter() - t0
    points = []
    for ef in efs:
        idx.set_ef(ef)
        idx.set_num_threads(os.cpu_count() or 1)
        labels, _ = idx.knn_query(q, k=K)
        rec = recall_at_k_ann(labels.tolist(), truth.tolist())

        def qps() -> float:
            t = time.perf_counter()
            idx.knn_query(q, k=K)
            return len(q) / (time.perf_counter() - t)

        qps_stats = repeat(qps, repeats)
        idx.set_num_threads(1)
        lat = []
        for row in q[:1000]:
            t = time.perf_counter()
            idx.knn_query(row[None, :], k=K)
            lat.append((time.perf_counter() - t) * 1e3)
        points.append(
            {"ef": ef, "recall@10": rec, "qps": qps_stats, "latency_ms": percentiles(lat)}
        )
    return {"build_seconds_in_process": build, "points": points}


def bench_faiss(
    x: np.ndarray, q: np.ndarray, truth: np.ndarray, m: int, efc: int, efs: list[int], repeats: int
) -> dict:
    """faiss ``IndexHNSWFlat`` on unit vectors with inner product (= cosine).

    The same M and ef_construction; faiss's ``M`` is the upper-layer degree and
    it keeps ``2 * M`` links on layer 0, like hnswlib and ours.
    """
    import os

    import faiss

    def unit(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a / np.linalg.norm(a, axis=1, keepdims=True), dtype=np.float32)

    xn, qn = unit(x), unit(q)
    faiss.omp_set_num_threads(os.cpu_count() or 1)
    t0 = time.perf_counter()
    idx = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = efc
    idx.add(xn)
    build = time.perf_counter() - t0
    points = []
    for ef in efs:
        idx.hnsw.efSearch = ef
        faiss.omp_set_num_threads(os.cpu_count() or 1)
        _, labels = idx.search(qn, K)
        rec = recall_at_k_ann(labels.tolist(), truth.tolist())

        def qps() -> float:
            t = time.perf_counter()
            idx.search(qn, K)
            return len(qn) / (time.perf_counter() - t)

        qps_stats = repeat(qps, repeats)
        faiss.omp_set_num_threads(1)
        lat = []
        for row in qn[:1000]:
            t = time.perf_counter()
            idx.search(row[None, :], K)
            lat.append((time.perf_counter() - t) * 1e3)
        points.append(
            {"ef": ef, "recall@10": rec, "qps": qps_stats, "latency_ms": percentiles(lat)}
        )
    return {
        "build_seconds_in_process": build,
        "compile_options": faiss.get_compile_options(),
        "version": faiss.__version__,
        "points": points,
    }


def markdown(res: dict) -> str:
    n, dim = res["n"], res["dim"]
    lines = [
        f"{n:,} vectors x {dim} dims (cosine), M={res['m']}, "
        f"ef_construction={res['ef_construction']}, {res['num_queries']} queries, "
        "recall@10 vs exact search.",
        "",
        "| Library | ef | recall@10 | QPS, all cores (median, min-max of 5) "
        "| p50 / p99 ms, 1 thread |",
        "|---|---:|---:|---:|---:|",
    ]
    for lib in ("ours", "hnswlib", "faiss"):
        if lib not in res:
            continue
        for p in res[lib]["points"]:
            qq = p["qps"]
            lat = p["latency_ms"]
            lines.append(
                f"| {lib} | {p['ef']} | {p['recall@10']:.4f} "
                f"| {qq['median']:,.0f} ({qq['min']:,.0f}-{qq['max']:,.0f}) "
                f"| {lat['p50']:.3f} / {lat['p99']:.3f} |"
            )
    lines += ["", "| Library | Build s (fresh process) | Peak RSS |", "|---|---:|---:|"]
    for lib in ("ours", "hnswlib", "faiss"):
        b = res.get("build", {}).get(lib)
        if b:
            gib = b["peak_rss_bytes"] / 2**30
            lines.append(f"| {lib} | {b['build_seconds']:.1f} | {gib:.2f} GiB |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--queries", type=Path, default=None)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--skip-hnswlib", action="store_true")
    ap.add_argument("--faiss", action="store_true", help="add faiss IndexHNSWFlat as a third arm")
    ap.add_argument("--note", default=None, help="free text kept in the results (e.g. build flags)")
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--save-graph",
        type=Path,
        default=None,
        help="where to keep the measured graph (default data/graphs/<name>.hnsw)",
    )
    ap.add_argument("--no-save-graph", action="store_true")
    ap.add_argument(
        "--max-busy",
        type=float,
        default=QUIET_BUSY_CORES,
        help="wait (at most 3 minutes) until at most this many cores are busy",
    )
    args = ap.parse_args()
    wait_for_quiet(args.max_busy)  # machine() below records the gate

    x = np.load(args.vectors)
    qpath = args.queries or args.vectors.with_name(args.vectors.stem + ".queries.npy")
    q = np.load(qpath)
    truth = ground_truth(x, q, K, args.vectors.with_name(args.vectors.stem + ".truth10.npy"))
    res: dict = {
        "machine": machine(),
        "vectors": str(args.vectors),
        "n": len(x),
        "dim": int(x.shape[1]),
        "num_queries": len(q),
        "m": args.m,
        "ef_construction": args.ef_construction,
        "build": {},
    }
    if args.note:
        res["note"] = args.note
    m, efc = args.m, args.ef_construction
    name = args.name or f"hnsw_{len(x)}"
    graph = None if args.no_save_graph else args.save_graph or Path("data/graphs") / f"{name}.hnsw"
    res["ours"] = bench_ours(x, q, truth, m, efc, args.efs, args.repeats, graph)
    res["build"]["ours"] = build_in_subprocess("ours", args.vectors, m, efc)
    if not args.skip_hnswlib:
        res["hnswlib"] = bench_hnswlib(x, q, truth, m, efc, args.efs, args.repeats)
        res["build"]["hnswlib"] = build_in_subprocess("hnswlib", args.vectors, m, efc)
    if args.faiss:
        res["faiss"] = bench_faiss(x, q, truth, m, efc, args.efs, args.repeats)
        res["build"]["faiss"] = build_in_subprocess("faiss", args.vectors, m, efc)
    path = save(name, res)
    print(markdown(res))
    if flag := load_flag(res["machine"]):
        print(flag)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
