"""DEEP 10M: our HNSW against hnswlib and FAISS-HNSW (DESIGN.md section 8).

The data is the DEEP set of the big-ann-benchmarks suite (96-d float32, L2,
CC BY 4.0): the first ``n`` rows of ``base.1B.fbin`` and the 10,000 public
queries. The Kaggle kernel (``scripts/kaggle_deep10m.py``) downloads them and
drives two subcommands:

    python -m search_engine.bench.deep truth --base B --queries Q --sizes 1000000 10000000
    python -m search_engine.bench.deep run --lib ours --base B --queries Q --n 10000000 \
        --truth data/deep/truth_10000000.npy

``truth`` is exact L2 search by numpy brute force: one pass over the base in
chunks, keeping a running candidate list per query, snapshotted at every prefix
size, then reranked in float64. Each snapshot is saved with its sha256 so runs on
different machines can be checked to use the same ground truth.

``run`` builds one library over the first ``n`` base vectors in *this* process
(the kernel starts one process per library, so peak RSS is per library), then
sweeps ``ef``: recall@10, QPS with every thread busy (batch over all queries,
median and min-max of ``--repeats``), and single-thread p50/p99 latency over
the first 1,000 queries. M, ef_construction, the ef sweep and the thread count
are the same for every library and are recorded.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import resource
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.bench.util import machine, percentiles, repeat, save
from search_engine.evaluation import recall_at_k_ann

K = 10
LIBS = ("ours", "hnswlib", "faiss")
BASE_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin"
QUERIES_URL = (
    "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin"
)
OFFICIAL_GT_10M_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_10M/deep-10M"
DATASET = {
    "name": "DEEP (big-ann-benchmarks), prefix of base.1B.fbin",
    "licence": "CC BY 4.0 (big-ann-benchmarks.com/neurips21.html dataset table)",
    "base_url": BASE_URL,
    "queries_url": QUERIES_URL,
    "metric": "l2",
}
TIMING_NOTES = {
    "shared": (
        "Timings come from one shared Kaggle CPU session: build seconds and QPS are relative "
        "comparisons within this run only, not absolute numbers for the library."
    ),
    "own": (
        "Timings come from this library's own Kaggle CPU session (same machine type as the "
        "other libraries' sessions): comparisons with them cross sessions, and none of the "
        "numbers are absolute for the library."
    ),
}


# ------------------------------------------------------------------ file formats


def read_fbin(path: str | Path, n: int | None = None) -> np.ndarray:
    """The first ``n`` rows of a big-ann ``.fbin`` file (uint32 rows, uint32 dim,
    then row-major float32). The header's row count is ignored, so a file cut
    to a prefix by an HTTP range request reads correctly."""
    path = Path(path)
    header = np.fromfile(path, dtype="<u4", count=2)
    if len(header) != 2:
        raise ValueError(f"{path}: no fbin header")
    dim = int(header[1])
    avail = (path.stat().st_size - 8) // (4 * dim)
    n = avail if n is None else n
    if n > avail:
        raise ValueError(f"{path}: {n} rows requested, {avail} present")
    x = np.fromfile(path, dtype="<f4", count=n * dim, offset=8)
    return x.reshape(n, dim).astype(np.float32, copy=False)


def write_fbin(path: str | Path, x: np.ndarray, header_rows: int | None = None) -> None:
    x = np.ascontiguousarray(x, dtype="<f4")
    rows = len(x) if header_rows is None else header_rows
    with open(path, "wb") as f:
        np.array([rows, x.shape[1]], dtype="<u4").tofile(f)
        x.tofile(f)


def read_knn_result(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """A big-ann ground-truth file: uint32 n, uint32 k, int32 ids, float32 distances."""
    n, k = (int(v) for v in np.fromfile(path, dtype="<u4", count=2))
    ids = np.fromfile(path, dtype="<i4", count=n * k, offset=8).reshape(n, k)
    dists = np.fromfile(path, dtype="<f4", count=n * k, offset=8 + 4 * n * k).reshape(n, k)
    return ids, dists


def truth_sha256(ids: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i4").tobytes()).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ ground truth


def _finalize(x: np.ndarray, q: np.ndarray, cand: np.ndarray, k: int) -> np.ndarray:
    """Rerank candidate ids by exact float64 L2; ties broken by the smaller id."""
    out = np.empty((len(q), k), dtype=np.int32)
    for s in range(0, len(q), 1000):
        ids = cand[s : s + 1000]
        valid = ids >= 0
        v = x[np.where(valid, ids, 0)].astype(np.float64)
        d = ((v - q[s : s + 1000, None, :].astype(np.float64)) ** 2).sum(-1)
        d[~valid] = np.inf
        key = np.where(valid, ids, np.iinfo(np.int64).max)
        order = np.lexsort((key, d), axis=-1)[:, :k]
        out[s : s + 1000] = np.take_along_axis(ids, order, axis=1)
    return out


def exact_knn_prefixes(
    x: np.ndarray,
    q: np.ndarray,
    sizes: list[int],
    k: int = K,
    chunk: int = 250_000,
    qblock: int = 1000,
    candidates: int = 32,
) -> dict[int, np.ndarray]:
    """Exact L2 top-``k`` of every query over ``x[:n]`` for each ``n`` in ``sizes``.

    One pass over ``x``: each chunk's float32 distances (``|x|^2 - 2 q.x``, the
    query norm is constant per row) give its best ``candidates`` per query,
    merged into a running list; at each prefix boundary the running list is
    reranked exactly in float64. ``candidates`` > ``k`` absorbs float32 rounding.
    """
    sizes = sorted(set(sizes))
    if not sizes or sizes[-1] > len(x) or sizes[0] <= 0:
        raise ValueError(f"sizes {sizes} must be in 1..{len(x)}")
    q = np.ascontiguousarray(q, dtype=np.float32)
    nq = len(q)
    run_d = np.full((nq, candidates), np.inf, dtype=np.float32)
    run_i = np.full((nq, candidates), -1, dtype=np.int64)
    out: dict[int, np.ndarray] = {}
    start = 0
    for size in sizes:
        while start < size:
            end = min(start + chunk, size)
            xc = x[start:end]
            xn = np.einsum("ij,ij->i", xc, xc)
            kk = min(candidates, end - start)
            for s in range(0, nq, qblock):
                d = q[s : s + qblock] @ xc.T
                d *= -2.0
                d += xn
                part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
                md = np.concatenate([run_d[s : s + qblock], np.take_along_axis(d, part, 1)], 1)
                mi = np.concatenate([run_i[s : s + qblock], part + start], 1)
                keep = np.argpartition(md, candidates - 1, axis=1)[:, :candidates]
                run_d[s : s + qblock] = np.take_along_axis(md, keep, 1)
                run_i[s : s + qblock] = np.take_along_axis(mi, keep, 1)
            start = end
        out[size] = _finalize(x, q, run_i, k)
    return out


def cmd_truth(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    x = read_fbin(args.base, max(args.sizes))
    q = read_fbin(args.queries)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    truths = exact_knn_prefixes(x, q, args.sizes, chunk=args.chunk)
    compute_s = time.perf_counter() - t0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "where": args.where,
        "machine": machine(),
        "host": host_info(),
        "dataset": {**DATASET, "dim": int(x.shape[1]), "num_queries": len(q)},
        "k": K,
        "method": "numpy float32 brute force, top-32 candidates reranked in float64, ties by id",
        "load_seconds": load_s,
        "compute_seconds": compute_s,
        "sizes": {},
    }
    for n, ids in truths.items():
        path = args.out_dir / f"truth_{n}.npy"
        np.save(path, ids)
        report["sizes"][str(n)] = {"file": path.name, "sha256_ids_int32": truth_sha256(ids)}
    if args.official_10m and 10_000_000 in truths:
        off, _ = read_knn_result(args.official_10m)
        mine, theirs = truths[10_000_000].tolist(), off[:, :K].tolist()
        report["official_10m_check"] = {
            "url": OFFICIAL_GT_10M_URL,
            "recall@10_of_ours_vs_official": recall_at_k_ann(mine, theirs),
            "queries_with_different_sets": sum(
                set(a) != set(b) for a, b in zip(mine, theirs, strict=True)
            ),
        }
    path = save(args.name, report)
    print(json.dumps({k: v for k, v in report.items() if k != "machine"}, indent=2))
    print(f"wrote {path}")


# ------------------------------------------------------------------ libraries


def memory() -> dict[str, int]:
    """Current and peak resident set of this process, in bytes."""
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key = "rss" if line.startswith("VmRSS") else "peak"
                out[key] = int(line.split()[1]) * 1024
    except OSError:
        pass
    if "peak" not in out:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["peak"] = peak if sys.platform == "darwin" else peak * 1024
    return out


def host_info() -> dict[str, Any]:
    """Linux facts machine() does not collect (it reads macOS sysctls)."""
    info: dict[str, Any] = {"os_cpu_count": os.cpu_count()}
    if hasattr(os, "sched_getaffinity"):
        info["affinity_cpus"] = len(os.sched_getaffinity(0))
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        for line in cpuinfo.splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        flags = next((ln for ln in cpuinfo.splitlines() if ln.startswith("flags")), "").split()
        info["simd"] = [f for f in ("avx2", "fma", "avx512f", "avx512bw") if f in flags]
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                info["memory_gb"] = int(line.split()[1]) / 2**20
    except OSError:
        pass
    with contextlib.suppress(OSError):
        info["cgroup_cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    return info


def lib_version(lib: str) -> str:
    if lib == "ours":
        return "search-engine " + metadata.version("search-engine")
    return metadata.version("faiss-cpu" if lib == "faiss" else lib)


class Index:
    """One library's HNSW behind the three calls the benchmark makes."""

    def __init__(self, lib: str, x: np.ndarray, m: int, efc: int, threads: int, seed: int):
        self.lib = lib
        self.threads = threads
        self.extra: dict[str, Any] = {}
        n, dim = x.shape
        if lib == "ours":
            from search_engine import Hnsw

            self.idx = Hnsw(x, m=m, ef_construction=efc, metric="l2", seed=seed)
            self.extra = {
                "max_level": self.idx.max_level,
                "memory_bytes_reported": self.idx.memory_bytes,
            }
        elif lib == "hnswlib":
            import hnswlib

            self.idx = hnswlib.Index(space="l2", dim=dim)
            self.idx.init_index(max_elements=n, ef_construction=efc, M=m, random_seed=seed)
            self.idx.set_num_threads(threads)
            self.idx.add_items(x, np.arange(n))
        elif lib == "faiss":
            import faiss

            faiss.omp_set_num_threads(threads)
            self.idx = faiss.IndexHNSWFlat(dim, m)
            self.idx.hnsw.efConstruction = efc
            self.idx.add(x)
            self.extra = {"max_level": int(self.idx.hnsw.max_level)}
        else:
            raise ValueError(f"lib must be one of {LIBS}")

    def batch(self, q: np.ndarray, ef: int, threads: int) -> np.ndarray:
        if self.lib == "ours":
            ids, _ = self.idx.search_batch(q, k=K, ef=ef, threads=threads)
            return np.asarray(ids, dtype=np.int64).reshape(len(q), K)
        if self.lib == "hnswlib":
            self.idx.set_ef(ef)
            self.idx.set_num_threads(threads)
            labels, _ = self.idx.knn_query(q, k=K)
            return labels.astype(np.int64)
        import faiss

        faiss.omp_set_num_threads(threads)
        self.idx.hnsw.efSearch = ef
        _, ids = self.idx.search(q, K)
        return ids

    def one(self, row: np.ndarray, ef: int) -> None:
        if self.lib == "ours":
            self.idx.search(row, k=K, ef=ef)
        else:
            self.batch(row[None, :], ef, 1)


def run_library(
    lib: str,
    base: Path,
    queries: Path,
    n: int,
    truth: np.ndarray,
    m: int,
    efc: int,
    efs: list[int],
    threads: int,
    repeats: int,
    latency_queries: int = 1000,
    seed: int = 100,
) -> dict[str, Any]:
    """Build ``lib`` over ``base[:n]`` in this process and sweep ``ef``."""
    os.environ["RAYON_NUM_THREADS"] = str(threads)  # read when rayon's pool first starts
    if lib == "faiss":
        import faiss  # noqa: F401  (imported before the baseline reading)
    elif lib == "hnswlib":
        import hnswlib  # noqa: F401
    gc.collect()
    mem0 = memory()
    x = read_fbin(base, n)
    q = read_fbin(queries)
    mem_loaded = memory()
    t0 = time.perf_counter()
    index = Index(lib, x, m, efc, threads, seed)
    build_s = time.perf_counter() - t0
    mem_built = memory()
    del x
    gc.collect()
    mem_index = memory()
    build = {
        "seconds": build_s,
        "peak_rss_bytes": mem_built["peak"],
        "rss_before_load_bytes": mem0.get("rss"),
        "rss_after_load_bytes": mem_loaded.get("rss"),
        "rss_after_build_bytes": mem_built.get("rss"),
        "rss_index_only_bytes": mem_index.get("rss"),
        "input_array_bytes": n * q.shape[1] * 4,
        **index.extra,
    }
    print(f"{lib}: built {n:,} in {build_s:.1f} s, peak RSS {mem_built['peak'] / 2**30:.2f} GiB")
    points = []
    truth_rows = truth[:, :K].tolist()
    for ef in efs:
        t0 = time.perf_counter()
        found = index.batch(q, ef, threads)  # also the warm-up
        first_s = time.perf_counter() - t0
        rec = recall_at_k_ann(found.tolist(), truth_rows)

        def qps(ef: int = ef) -> float:
            t = time.perf_counter()
            index.batch(q, ef, threads)
            return len(q) / (time.perf_counter() - t)

        qps_stats = repeat(qps, repeats)
        lat = []
        for row in q[:latency_queries]:
            t = time.perf_counter()
            index.one(row, ef)
            lat.append((time.perf_counter() - t) * 1e3)
        points.append(
            {
                "ef": ef,
                "recall@10": rec,
                "qps": qps_stats,
                "first_batch_seconds": first_s,
                "latency_ms_1_thread": percentiles(lat),
            }
        )
        print(f"{lib} ef={ef}: recall@10 {rec:.4f}, {qps_stats['median']:,.0f} QPS", flush=True)
    return {
        "library": lib,
        "version": lib_version(lib),
        "n": n,
        "dim": int(q.shape[1]),
        "num_queries": len(q),
        "params": {
            "m": m,
            "ef_construction": efc,
            "efs": efs,
            "threads": threads,
            "repeats": repeats,
            "latency_queries": latency_queries,
            "seed": seed,
            "k": K,
        },
        "build": build,
        "points": points,
    }


def cmd_run(args: argparse.Namespace) -> None:
    truth = np.load(args.truth)
    res = run_library(
        args.lib,
        args.base,
        args.queries,
        args.n,
        truth,
        args.m,
        args.ef_construction,
        args.efs,
        args.threads,
        args.repeats,
    )
    payload = {
        "where": args.where,
        "timing_note": TIMING_NOTES[args.session],
        "machine": machine(),
        "host": host_info(),
        "dataset": {**DATASET, "dim": res["dim"], "num_queries": res["num_queries"]},
        "truth": {"file": str(args.truth), "sha256_ids_int32": truth_sha256(truth[:, :K])},
        "builds": json.loads(os.environ.get("SE_DEEP_BUILDS", "{}")),
        **res,
    }
    name = args.name or f"deep{args.n // 1_000_000}m_{args.lib}"
    path = save(name, payload)
    print(markdown([payload]))
    print(f"wrote {path}")


def markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Library | n | ef | recall@10 | QPS, all threads (median, min-max) | p50 / p99 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for p in r["points"]:
            qq, lat = p["qps"], p["latency_ms_1_thread"]
            lines.append(
                f"| {r['library']} | {r['n']:,} | {p['ef']} | {p['recall@10']:.4f} "
                f"| {qq['median']:,.0f} ({qq['min']:,.0f}-{qq['max']:,.0f}) "
                f"| {lat['p50']:.3f} / {lat['p99']:.3f} |"
            )
    lines += [
        "",
        "| Library | n | Build s | Peak RSS | RSS, index only |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        b = r["build"]
        idx = b.get("rss_index_only_bytes") or 0
        lines.append(
            f"| {r['library']} | {r['n']:,} | {b['seconds']:.1f} "
            f"| {b['peak_rss_bytes'] / 2**30:.2f} GiB | {idx / 2**30:.2f} GiB |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for p in (sub.add_parser("truth"), sub.add_parser("run")):
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--queries", type=Path, required=True)
        p.add_argument("--where", default=os.environ.get("SE_WHERE", "local"))
        p.add_argument("--name", default=None)
    t = sub.choices["truth"]
    t.add_argument("--sizes", type=int, nargs="+", required=True)
    t.add_argument("--out-dir", type=Path, default=Path("data/deep"))
    t.add_argument("--chunk", type=int, default=250_000)
    t.add_argument("--official-10m", type=Path, default=None, help="big-ann deep-10M GT file")
    r = sub.choices["run"]
    r.add_argument("--lib", choices=LIBS, required=True)
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--truth", type=Path, required=True)
    r.add_argument("--m", type=int, default=16)
    r.add_argument("--ef-construction", type=int, default=200)
    r.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320, 640])
    r.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument(
        "--session",
        choices=sorted(TIMING_NOTES),
        default="shared",
        help="whether the other libraries ran in this session (timing_note)",
    )
    tb = sub.add_parser("table", help="print a markdown table from deep*.json results")
    tb.add_argument("files", type=Path, nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "truth":
        args.name = args.name or "deep_truth"
        cmd_truth(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        print(markdown([json.loads(f.read_text()) for f in args.files]))


if __name__ == "__main__":
    main()
