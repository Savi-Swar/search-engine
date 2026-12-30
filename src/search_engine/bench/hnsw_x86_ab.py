"""Our HNSW against hnswlib on one machine, timed in alternation.

    uv run python -m search_engine.bench.hnsw_x86_ab \\
        --vectors data/vectors/arxiv_cs_100000.npy --name hnsw_x86_ab_explore

Each library builds its index once (M 16, ef_construction 200, cosine) and
saves it, and exact ground truth is computed once. Then, for each kernel in
``--kernels``, a fresh worker process (``SE_HNSW_KERNEL`` set before the first
distance) loads both saved indexes and, at each ``ef``, times the 1,000-query
batch with all cores busy in the order ours, hnswlib, hnswlib, ours, repeated
``--blocks`` times, then the same blocks on one thread (``threads=1`` for
ours, ``set_num_threads(1)`` for hnswlib). A block's ratio is the mean of its
two ours batches over the mean of its two hnswlib batches, so drift on the
machine within a block hits both arms alike. Then, on one thread, every query
is timed ours, hnswlib, hnswlib, ours as single-query calls (``--pq-rounds``
passes, forward then back), and the one-thread ratio is hnswlib's total time
over ours with a bootstrap interval over queries. Both indexes stay loaded in
the same process for the whole worker, so neither is timed cold while the
other is warm.

An arm is a kernel name with options after ``-`` (several allowed, e.g.
``best-pf8-hp``): ``nopf``, ``pfN``, ``pfall`` set the row prefetch;
``heap`` copies our mapped vectors onto the heap after loading, ``hp`` onto
2 MiB pages with the layer-0 links collapsed onto them too
(``Hnsw.relocate``); hnswlib's index is always on its own heap. A worker
records the kernel's transparent huge page modes and its AnonHugePages before
and after.

``recall_matched`` compares at equal recall: hnswlib's per-query time is
interpolated at our recall between its two neighbouring ef points (log time
against -log(1 - recall)), and the ratio is that time over ours.

The summary goes to ``results/<name>.json``; the per-query times to
``results/<name>_raw.json.gz``.

Every batch time is kept, and the file is rewritten after each worker, so a
runner that dies part way keeps what it measured.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.bench.hnsw import K, ground_truth, rows, sha256_file
from search_engine.bench.util import RESULTS_DIR, machine, run_commit, save, write_atomic
from search_engine.evaluation import recall_at_k_ann

M, EFC = 16, 200
EFS = [10, 20, 40, 80, 160]


def block_ratios(times: list[list[float]]) -> list[float]:
    """Per ABBA block ``[ours, hnswlib, hnswlib, ours]`` (seconds per batch):
    the ours/hnswlib throughput ratio, i.e. hnswlib's mean time over ours."""
    out = []
    for o1, h1, h2, o2 in times:
        out.append(((h1 + h2) / 2) / ((o1 + o2) / 2))
    return out


def summarize(ratios: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(ratios),
        "min": min(ratios),
        "max": max(ratios),
        "blocks": len(ratios),
    }


def paired_summary(per_query: list[list[float]], seed: int = 0) -> dict[str, Any]:
    """Per-query ABBA rows ``[ours, hnswlib, hnswlib, ours]`` (seconds): the
    one-thread throughput ratio ours/hnswlib (hnswlib's total time over ours,
    each side the mean of its two calls), the median of the per-query ratios,
    and a 95% bootstrap interval of the total-time ratio over queries."""
    a = np.asarray(per_query, dtype=np.float64)
    ours = (a[:, 0] + a[:, 3]) / 2
    theirs = (a[:, 1] + a[:, 2]) / 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(1000, len(a)))
    boot = theirs[idx].sum(axis=1) / ours[idx].sum(axis=1)
    return {
        "total_time_ratio": float(theirs.sum() / ours.sum()),
        "median_query_ratio": float(np.median(theirs / ours)),
        "total_time_ratio_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "ours_us_per_query": float(ours.mean() * 1e6),
        "hnswlib_us_per_query": float(theirs.mean() * 1e6),
        "queries": len(a),
    }


def per_query_pass(
    ours: Any, h: Any, q: np.ndarray, ef: int, order: list[int]
) -> list[list[float]]:
    """One thread, both indexes in this process: for each query in ``order``
    time ours, hnswlib, hnswlib, ours (each a single-query call)."""
    pc = time.perf_counter
    out = []
    for i in order:
        row = q[i]
        t0 = pc()
        ours.search(row, K, ef)
        t1 = pc()
        h.knn_query(row, k=K)
        t2 = pc()
        h.knn_query(row, k=K)
        t3 = pc()
        ours.search(row, K, ef)
        t4 = pc()
        out.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3])
    return out


def parse_arm(arm: str) -> tuple[str, str | None, str]:
    """``kernel-opt-opt`` -> (kernel, SE_HNSW_PREFETCH value or None, relocate)."""
    name, *opts = arm.split("-")
    prefetch, relocate = None, "none"
    for opt in opts:
        if opt == "nopf":
            prefetch = "0"
        elif opt.startswith("pf") and (opt[2:] == "all" or opt[2:].isdigit()):
            prefetch = opt[2:]
        elif opt in ("heap", "hp"):
            relocate = "heap" if opt == "heap" else "huge"
        else:
            raise SystemExit(f"unknown arm option {opt!r} in {arm!r}")
    if name not in ("best", "portable", "avx2", "avx512"):
        raise SystemExit(f"unknown kernel {name!r} in {arm!r}")
    return name, prefetch, relocate


def huge_page_state() -> dict[str, Any]:
    """THP modes and this process's AnonHugePages (Linux; empty elsewhere)."""
    out: dict[str, Any] = {}
    for key in ("enabled", "defrag"):
        with contextlib.suppress(OSError):
            out[key] = Path(f"/sys/kernel/mm/transparent_hugepage/{key}").read_text().strip()
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                out["anon_huge_kib"] = int(line.split()[1])
    except OSError:
        pass
    return out


def hnswlib_version() -> str:
    """The installed hnswlib's version (the module has no ``__version__``)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("hnswlib")
    except PackageNotFoundError:
        return "unknown"


def recall_matched(points: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Per-query ratio at equal recall: hnswlib's time interpolated at our
    recall (log time against -log(1 - recall)) between its neighbouring ef
    points, over ours. Our points outside hnswlib's recall range are left out."""

    def f(r: float) -> float:
        return -math.log(max(1e-12, 1 - r))

    curve = sorted(
        (p["recall@10_hnswlib"], p["one_thread_paired"]["hnswlib_us_per_query"]) for p in points
    )
    out = []
    for p in points:
        r, t = p["recall@10_ours"], p["one_thread_paired"]["ours_us_per_query"]
        for (r0, t0), (r1, t1) in itertools.pairwise(curve):
            if r0 <= r <= r1 and r1 > r0:
                a = (f(r) - f(r0)) / (f(r1) - f(r0))
                th = math.exp(math.log(t0) + a * (math.log(t1) - math.log(t0)))
                out.append({"ef": p["ef"], "recall": r, "hnswlib_us": th, "ours_us": t,
                            "ratio": th / t})  # fmt: skip
                break
    return out


def worker(args: argparse.Namespace) -> dict[str, Any]:
    import hnswlib

    from search_engine import Hnsw, hnsw_kernel

    q = np.load(args.queries)
    truth = np.load(args.truth)
    ours = Hnsw.load(str(args.ours))
    pages: dict[str, Any] = {"before": huge_page_state()}
    if args.relocate != "none":
        pages["relocate"] = ours.relocate(huge=args.relocate == "huge")
    pages["after"] = huge_page_state()
    h = hnswlib.Index(space="cosine", dim=q.shape[1])
    h.load_index(str(args.hnswlib))
    threads = os.cpu_count() or 1
    h.set_num_threads(threads)
    kernel, available, prefetch = hnsw_kernel()
    points = []
    for ef in args.efs:
        h.set_ef(ef)
        ids, _ = ours.search_batch(q, k=K, ef=ef)
        labels, _ = h.knn_query(q, k=K)
        rec_ours = recall_at_k_ann(rows(ids, K), truth.tolist())
        rec_h = recall_at_k_ann(labels.tolist(), truth.tolist())

        def t_ours(ef: int = ef) -> float:
            t = time.perf_counter()
            ours.search_batch(q, k=K, ef=ef)
            return time.perf_counter() - t

        def t_h() -> float:
            t = time.perf_counter()
            h.knn_query(q, k=K)
            return time.perf_counter() - t

        def t_ours1(ef: int = ef) -> float:
            t = time.perf_counter()
            ours.search_batch(q, k=K, ef=ef, threads=1)
            return time.perf_counter() - t

        t_ours()  # warm both before the first block
        t_h()
        times = [[t_ours(), t_h(), t_h(), t_ours()] for _ in range(args.blocks)]
        ratios = block_ratios(times)
        n = len(q)
        # the same blocks with one thread each: the batch call's overhead is
        # spread over 1,000 queries, so this is the search itself
        h.set_num_threads(1)
        t_ours1()
        t_h()
        times1 = [[t_ours1(), t_h(), t_h(), t_ours1()] for _ in range(args.blocks)]
        h.set_num_threads(threads)
        # one thread, interleaved inside each query; rounds alternate the
        # query order (forward, back) so a drift over the pass hits both arms
        h.set_num_threads(1)
        fwd = list(range(n))
        per_query_pass(ours, h, q, ef, fwd[:100])  # warm
        rounds = []
        for r in range(args.pq_rounds):
            order = fwd if r % 2 == 0 else fwd[::-1]
            rows_r = per_query_pass(ours, h, q, ef, order)
            # back in query order, so rounds line up query by query
            by_q = [None] * n
            for i, t in zip(order, rows_r, strict=True):
                by_q[i] = t
            rounds.append(by_q)
        h.set_num_threads(threads)
        pooled = [t for rnd in rounds for t in rnd]
        points.append(
            {
                "ef": ef,
                "recall@10_ours": rec_ours,
                "recall@10_hnswlib": rec_h,
                "batch_seconds_abba": times,
                "qps_ours_median": statistics.median(n / t for b in times for t in (b[0], b[3])),
                "qps_hnswlib_median": statistics.median(n / t for b in times for t in (b[1], b[2])),
                "qps_ratio_ours_over_hnswlib": summarize(ratios),
                "one_thread_batch_seconds_abba": times1,
                "one_thread_batch_ratio": summarize(block_ratios(times1)),
                "one_thread_paired": paired_summary(pooled),
                "one_thread_paired_by_round": [paired_summary(rnd) for rnd in rounds],
                "per_query_seconds_abba": rounds,
            }
        )
    return {
        "kernel": kernel,
        "kernels_available": available,
        "prefetch": prefetch,
        "threads": threads,
        "relocate": args.relocate,
        "pages": pages,
        "points": points,
        "recall_matched": recall_matched(points),
    }


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--name", required=True, help="results/<name>.json")
    ap.add_argument(
        "--kernels",
        default="best",
        help="comma list of arms: best, portable, avx2, avx512, each with options after '-':"
        " nopf, pfN, pfall (row prefetch), heap, hp (where our vectors live)",
    )
    ap.add_argument("--blocks", type=int, default=5, help="ABBA blocks per ef")
    ap.add_argument("--pq-rounds", type=int, default=2, help="per-query ABBA passes per ef")
    ap.add_argument("--efs", type=lambda s: [int(x) for x in s.split(",")], default=EFS)
    ap.add_argument("--work", type=Path, default=Path("data/hnsw_x86_ab"))
    ap.add_argument("--note", default="")
    # worker mode (internal)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--queries", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--truth", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--ours", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--hnswlib", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--relocate", default="none", help=argparse.SUPPRESS)
    return ap


def setup_record(args: argparse.Namespace, n: int, dim: int, queries: int) -> dict[str, Any]:
    """What a results file records about its run; the scored row's job check
    (``hnsw_x86_eq.SETUP`` plus the commit) reads it."""
    return {
        "vectors": str(args.vectors),
        "vectors_sha256": sha256_file(args.vectors),
        "n": n,
        "dim": dim,
        "queries": queries,
        "m": M,
        "ef_construction": EFC,
        "efs": args.efs,
        "blocks": args.blocks,
        "pq_rounds": args.pq_rounds,
        "kernels": args.kernels.split(","),
        "order": "ours, hnswlib, hnswlib, ours per block; ratio = hnswlib mean time / ours",
        "hnswlib_version": hnswlib_version(),
        "note": args.note,
        **run_commit(),
    }


def main() -> None:
    args = parser().parse_args()
    if args.worker:
        print(json.dumps(worker(args)))
        return

    import hnswlib

    from search_engine import Hnsw

    args.work.mkdir(parents=True, exist_ok=True)
    base = args.vectors.with_suffix("")
    x = np.load(args.vectors)
    qpath = Path(f"{base}.queries.npy")
    q = np.load(qpath)
    truth_path = args.work / f"{base.name}.truth{K}.npy"
    ground_truth(x, q, K, truth_path)
    out: dict[str, Any] = {
        "setup": setup_record(args, len(x), x.shape[1], len(q)),
        "machine": machine(),
        "builds": {},
        "workers": [],
    }

    t = time.perf_counter()
    ours = Hnsw(x, m=M, ef_construction=EFC, metric="cosine")
    out["builds"]["ours_seconds"] = time.perf_counter() - t
    ours_path = args.work / "ours.hnsw"
    ours.save(str(ours_path))
    del ours
    t = time.perf_counter()
    h = hnswlib.Index(space="cosine", dim=x.shape[1])
    h.init_index(max_elements=len(x), ef_construction=EFC, M=M)
    h.set_num_threads(os.cpu_count() or 1)
    h.add_items(x, np.arange(len(x)))
    out["builds"]["hnswlib_seconds"] = time.perf_counter() - t
    h_path = args.work / "hnswlib.bin"
    h.save_index(str(h_path))
    del h, x
    save(args.name, out)

    raw: list[dict[str, Any]] = []
    for kernel in args.kernels.split(","):
        env = dict(os.environ)
        env.pop("SE_HNSW_KERNEL", None)
        env.pop("SE_HNSW_PREFETCH", None)
        name, prefetch, relocate = parse_arm(kernel)
        if name != "best":
            env["SE_HNSW_KERNEL"] = name
        if prefetch is not None:
            env["SE_HNSW_PREFETCH"] = prefetch
        cmd = [
            sys.executable, "-m", "search_engine.bench.hnsw_x86_ab", "--worker",
            "--vectors", str(args.vectors), "--name", args.name,
            "--queries", str(qpath), "--truth", str(truth_path),
            "--ours", str(ours_path), "--hnswlib", str(h_path),
            "--blocks", str(args.blocks), "--efs", ",".join(map(str, args.efs)),
            "--pq-rounds", str(args.pq_rounds), "--relocate", relocate,
        ]  # fmt: skip
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        got = json.loads(res.stdout.strip().splitlines()[-1])
        got["requested"] = kernel
        raw.append({"requested": kernel, "per_query_seconds_abba": {}})
        for p in got["points"]:
            raw[-1]["per_query_seconds_abba"][str(p["ef"])] = p.pop("per_query_seconds_abba")
        out["workers"].append(got)
        save(args.name, out)
        write_atomic(
            RESULTS_DIR / f"{args.name}_raw.json.gz",
            gzip.compress(json.dumps(raw).encode(), mtime=0),
        )
        for p in got["points"]:
            r = p["qps_ratio_ours_over_hnswlib"]
            o = p["one_thread_paired"]
            b1 = p["one_thread_batch_ratio"]
            print(
                f"{kernel:>12} {got['kernel']:>8} ef={p['ef']:>3} recall {p['recall@10_ours']:.4f}"
                f" vs {p['recall@10_hnswlib']:.4f}  ratio {r['median']:.3f}"
                f" [{r['min']:.3f}, {r['max']:.3f}]"
                f"  1-thread batch {b1['median']:.3f}"
                f"  1-thread per query {o['total_time_ratio']:.3f}"
                f" [{o['total_time_ratio_ci95'][0]:.3f}, {o['total_time_ratio_ci95'][1]:.3f}]",
                flush=True,
            )
        matched = " ".join(f"{m['recall']:.4f}:{m['ratio']:.3f}" for m in got["recall_matched"])
        print(f"{kernel:>12} recall-matched per query {matched}  pages {got['pages']}", flush=True)


if __name__ == "__main__":
    main()
