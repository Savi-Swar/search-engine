"""Recall and QPS of one HNSW graph before and after the reachability repair.

    python hnsw_reachability.py build --vectors X.npy --save g.hnsw --out build.json
    python hnsw_reachability.py load --vectors X.npy --load g.hnsw --out load.json
    python -m search_engine.bench.hnsw_reachability report --src out/ --out r.json

Runs under any version of the extension, so it can be pointed at a checkout from
before the repair existed: ``build`` with the old extension writes the graph the
1M headline was measured on (same code, same parameters); ``load`` with the old
extension searches it unchanged, and ``load`` with the new one repairs it while
loading (``unreachable_before_repair`` and ``repaired`` say how many nodes were
cut off and how many links that took), so before and after are the same graph.
Counters the old extension lacks are recorded as null.

Recall@10 is against the exact cosine top-10 in ``<vectors>.truth10.npy``; QPS
is ``search_batch`` over all queries on every core, median of ``--repeats``.
Driven by ``scripts/kaggle_hnsw_reachability.py`` on a Kaggle CPU machine.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from search_engine import Hnsw

K = 10


def recall(ids: list[int], truth: np.ndarray) -> float:
    got = np.asarray(ids, dtype=np.int64).reshape(len(truth), K)
    return float(np.mean([len(set(g) & set(t)) / K for g, t in zip(got, truth, strict=True)]))


def counters(idx: Hnsw) -> dict:
    return {
        name: getattr(idx, name, None)
        for name in ("unreachable", "repaired", "unreachable_before_repair", "self_links_removed")
    }


def sweep(idx: Hnsw, q: np.ndarray, truth: np.ndarray, efs: list[int], repeats: int) -> list:
    points = []
    for ef in efs:
        ids, _ = idx.search_batch(q, k=K, ef=ef)
        idx.search_batch(q[:200], k=K, ef=ef)  # warm-up
        runs = []
        for _ in range(repeats):
            t = time.perf_counter()
            idx.search_batch(q, k=K, ef=ef)
            runs.append(len(q) / (time.perf_counter() - t))
        points.append(
            {
                "ef": ef,
                "recall@10": recall(ids, truth),
                "qps": {"median": statistics.median(runs), "runs": runs},
            }
        )
        print(
            f"ef {ef}: recall@10 {points[-1]['recall@10']:.4f}, qps {statistics.median(runs):.0f}"
        )
    return points


def machine() -> dict:
    cpu = platform.processor()
    with contextlib.suppress(OSError, StopIteration):
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent,
    ).stdout.strip()
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "cores": os.cpu_count(),
        "loadavg_at_start": list(os.getloadavg()),
        "python": sys.version.split()[0],
        "extension": Hnsw.__module__,
        "script_commit": commit or None,
    }


def report(src: Path) -> dict:
    """Combine the kernel's phase files into one result with a per-ef summary."""

    def read(name: str) -> dict:
        return json.loads((src / name).read_text())

    before = [read(f"load_before_{r}.json") for r in (1, 2)]
    after = [read(f"load_after_{r}.json") for r in (1, 2)]
    old, new = read("build_old.json"), read("build_new.json")
    # a second fresh build, when the kernel made one: two parallel builds of the
    # same code bound the build-to-build spread of recall
    new2 = read("build_new_2.json") if (src / "build_new_2.json").exists() else None

    def sha(name: str) -> str | None:
        p = src / name
        return p.read_text().strip() if p.exists() else None

    summary = []
    for i, pt in enumerate(before[0]["points"]):
        qb = [r["points"][i]["qps"]["median"] for r in before]
        qa = [r["points"][i]["qps"]["median"] for r in after]
        summary.append(
            {
                "ef": pt["ef"],
                "recall_before": pt["recall@10"],
                "recall_after": after[0]["points"][i]["recall@10"],
                "recall_fresh_build": new["points"][i]["recall@10"],
                "recall_fresh_build_2": new2["points"][i]["recall@10"] if new2 else None,
                "qps_before": statistics.median(qb),
                "qps_after": statistics.median(qa),
                "qps_fresh_build": new["points"][i]["qps"]["median"],
            }
        )
    return {
        "machine": old["machine"],
        "old_sha": sha("old_sha"),
        "new_sha": sha("new_sha"),
        "n": old["n"],
        "dim": old["dim"],
        "m": old["m"],
        "ef_construction": old["ef_construction"],
        "num_queries": old["num_queries"],
        "note": "same graph before and after: built by old_sha, searched by old_sha "
        "(unrepaired) and loaded by new_sha (repaired while loading); QPS is the "
        "median of two interleaved rounds of five runs, all cores of a shared "
        "Kaggle CPU machine, so ratios matter, not absolute values",
        "old_graph": {
            "build_seconds": old["build_seconds"],
            "unreachable_before_repair": after[0]["reachability"]["unreachable_before_repair"],
            "repaired": after[0]["reachability"]["repaired"],
            "unreachable_after_repair": after[0]["reachability"]["unreachable"],
            "repair_seconds_in_load": after[0]["load_seconds"] - before[0]["load_seconds"],
            "self_links_removed": after[0]["reachability"].get("self_links_removed"),
        },
        "fresh_build": {"build_seconds": new["build_seconds"], **new["reachability"]},
        "fresh_build_2": {"build_seconds": new2["build_seconds"], **new2["reachability"]}
        if new2
        else None,
        "summary": summary,
        "phases": {
            "build_old": old,
            "before": before,
            "after": after,
            "build_new": new,
            "build_new_2": new2,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["build", "load", "report"])
    ap.add_argument("--vectors", type=Path)
    ap.add_argument("--src", type=Path, help="report: the kernel's out/ directory")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--load", type=Path)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "report":
        res = report(args.src)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
        for row in res["summary"]:
            print(row)
        print(f"old graph: {res['old_graph']}\nwrote {args.out}")
        return
    if args.vectors is None:
        ap.error("--vectors is required")
    q = np.load(args.vectors.with_name(args.vectors.stem + ".queries.npy"))
    truth = np.load(args.vectors.with_name(args.vectors.stem + ".truth10.npy"))
    res: dict = {"mode": args.mode, "label": args.label, "machine": machine()}
    t0 = time.perf_counter()
    if args.mode == "build":
        x = np.load(args.vectors)
        idx = Hnsw(x, m=args.m, ef_construction=args.ef_construction, metric="cosine")
        res["build_seconds"] = time.perf_counter() - t0
        res.update(n=len(x), dim=int(x.shape[1]), m=args.m, ef_construction=args.ef_construction)
        del x
        if args.save:
            idx.save(str(args.save))
    else:
        idx = Hnsw.load(str(args.load))
        res["load_seconds"] = time.perf_counter() - t0
        res.update(n=len(idx), dim=idx.dim)
    res["max_level"] = idx.max_level
    res["reachability"] = counters(idx)
    print(f"{args.label} {args.mode}: {res['reachability']}", flush=True)
    res["num_queries"] = len(q)
    res["points"] = sweep(idx, q, truth, args.efs, args.repeats)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
