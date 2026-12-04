"""BM25 query speed per evaluator on BEIR, for a timed (HARD) slot on one machine.

    uv run python -m search_engine.bench.bm25_speed scifact fiqa quora nq --out bm25_speed

For each dataset the index is built once (``title + " " + text``, k1 = 0.9,
b = 0.4, exact lengths), then up to ``--max-queries`` judged test queries (a
seeded sample) run through every evaluator (exhaustive, MaxScore, block-max
WAND) at every k, in ``--rounds`` interleaved rounds:

* one thread, one query at a time: per-query latency (p50, p99) and the
  resulting queries per second;
* ``search_batch`` over all queries on every core: batch QPS.

Each timed step first waits for the one-minute load average to fall to
``--quiet-load`` (at most ``--quiet-wait`` seconds; the wait, the load at the
start and whether the gate was met are recorded), and the top processes by CPU
are recorded before and after every dataset. Top-k lists of every evaluator are
checked against exhaustive scoring before any timing.
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import subprocess
import time

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import machine, percentiles, save

EVALUATORS = ("exhaustive", "maxscore", "block_max")


def set_evaluator(ix: InvertedIndex, name: str) -> None:
    ix.maxscore = name == "maxscore"
    ix.block_max = name == "block_max"


def top_processes() -> list[str]:
    out = subprocess.run(
        ["ps", "-Ao", "pcpu,rss,comm", "-r"], capture_output=True, text=True
    ).stdout
    return [line.strip() for line in out.splitlines()[1:11]]


def cooldown(max_load: float, max_wait_s: float) -> dict:
    t0 = time.monotonic()
    load = os.getloadavg()[0]
    while load > max_load and time.monotonic() - t0 < max_wait_s:
        time.sleep(5)
        load = os.getloadavg()[0]
    return {
        "waited_s": round(time.monotonic() - t0, 1),
        "load1_at_start": round(load, 2),
        "quiet_gate_met": load <= max_load,
    }


def one_thread(ix: InvertedIndex, texts: list[str], k: int) -> dict:
    lat = []
    t0 = time.perf_counter()
    for q in texts:
        t = time.perf_counter()
        ix.search(q, k=k)
        lat.append((time.perf_counter() - t) * 1e3)
    total = time.perf_counter() - t0
    return {"qps": len(texts) / total, "latency_ms": percentiles(lat)}


def batch(ix: InvertedIndex, texts: list[str], k: int) -> float:
    t0 = time.perf_counter()
    ix.search_batch(texts, k=k)
    return len(texts) / (time.perf_counter() - t0)


def check_exact(ix: InvertedIndex, texts: list[str], ks: list[int]) -> int:
    """Mismatching top-k lists against exhaustive scoring, over every k."""
    bad = 0
    for k in ks:
        set_evaluator(ix, "exhaustive")
        want = ix.search_batch(texts, k=k)
        for ev in EVALUATORS[1:]:
            set_evaluator(ix, ev)
            got = ix.search_batch(texts, k=k)
            bad += sum(a != b for a, b in zip(got, want, strict=True))
    return bad


def summarize(rounds: list[dict]) -> dict:
    """Median over rounds of every number, and the min-max spread of QPS."""

    def med(path: list[str]) -> float:
        xs = []
        for r in rounds:
            x = r
            for p in path:
                x = x[p]
            xs.append(x)
        return statistics.median(xs)

    one = [r["one_thread"]["qps"] for r in rounds]
    many = [r["batch_qps"] for r in rounds]
    return {
        "one_thread_qps": {"median": statistics.median(one), "min": min(one), "max": max(one)},
        "p50_ms": med(["one_thread", "latency_ms", "p50"]),
        "p99_ms": med(["one_thread", "latency_ms", "p99"]),
        "batch_qps": {"median": statistics.median(many), "min": min(many), "max": max(many)},
    }


def run_dataset(name: str, args: argparse.Namespace) -> dict:
    d = download(name)
    queries, _ = judged_queries(d, split_for(name))
    qids = sorted(queries)
    if len(qids) > args.max_queries:
        qids = sorted(random.Random(args.seed).sample(qids, args.max_queries))
    texts = [queries[q] for q in qids]
    t0 = time.perf_counter()
    ix = InvertedIndex(k1=0.9, b=0.4)
    docs = 0
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
        docs += 1
    ix.build()
    build_s = time.perf_counter() - t0
    mismatches = check_exact(ix, texts, args.k)
    print(f"{name}: {docs:,} docs, {len(texts)} queries, mismatches {mismatches}", flush=True)
    before = top_processes()
    steps: dict[str, list[dict]] = {}
    for rnd in range(args.rounds):
        for ev in EVALUATORS:
            set_evaluator(ix, ev)
            for k in args.k:
                gate = cooldown(args.quiet_load, args.quiet_wait)
                ix.search_batch(texts[:200], k=k)  # warm-up
                r = {
                    "round": rnd,
                    "gate": gate,
                    "one_thread": one_thread(ix, texts, k),
                    "batch_qps": batch(ix, texts, k),
                }
                steps.setdefault(f"{ev} k={k}", []).append(r)
                print(
                    f"{name} r{rnd} {ev} k={k}: {r['one_thread']['qps']:.0f} q/s one thread, "
                    f"p99 {r['one_thread']['latency_ms']['p99']:.3f} ms, "
                    f"{r['batch_qps']:.0f} q/s batch (load {gate['load1_at_start']})",
                    flush=True,
                )
    set_evaluator(ix, "maxscore")
    configs = []
    for key, rounds in steps.items():
        ev, k = key.split(" k=")
        s = summarize(rounds)
        ex = summarize(steps[f"exhaustive k={k}"])
        configs.append(
            {
                "evaluator": ev,
                "k": int(k),
                **s,
                "one_thread_speedup": s["one_thread_qps"]["median"]
                / ex["one_thread_qps"]["median"],
                "batch_speedup": s["batch_qps"]["median"] / ex["batch_qps"]["median"],
                "rounds": rounds,
            }
        )
    return {
        "dataset": name,
        "docs": docs,
        "queries": len(texts),
        "queries_available": len(queries),
        "build_s": build_s,
        "mismatches": mismatches,
        "top_processes_before": before,
        "top_processes_after": top_processes(),
        "quiet_gate_met_all": all(r["gate"]["quiet_gate_met"] for v in steps.values() for r in v),
        "configs": configs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet-load", type=float, default=2.5)
    ap.add_argument("--quiet-wait", type=float, default=180)
    ap.add_argument("--bg-work", action="store_true", help="other sessions were allowed to build")
    ap.add_argument("--out", default="bm25_speed")
    args = ap.parse_args()
    info = machine()
    info["bg_work"] = args.bg_work
    results = [run_dataset(n, args) for n in args.datasets]
    payload = {
        "machine": info,
        "params": {"k1": 0.9, "b": 0.4, "lucene_norms": False},
        "rounds": args.rounds,
        "query_sample_seed": args.seed,
        "note": "one machine, timed steps interleaved across evaluators and rounds; "
        "one-thread numbers are per query, batch numbers use every core",
        "datasets": results,
        "mismatches": sum(r["mismatches"] for r in results),
    }
    print(f"wrote {save(args.out, payload)}")
    raise SystemExit(1 if payload["mismatches"] else 0)


if __name__ == "__main__":
    main()
