"""BM25 query speed per evaluator on BEIR, for a timed (HARD) slot on one machine.

    uv run python -m search_engine.bench.bm25_speed scifact fiqa quora nq --out bm25_speed

For each dataset the index is built once (``title + " " + text``, k1 = 0.9,
b = 0.4, exact lengths), then up to ``--max-queries`` judged test queries (a
seeded sample) run through every evaluator (exhaustive, MaxScore, block-max
WAND) at every k, in ``--rounds`` interleaved rounds:

* one thread, one query at a time: per-query latency (p50, p99) and the
  resulting queries per second;
* ``search_batch`` over all queries on every core: batch QPS.

A timed step is one round of one dataset: every evaluator at every k, back to
back, so the evaluators share the machine state they are compared under. Each
step first waits until at most ``--quiet-busy`` cores are busy (``util.cpu_busy``)
and every other process is under 50% CPU (at most ``--quiet-wait`` seconds; the
wait, the busy cores and load average at the start and whether the gate was met
are recorded), and records the top processes by CPU before and after. A step
counts as clean (``util.step_clean``) only if it started under the quiet gate
and no other process was above 50% CPU in either capture. Top-k lists of every evaluator are
checked against exhaustive scoring before any timing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from collections.abc import Callable

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import (
    QUIET_BUSY_CORES,
    QUIET_WAIT_S,
    RESULTS_DIR,
    cpu_busy,
    foreign_busy,
    machine,
    percentiles,
    save,
)

EVALUATORS = ("exhaustive", "maxscore", "block_max")


def set_evaluator(ix: InvertedIndex, name: str) -> None:
    ix.maxscore = name == "maxscore"
    ix.block_max = name == "block_max"


def top_processes() -> list[str]:
    """The ten busiest processes as ``pid ppid pcpu rss comm`` lines."""
    # Sorted here rather than with ``ps -r``, which sorts by CPU on macOS but
    # is not accepted by the procps ``ps`` of the Linux CI runners.
    out = subprocess.run(
        ["ps", "-Ao", "pid,ppid,pcpu,rss,comm"], capture_output=True, text=True, check=True
    ).stdout
    rows = [line.strip() for line in out.splitlines()[1:] if len(line.split()) >= 5]
    return sorted(rows, key=lambda line: float(line.split()[2]), reverse=True)[:10]


def cooldown(
    max_busy: float, max_wait_s: float, busy_cores: Callable[[], float | None] = cpu_busy
) -> dict:
    """Wait until at most ``max_busy`` cores are busy and no other process is
    above 50% CPU, for at most ``max_wait_s`` seconds. The load average is
    recorded next to the busy cores but does not gate: it counts runnable
    threads, not busy CPU (BENCH-PROTOCOL, 2026-12-08). A machine whose busy
    cores cannot be measured is flagged at once, as in ``wait_for_quiet``,
    rather than waited on."""
    t0 = time.monotonic()
    cores = busy_cores()
    busy = foreign_busy(top_processes(), own_pid=os.getpid())
    while ((cores is not None and cores > max_busy) or busy) and time.monotonic() - t0 < max_wait_s:
        time.sleep(5)
        cores = busy_cores()
        busy = foreign_busy(top_processes(), own_pid=os.getpid())
    return {
        "waited_s": round(time.monotonic() - t0, 1),
        "cpu_busy_at_start": cores,
        "load1_at_start": round(os.getloadavg()[0], 2),
        "quiet_gate_met": cores is not None and cores <= max_busy,
        "foreign_busy_at_start": busy,
        "bench_pid": os.getpid(),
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
    steps: dict[str, list[dict]] = {}
    gates = []
    for rnd in range(args.rounds):
        gate = cooldown(args.quiet_busy, args.quiet_wait)
        gate["top_processes_before"] = top_processes()
        for ev in EVALUATORS:
            set_evaluator(ix, ev)
            for k in args.k:
                ix.search_batch(texts[:200], k=k)  # warm-up
                r = {
                    "round": rnd,
                    "one_thread": one_thread(ix, texts, k),
                    "batch_qps": batch(ix, texts, k),
                }
                steps.setdefault(f"{ev} k={k}", []).append(r)
                print(
                    f"{name} r{rnd} {ev} k={k}: {r['one_thread']['qps']:.0f} q/s one thread, "
                    f"p99 {r['one_thread']['latency_ms']['p99']:.3f} ms, "
                    f"{r['batch_qps']:.0f} q/s batch",
                    flush=True,
                )
        gate["top_processes_after"] = top_processes()
        gate["cpu_busy_at_end"] = cpu_busy()
        gate["load1_at_end"] = round(os.getloadavg()[0], 2)
        gates.append(gate)
        print(
            f"{name} round {rnd}: gate {gate['quiet_gate_met']} "
            f"busy {gate['cpu_busy_at_start']} cores"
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
        "timed_steps": gates,
        "quiet_gate_met_all": all(g["quiet_gate_met"] for g in gates),
        "configs": configs,
    }


def retime(old: dict, new: dict) -> dict:
    """``old`` with the datasets of ``new`` replaced in place (same order).

    The run parameters must match, so the table still compares like with like.
    ``machine`` stays the first slot's; each retimed dataset carries its own
    ``slot`` and the file lists them under ``retimed``. The rows they replace
    move to ``superseded`` (nothing measured is dropped).
    """
    for key in ("params", "rounds", "query_sample_seed"):
        if old[key] != new[key]:
            raise SystemExit(f"--retime: {key} differs ({old[key]} vs {new[key]})")
    fresh = {r["dataset"]: r for r in new["datasets"]}
    datasets = [fresh.pop(r["dataset"], r) for r in old["datasets"]] + list(fresh.values())
    out = dict(old, datasets=datasets, mismatches=sum(r["mismatches"] for r in datasets))
    out["retimed"] = sorted(set(old.get("retimed", [])) | {r["dataset"] for r in new["datasets"]})
    replaced = {r["dataset"] for r in new["datasets"]}
    out["superseded"] = old.get("superseded", []) + [
        r for r in old["datasets"] if r["dataset"] in replaced
    ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet-busy", type=float, default=QUIET_BUSY_CORES)
    ap.add_argument("--quiet-wait", type=float, default=QUIET_WAIT_S)
    ap.add_argument("--bg-work", action="store_true", help="other sessions were allowed to build")
    ap.add_argument("--out", default="bm25_speed")
    ap.add_argument(
        "--retime",
        action="store_true",
        help="replace only these datasets in results/<out>.json, keeping the others",
    )
    args = ap.parse_args()
    info = machine()
    info["bg_work"] = args.bg_work
    results = [run_dataset(n, args) for n in args.datasets]
    for r in results:
        # Every dataset records the slot it was timed in, so a file that mixes
        # slots (after --retime) still says where each number came from.
        r["slot"] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": info}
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
    if args.retime:
        payload = retime(json.loads((RESULTS_DIR / f"{args.out}.json").read_text()), payload)
    print(f"wrote {save(args.out, payload)}")
    raise SystemExit(1 if payload["mismatches"] else 0)


if __name__ == "__main__":
    main()
