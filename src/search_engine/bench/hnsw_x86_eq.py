"""Our HNSW against hnswlib on x86, one thread, at equal recall: the scored row.

    python -m search_engine.bench.hnsw_x86_eq args
    python -m search_engine.bench.hnsw_x86_eq outcome --cleared-head SHA [--results-dir D]

``args`` prints the ``hnsw_x86_ab`` arguments every scored job runs
(``scripts/hnsw-x86-eq-job.sh N`` passes them). ``outcome`` scores the job
files ``results/hnsw_x86_eq_<N>.json`` against
``results/hnsw_x86_eq_prediction.json`` (frozen once pushed) into
``results/hnsw_x86_eq_outcome.json``, keeping its prose keys.

The measure. In each job one process holds both indexes. At every ef it
times each query on one thread as ours, hnswlib, hnswlib, ours, over two
passes (forward, then back). A job's score for an arm is the geometric mean,
over ``CLAIM_EFS``, of ``hnsw_x86_ab.recall_matched``: hnswlib's mean
per-query time interpolated at our recall between its two neighbouring ef
points (log time against -log(1 - recall)), over ours. Above 1, ours is
faster. A CPU model's score is the median of its counting jobs' scores.
"At or above" on a model means that median is at least ``AT_OR_ABOVE``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.util import RESULTS_DIR, write_atomic

SCORED = "best-pf8-hp"  # best kernel, 8-line row prefetch, vectors and links on 2 MiB pages
BASE = "best"  # what Hnsw.load serves today: best kernel, 2-line prefetch, mapped vectors
ARMS = (BASE, SCORED)
EFS = (10, 14, 20, 28, 40, 56, 80, 113, 160, 226)
CLAIM_EFS = (14, 20, 28, 40, 56, 80, 113)  # 10 and 226 only bracket hnswlib's curve
BLOCKS, PQ_ROUNDS = 5, 2
JOBS = (1, 2, 3, 4)
MIN_COUNTING = 3
MAX_RERUNS = 2
AT_OR_ABOVE = 1.0
RECALL_SLACK = 0.003
SETUP = {
    "n": 100_000,
    "dim": 384,
    "queries": 1000,
    "m": 16,
    "ef_construction": 200,
    "efs": list(EFS),
    "blocks": BLOCKS,
    "pq_rounds": PQ_ROUNDS,
    "kernels": list(ARMS),
}
# chance the scored arm is at or above on a model, and how often the runner
# pool hands out each model (CPU strings in committed results files, runner
# models only, 2026-12-29)
P_AT_OR_ABOVE = {
    "AMD EPYC 9V74 80-Core Processor": 0.95,
    "AMD EPYC 9V45 96-Core Processor": 0.80,
    "AMD EPYC 7763 64-Core Processor": 0.65,
    "Intel(R) Xeon(R) 6975P-C": 0.25,
    "Intel(R) Xeon(R) 6973P-C": 0.25,
    "INTEL(R) XEON(R) PLATINUM 8573C": 0.35,
    "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz": 0.40,
}
P_OTHER_MODEL = 0.5
POOL_COUNTS = {
    "AMD EPYC 9V74 80-Core Processor": 38,
    "AMD EPYC 9V45 96-Core Processor": 37,
    "AMD EPYC 7763 64-Core Processor": 33,
    "Intel(R) Xeon(R) 6975P-C": 26,
    "INTEL(R) XEON(R) PLATINUM 8573C": 19,
    "Intel(R) Xeon(R) 6973P-C": 11,
    "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz": 6,
}
BANDS = {
    "AMD EPYC 9V74 80-Core Processor": (1.12, 1.50),
    "Intel(R) Xeon(R) 6975P-C": (0.85, 1.05),
}
# fixed claims: id -> chance (model claims are added per model drawn)
CLAIMS = {
    "row": 0.21,  # row_chance(), rounded; a test recomputes it
    "band:AMD EPYC 9V74 80-Core Processor": 0.75,
    "band:Intel(R) Xeon(R) 6975P-C": 0.70,
    "hp_gain": 0.75,
    "recall": 0.95,
}
PROSE = ("reading", "notes")


def args_line() -> str:
    """The hnsw_x86_ab arguments of every scored job."""
    return (
        f"--kernels {','.join(ARMS)} --efs {','.join(map(str, EFS))}"
        f" --blocks {BLOCKS} --pq-rounds {PQ_ROUNDS}"
    )


def row_chance() -> float:
    """The row's chance: every model among ``len(JOBS)`` draws from the pool
    is at or above, models independent, each draw by ``POOL_COUNTS``."""
    total = sum(POOL_COUNTS.values())
    models = list(POOL_COUNTS)

    def go(i: int, drawn: frozenset[str]) -> float:
        if i == len(JOBS):
            return math.prod(P_AT_OR_ABOVE[m] for m in drawn)
        return sum(POOL_COUNTS[m] / total * go(i + 1, drawn | {m}) for m in models)

    return go(0, frozenset())


def worker(job: dict[str, Any], arm: str) -> dict[str, Any] | None:
    found = [w for w in job.get("workers", []) if w.get("requested") == arm]
    return found[0] if len(found) == 1 else None


def job_score(job: dict[str, Any], arm: str) -> float | None:
    """Geometric mean of the recall-matched ratios at ``CLAIM_EFS``; None
    unless the arm ran and every claim ef was matched."""
    w = worker(job, arm)
    if w is None:
        return None
    by_ef = {m["ef"]: m["ratio"] for m in w.get("recall_matched", [])}
    if any(ef not in by_ef or not by_ef[ef] > 0 for ef in CLAIM_EFS):
        return None
    return math.exp(sum(math.log(by_ef[ef]) for ef in CLAIM_EFS) / len(CLAIM_EFS))


def job_problems(job: dict[str, Any] | None, cleared_head: str) -> list[str]:
    """Why a job does not count (empty: it counts)."""
    if job is None:
        return ["no file"]
    problems = []
    setup = job.get("setup", {})
    for key, want in SETUP.items():
        if setup.get(key) != want:
            problems.append(f"setup {key} {setup.get(key)!r}, planned {want!r}")
    if setup.get("commit") != cleared_head:
        problems.append(f"commit {setup.get('commit')!r}, cleared {cleared_head!r}")
    if setup.get("commit_dirty") is not False:
        problems.append(f"commit_dirty {setup.get('commit_dirty')!r}")
    requested = [w.get("requested") for w in job.get("workers", [])]
    if requested != list(ARMS):
        problems.append(f"arms {requested!r}, planned {list(ARMS)!r}")
    for arm in ARMS:
        if worker(job, arm) is not None and job_score(job, arm) is None:
            problems.append(f"{arm}: not every claim ef matched")
    if not job.get("machine", {}).get("cpu"):
        problems.append("no CPU model recorded")
    return problems


def recall_gap(job: dict[str, Any]) -> float | None:
    """Smallest (ours - hnswlib) recall@10 over ``EFS`` in the scored arm,
    rounded to 0.0001: recall@10 over 1,000 queries is a multiple of 0.0001,
    and the recorded floats carry noise (0.8666999999999951)."""
    w = worker(job, SCORED)
    if w is None:
        return None
    gaps = {p["ef"]: p["recall@10_ours"] - p["recall@10_hnswlib"] for p in w["points"]}
    if set(gaps) != set(EFS):
        return None
    return round(min(gaps.values()), 4)


def check_prediction(pred: dict[str, Any]) -> None:
    """Refuse a prediction whose claims or rules differ from this module's."""
    want = {
        "claims": CLAIMS,
        "p_at_or_above": P_AT_OR_ABOVE,
        "p_other_model": P_OTHER_MODEL,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "scored_arm": SCORED,
        "base_arm": BASE,
        "claim_efs": list(CLAIM_EFS),
        "at_or_above": AT_OR_ABOVE,
        "recall_slack": RECALL_SLACK,
        "min_counting_jobs": MIN_COUNTING,
        "setup": SETUP,
    }
    got = {k: pred.get("rules", {}).get(k) for k in want}
    diff = [k for k in want if got[k] != want[k]]
    if diff:
        raise SystemExit(f"prediction differs from hnsw_x86_eq on {diff}")


def score(jobs: dict[int, dict[str, Any] | None], cleared_head: str) -> dict[str, Any]:
    """Every claim from the job files; a claim with no value is not called."""
    if not re.fullmatch(r"[0-9a-f]{40}", cleared_head):
        raise SystemExit("--cleared-head must be a full 40-character SHA")
    rows: dict[str, dict[str, Any]] = {}
    counting = {}
    for n in JOBS:
        job = jobs.get(n)
        problems = job_problems(job, cleared_head)
        row: dict[str, Any] = {"problems": problems, "counts": not problems}
        if job is not None:
            row["cpu"] = job.get("machine", {}).get("cpu")
            row["score"] = {arm: job_score(job, arm) for arm in ARMS}
            row["recall_gap_min"] = recall_gap(job)
        rows[str(n)] = row
        if not problems:
            counting[n] = job
    by_model: dict[str, dict[str, Any]] = {}
    for n, job in counting.items():
        cpu = job["machine"]["cpu"]
        by_model.setdefault(cpu, {"jobs": []})["jobs"].append(n)
    for m in by_model.values():
        for arm in ARMS:
            m[arm] = statistics.median(job_score(counting[n], arm) for n in m["jobs"])
    enough = len(counting) >= MIN_COUNTING
    claims = []

    def claim(cid: str, p: float, value: Any, held: bool | None) -> None:
        claims.append({"id": cid, "p": p, "value": value, "held": held if enough else None})

    for cpu, m in sorted(by_model.items()):
        claim(f"at_or_above:{cpu}", P_AT_OR_ABOVE.get(cpu, P_OTHER_MODEL), m[SCORED],
              m[SCORED] >= AT_OR_ABOVE)  # fmt: skip
    row_held = bool(by_model) and all(m[SCORED] >= AT_OR_ABOVE for m in by_model.values())
    claim("row", CLAIMS["row"], {c: m[SCORED] for c, m in by_model.items()}, row_held)
    for cpu, (lo, hi) in BANDS.items():
        if cpu in by_model:
            v = by_model[cpu][SCORED]
            claim(f"band:{cpu}", CLAIMS[f"band:{cpu}"], v, lo <= v <= hi)
        else:
            claims.append({"id": f"band:{cpu}", "p": CLAIMS[f"band:{cpu}"], "value": None,
                           "held": None})  # fmt: skip
    gains = {str(n): job_score(j, SCORED) / job_score(j, BASE) for n, j in counting.items()}
    claim("hp_gain", CLAIMS["hp_gain"], gains, bool(gains) and min(gains.values()) >= 1.0)
    gaps = {str(n): recall_gap(j) for n, j in counting.items()}
    close = bool(gaps) and all(g is not None and g >= -RECALL_SLACK for g in gaps.values())
    claim("recall", CLAIMS["recall"], gaps, close)
    called = [c for c in claims if c["held"] is not None]
    return {
        "jobs": rows,
        "counting_jobs": sorted(counting),
        "by_model": by_model,
        "claims": claims,
        "held": sum(c["held"] is True for c in called),
        "called": len(called),
        "not_called": [c["id"] for c in claims if c["held"] is None],
        "row_decision": {"met": row_held if enough else None, "enough_jobs": enough},
    }


def outcome(results_dir: Path, prediction: Path, cleared_head: str) -> dict[str, Any]:
    pred = json.loads(prediction.read_text())
    check_prediction(pred)
    jobs = {}
    for n in JOBS:
        f = results_dir / f"hnsw_x86_eq_{n}.json"
        jobs[n] = json.loads(f.read_text()) if f.exists() else None
    out = score(jobs, cleared_head)
    out["cleared_head"] = cleared_head
    path = results_dir / "hnsw_x86_eq_outcome.json"
    if path.exists():
        old = json.loads(path.read_text())
        out |= {k: old[k] for k in PROSE if k in old}
    write_atomic(path, (json.dumps(out, indent=2) + "\n").encode())
    return out


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["args"]:
        print(args_line())
        return
    if argv[:1] != ["outcome"]:
        raise SystemExit("usage: hnsw_x86_eq args | outcome --cleared-head SHA [--results-dir D]")
    ap = argparse.ArgumentParser(prog="hnsw_x86_eq outcome")
    ap.add_argument("--cleared-head", required=True)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--prediction", type=Path, default=RESULTS_DIR / "hnsw_x86_eq_prediction.json")
    a = ap.parse_args(argv[1:])
    out = outcome(a.results_dir, a.prediction, a.cleared_head)
    print(f"{out['held']} of {out['called']} called claims held; row {out['row_decision']}")


if __name__ == "__main__":
    main()
