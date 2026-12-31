"""Lanes 1 and 2 against Lucene (Anserini 2.4.0): the scored rows.

    python -m search_engine.bench.lucene_lanes args JOB
    python -m search_engine.bench.lucene_lanes outcome --cleared-head SHA [--results-dir D]

``args`` prints the ``lucene_ab run`` arguments of a scored job (``msmarco``:
MS MARCO v1 passage, 8,841,823 passages, 6,980 dev queries; ``v2_50m``: the
first 50M MS MARCO v2 passages, all 8,184 dev and dev2 queries). The job adds
only where files go (``--out-dir``, ``--work``, ``--jar-cache``).
``outcome`` scores ``results/lucene_lanes_<JOB>.json`` against
``results/lucene_lanes_prediction.json`` (frozen once pushed) into
``results/lucene_lanes_outcome.json``, keeping its prose keys.

The measures (``lucene_ab``):

- Query latency, one thread, top 10, both processes on one vCPU. A ratio is
  Lucene's time over ours (above 1: ours is faster), of the means and of the
  p99s over queries, in two designs: paired (L, O, O, L inside each query)
  and blocks (L, O, O, L passes). Three rounds of each; a query's time is the
  mean of its reps in a round, then the median over rounds.
- Build time at equal threads: Anserini's ``IndexCollection`` (no optimize)
  over ours, the median of each arm's builds.
- Rankings: a query is flagged when its top 10 mismatch or a score differs
  by more than 1e-4 relative (tie-only lists are accepted). After the timed
  rounds our file's avgdl is set to Lucene's and every query is ranked again;
  a query still flagged then is token-attributed when a document in either
  list or a query term has a different token stream in the two analyzers,
  else unexplained.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.util import RESULTS_DIR, write_atomic

JOBS: dict[str, dict[str, Any]] = {
    "msmarco": {
        "dataset": "msmarco",
        "v2_limit": 0,
        "ours_format": "raw",
        "build_order": "A1 O1 O4 A4 A4 O4 O1 A1",
    },
    "v2_50m": {
        "dataset": "msmarco-v2",
        "v2_limit": 50_000_000,
        "ours_format": "packed",
        "build_order": "A4 O4 O4 A4",
    },
}
COMMON = {
    "rounds": 3,
    "k": 10,
    "warm": 2,
    "warm_min": 20_000,
    "limit_queries": 0,
    "files": 16,
    "part_docs": 500_000,
    "cpu": "2",
    "jvm_cpu": "3",
}
QUERIES = {"msmarco": 6980, "v2_50m": 8184}
DOCS = {"msmarco": 8_841_823, "v2_50m": 50_000_000}
DESIGNS = ("paired", "blocks")
TARGET_LATENCY = 1.2  # Lucene / ours, mean and p99, both designs
TARGET_BUILD = 1.5  # Anserini / ours at 4 threads, MS MARCO v1
BANDS = {
    "mean:msmarco": (0.85, 1.30),
    "p99:msmarco": (0.75, 1.15),
    "mean:v2_50m": (0.60, 1.25),
    "p99:v2_50m": (0.40, 1.10),
    "build4:msmarco": (0.80, 1.20),
    "build1:msmarco": (0.70, 1.00),
    "build4:v2_50m": (0.90, 1.50),
}
DESIGN_GAP = 0.05  # paired and blocks mean ratios within this of each other
AVGDL_CLEARS = 0.70  # share of the built-flagged queries Lucene's avgdl clears (MS MARCO v1)
QUALITY = {  # MS MARCO v1 dev, trec_eval tie order, from the 8.8M smoke
    "lucene_norms": (0.18357057579478794, 0.00005),
    "exact": (0.1841972529221814, 0.00005),
}
CLAIMS = {
    "target:msmarco": 0.03,
    "target:v2_50m": 0.02,
    "target_build:msmarco": 0.02,
    "band:mean:msmarco": 0.70,
    "band:p99:msmarco": 0.70,
    "band:mean:v2_50m": 0.65,
    "band:p99:v2_50m": 0.65,
    "band:build4:msmarco": 0.80,
    "band:build1:msmarco": 0.80,
    "band:build4:v2_50m": 0.60,
    "designs_agree": 0.80,
    "unexplained:msmarco": 0.90,
    "unexplained:v2_50m": 0.85,
    "avgdl_clears:msmarco": 0.80,
    "docs": 0.95,
    "quality:msmarco": 0.95,
}
PROSE = ("reading", "notes")


def config(job: str) -> dict[str, Any]:
    return {**JOBS[job], **COMMON}


def args_line(job: str) -> str:
    c = config(job)
    out = [f"--dataset {c['dataset']}"]
    if c["v2_limit"]:
        out.append(f"--v2-limit {c['v2_limit']}")
    out += [
        f"--ours-format {c['ours_format']}",
        # commas, not quoted spaces: the plan runs this line through an
        # unquoted $(...), which splits words and keeps quote characters
        f"--build-order {c['build_order'].replace(' ', ',')}",
        f"--rounds {c['rounds']} --k {c['k']} --warm {c['warm']} --warm-min {c['warm_min']}",
        f"--files {c['files']} --part-docs {c['part_docs']}",
        f"--cpu {c['cpu']} --jvm-cpu {c['jvm_cpu']}",
        f"--out lucene_lanes_{job}",
    ]
    return " ".join(out)


def problems(job: str, r: dict[str, Any] | None, cleared_head: str) -> list[str]:
    """Why a job file does not count (empty: it counts)."""
    if r is None:
        return ["no file"]
    out = []
    if r.get("phase") != "done":
        out.append(f"phase {r.get('phase')!r}")
    got = r.get("config", {})
    for key, want in config(job).items():
        if got.get(key) != want:
            out.append(f"config {key} {got.get(key)!r}, planned {want!r}")
    if r.get("commit") != cleared_head:
        out.append(f"commit {r.get('commit')!r}, cleared {cleared_head!r}")
    if r.get("commit_dirty") is not False:
        out.append(f"commit_dirty {r.get('commit_dirty')!r}")
    if r.get("queries") != QUERIES[job]:
        out.append(f"queries {r.get('queries')!r}, planned {QUERIES[job]}")
    for d in DESIGNS:
        if (r.get(d) or {}).get("rounds") != COMMON["rounds"]:
            out.append(f"{d} rounds {(r.get(d) or {}).get('rounds')!r}")
    if not r.get("machine", {}).get("cpu"):
        out.append("no CPU model recorded")
    if "avgdl" not in r:
        out.append("no avgdl phase")
    return out


def ratios(r: dict[str, Any], stat: str) -> dict[str, float]:
    return {d: r[d][f"{stat}_ratio"] for d in DESIGNS}


def build_ratio(r: dict[str, Any], threads: int) -> float | None:
    s = r.get("build_summary", {})
    a, o = s.get(f"A{threads}"), s.get(f"O{threads}")
    return a["median_s"] / o["median_s"] if a and o else None


def docs_equal(job: str, r: dict[str, Any]) -> bool:
    a = r["avgdl"]
    want = DOCS[job]
    return (
        r.get("input", {}).get("docs") == want
        and a["lucene"]["max_doc"] == want
        and a["lucene"]["doc_count"] == want
        and a["ours_docs"] == want
    )


def check_prediction(pred: dict[str, Any]) -> None:
    """Refuse a prediction whose rules differ from this module's."""
    want = {
        "jobs": {j: config(j) for j in JOBS},
        "queries": QUERIES,
        "docs": DOCS,
        "target_latency": TARGET_LATENCY,
        "target_build": TARGET_BUILD,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "design_gap": DESIGN_GAP,
        "avgdl_clears": AVGDL_CLEARS,
        "quality": {k: list(v) for k, v in QUALITY.items()},
        "claims": CLAIMS,
    }
    got = {k: pred.get("rules", {}).get(k) for k in want}
    diff = [k for k in want if got[k] != want[k]]
    if diff:
        raise SystemExit(f"prediction differs from lucene_lanes on {diff}")


def score(runs: dict[str, dict[str, Any] | None], cleared_head: str) -> dict[str, Any]:
    """Every claim from the job files. A claim whose job does not count is
    not called, and the target rows on it are not met."""
    if not re.fullmatch(r"[0-9a-f]{40}", cleared_head):
        raise SystemExit("--cleared-head must be a full 40-character SHA")
    jobs = {}
    ok = {}
    for j in JOBS:
        p = problems(j, runs.get(j), cleared_head)
        jobs[j] = {"problems": p, "counts": not p}
        if runs.get(j) is not None:
            jobs[j]["cpu"] = runs[j].get("machine", {}).get("cpu")
        if not p:
            ok[j] = runs[j]
    claims: list[dict[str, Any]] = []

    def claim(cid: str, value: Any, held: bool | None) -> None:
        claims.append({"id": cid, "p": CLAIMS[cid], "value": value, "held": held})

    def in_band(key: str, v: float | None) -> bool | None:
        if v is None:
            return None
        lo, hi = BANDS[key]
        return lo <= v <= hi

    for j in JOBS:
        r = ok.get(j)
        if r is None:
            for cid in [c for c in CLAIMS if c.endswith(f":{j}")]:
                claim(cid, None, None)
            continue
        mean, p99 = ratios(r, "mean"), ratios(r, "p99")
        v = {"mean": mean, "p99": p99}
        claim(f"target:{j}", v, all(x >= TARGET_LATENCY for x in [*mean.values(), *p99.values()]))
        for stat, vals in v.items():
            key = f"{stat}:{j}"
            claim(f"band:{key}", vals, all(in_band(key, x) for x in vals.values()))
        b4 = build_ratio(r, 4)
        claim(f"band:build4:{j}", b4, in_band(f"build4:{j}", b4))
        a = r["avgdl"]
        claim(f"unexplained:{j}", a["unexplained"], a["unexplained"] == 0)
        if j == "msmarco":
            claim("target_build:msmarco", b4, b4 is not None and b4 >= TARGET_BUILD)
            b1 = build_ratio(r, 1)
            claim("band:build1:msmarco", b1, in_band("build1:msmarco", b1))
            share = a["cleared_by_avgdl"] / a["flagged_built"] if a["flagged_built"] else 1.0
            claim("avgdl_clears:msmarco", share, share >= AVGDL_CLEARS)
            q = r.get("quality", {})
            got = {k: q.get(k, {}).get("mrr@10") for k in QUALITY}
            held = all(
                got[k] is not None and abs(got[k] - c) <= tol for k, (c, tol) in QUALITY.items()
            )
            claim("quality:msmarco", got, held)
    if len(ok) == len(JOBS):
        gaps = {
            j: abs(r["paired"]["mean_ratio"] - r["blocks"]["mean_ratio"]) for j, r in ok.items()
        }
        claim("designs_agree", gaps, all(g <= DESIGN_GAP for g in gaps.values()))
        claim("docs", {j: docs_equal(j, r) for j, r in ok.items()},
              all(docs_equal(j, r) for j, r in ok.items()))  # fmt: skip
    else:
        claim("designs_agree", None, None)
        claim("docs", None, None)
    order = list(CLAIMS)
    claims.sort(key=lambda c: order.index(c["id"]))
    called = [c for c in claims if c["held"] is not None]
    targets = {c["id"]: c["held"] is True for c in claims if c["id"].startswith("target")}
    return {
        "jobs": jobs,
        "claims": claims,
        "held": sum(c["held"] is True for c in called),
        "called": len(called),
        "not_called": [c["id"] for c in claims if c["held"] is None],
        "targets_met": targets,
    }


def outcome(results_dir: Path, prediction: Path, cleared_head: str) -> dict[str, Any]:
    pred = json.loads(prediction.read_text())
    check_prediction(pred)
    runs = {}
    for j in JOBS:
        f = results_dir / f"lucene_lanes_{j}.json"
        runs[j] = json.loads(f.read_text()) if f.exists() else None
    out = score(runs, cleared_head)
    out["cleared_head"] = cleared_head
    path = results_dir / "lucene_lanes_outcome.json"
    if path.exists():
        old = json.loads(path.read_text())
        out |= {k: old[k] for k in PROSE if k in old}
    write_atomic(path, (json.dumps(out, indent=2) + "\n").encode())
    return out


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["args"] and len(argv) == 2 and argv[1] in JOBS:
        print(args_line(argv[1]))
        return
    if argv[:1] != ["outcome"]:
        raise SystemExit(
            "usage: lucene_lanes args msmarco|v2_50m | outcome --cleared-head SHA [--results-dir D]"
        )
    ap = argparse.ArgumentParser(prog="lucene_lanes outcome")
    ap.add_argument("--cleared-head", required=True)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--prediction", type=Path, default=RESULTS_DIR / "lucene_lanes_prediction.json")
    a = ap.parse_args(argv[1:])
    out = outcome(a.results_dir, a.prediction, a.cleared_head)
    print(f"{out['held']} of {out['called']} called claims held; targets {out['targets_met']}")


if __name__ == "__main__":
    main()
