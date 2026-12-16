"""Score the 50M fused-pivot run against its frozen prediction.

    uv run python -m search_engine.bench.marco_v2_fp

reads ``results/marco_v2_fp.json``, its raw file and the frozen
``results/marco_v2_fp_prediction.json``, and rewrites the computed keys of
``results/marco_v2_fp_outcome.json``, keeping the notes written by hand
(``PROSE``). The values follow the prediction's ``definitions`` and are
computed as for the arms run (``marco_v2_arms.arm_values``): per-query time is
the median of an arm's 4 one-thread passes, loaded queries a second and p99
the median of its 4 four-thread passes, the slowest 1% the ``n // 100``
queries slowest under plain MaxScore in this run."""

from __future__ import annotations

import gzip
import json
import operator
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.evaluator_ab import BASE
from search_engine.bench.marco_v2_arms import arm_values, deciles, ns_per_step

RESULTS = Path(__file__).resolve().parents[3] / "results"
NT = "maxscore+nt+pf8"
NTFP = "maxscore+nt+pf8+fp"
FP = "maxscore+fp"
FUSED = (FP, NTFP)
PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")

# Each claim as (arm, value, comparison, threshold). A threshold that is a
# tuple is (arm, value, factor, offset): that arm's value times the factor plus
# the offset. tests/test_marco_v2_fp.py checks each number against the claim's text.
CLAIMS: dict[str, tuple[str, str, str, float | tuple[str, str, float, float]]] = {
    "fp_alone_faster": (FP, "ratio", "le", 0.95),
    "fp_alone_paired": (FP, "paired_ratio", "le", 0.95),
    "fp_tail_no_worse": (FP, "tail_ratio", "le", (FP, "ratio", 1.0, 0.02)),
    "fp_on_nt_tail": (NTFP, "tail_ratio", "le", (NT, "tail_ratio", 0.95, 0.0)),
    "fp_on_nt_tail_not_huge": (NTFP, "tail_ratio", "ge", (NT, "tail_ratio", 0.75, 0.0)),
    "fp_on_nt_loaded": (NTFP, "loaded_qps", "ge", (NT, "loaded_qps", 1.0, 0.0)),
    "fp_on_nt_p99": (NTFP, "loaded_p99_ms", "lt", (NT, "loaded_p99_ms", 1.0, 0.0)),
}
OPS = {"le": operator.le, "ge": operator.ge, "lt": operator.lt, "gt": operator.gt}
P99_LINE_MS = 100.0


def fused_work(raw: dict[str, Any], arm: str) -> dict[str, Any]:
    """How a fused arm's work counters compare with plain MaxScore's: the
    counters that differ on any query (pivot_scan aside), and the queries where
    pivot_scan is below plain's or above plain's plus the query's terms squared."""
    w = raw["arms"]["work"]
    base, mine = w[BASE], w[arm]
    differ = [c for c in base if c != "pivot_scan" and mine[c] != base[c]]
    ps, bs, terms = mine["pivot_scan"], base["pivot_scan"], base["terms"]
    below = sum(p < b for p, b in zip(ps, bs, strict=True))
    above = sum(p > b + t * t for p, b, t in zip(ps, bs, terms, strict=True))
    extra = [p - b for p, b in zip(ps, bs, strict=True)]
    return {
        "counters_differ": differ,
        "pivot_scan_below_plain": below,
        "pivot_scan_above_bound": above,
        "pivot_scan_extra_max": max(extra),
        "pivot_scan_over_plain": sum(ps) / sum(bs),
    }


def pivot_per_step(raw: dict[str, Any], slowest: list[int]) -> dict[str, float]:
    """Plain MaxScore's essential cursors scanned per step (pivot_scan over
    steps) and its mean terms, over every query and over the slowest 1%:
    the scan the fused pivot saves is one of these per step."""
    w = raw["arms"]["work"][BASE]
    ps, st, terms = w["pivot_scan"], w["steps"], w["terms"]
    n = len(st)
    return {
        "all": sum(ps) / sum(st),
        "slowest": sum(ps[i] for i in slowest) / sum(st[i] for i in slowest),
        "terms_all": sum(terms) / n,
        "terms_slowest": sum(terms[i] for i in slowest) / len(slowest),
    }


def score(
    prediction: dict[str, Any], run: dict[str, Any], raw: dict[str, Any], vals: dict[str, Any]
) -> list[dict[str, Any]]:
    arms = vals["arms"]
    claims = []
    for c in prediction["claims"]:
        cid = c["id"]
        rec: dict[str, Any] = {"id": cid, "claim": c["text"]}
        if cid == "same_results":
            rec["value"] = {a: v["mismatches"] for a, v in arms.items()}
            rec["held"] = run["same_top_k_every_phase"] and all(
                m == 0 for m in rec["value"].values()
            )
        elif cid == "fp_same_work":
            rec["value"] = {a: fused_work(raw, a) for a in FUSED}
            rec["held"] = all(
                not v["counters_differ"]
                and v["pivot_scan_below_plain"] == 0
                and v["pivot_scan_above_bound"] == 0
                for v in rec["value"].values()
            )
        elif cid == "no_arm_meets_p99":
            rec["value"] = {a: v["loaded_p99_ms"] for a, v in arms.items()}
            rec["held"] = min(rec["value"].values()) >= P99_LINE_MS
        else:
            arm, key, op, threshold = CLAIMS[cid]
            if isinstance(threshold, tuple):
                other, other_key, factor, offset = threshold
                bound = arms[other][other_key] * factor + offset
            else:
                bound = threshold
            rec["value"] = arms[arm][key]
            rec["bound"] = bound
            rec["held"] = OPS[op](rec["value"], bound)
        claims.append(rec)
    return claims


def fp_outcome(
    prediction: dict[str, Any], run: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    """The computed part of results/marco_v2_fp_outcome.json."""
    vals = arm_values(run, raw)
    slowest = vals.pop("_slowest_ix")
    claims = score(prediction, run, raw, vals)
    a = vals["arms"]
    by_id = {c["id"]: c["held"] for c in claims}
    sound = by_id["same_results"] and by_id["fp_same_work"]
    return {
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "values": vals,
        "fp_on_nt": {
            "ratio": a[NTFP]["ratio"] / a[NT]["ratio"],
            "tail_ratio": a[NTFP]["tail_ratio"] / a[NT]["tail_ratio"],
            "loaded_qps": a[NTFP]["loaded_qps"] / a[NT]["loaded_qps"],
            "loaded_p99_ms": a[NTFP]["loaded_p99_ms"] / a[NT]["loaded_p99_ms"],
        },
        "deciles": deciles(raw),
        "ns_per_plain_step": ns_per_step(raw, slowest),
        "pivot_per_step": pivot_per_step(raw, slowest),
        # the prediction's decisions: the fused arm becomes the baseline only
        # if it is sound and fp_on_nt_tail held
        "baseline_for_next": NTFP if sound and by_id["fp_on_nt_tail"] else NT,
        "cpu": run["machine"]["cpu"],
        "lscpu": {
            k: run["machine"]["lscpu"][k]
            for k in ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "L3 cache")
        },
        "extension_build": run["machine"]["extension_build"],
    }


def load_run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    run = json.loads((RESULTS / "marco_v2_fp.json").read_text())
    with gzip.open(RESULTS / "marco_v2_fp_raw.json.gz") as f:
        raw = json.loads(f.read())
    pred = json.loads((RESULTS / "marco_v2_fp_prediction.json").read_text())
    return pred, run, raw


def main(argv: list[str] | None = None) -> None:
    if argv if argv is not None else sys.argv[1:]:
        raise SystemExit("usage: marco_v2_fp")
    pred, run, raw = load_run()
    path = RESULTS / "marco_v2_fp_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {**fp_outcome(pred, run, raw), **{k: old[k] for k in PROSE if k in old}}
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}")


if __name__ == "__main__":
    main()
