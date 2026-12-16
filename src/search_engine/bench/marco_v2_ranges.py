"""Score the 50M doc-id ranges run against its frozen prediction.

    uv run python -m search_engine.bench.marco_v2_ranges

reads ``results/marco_v2_ranges.json``, its raw file and the frozen
``results/marco_v2_ranges_prediction.json``, and rewrites the computed keys of
``results/marco_v2_ranges_outcome.json``, keeping the notes written by hand
(``PROSE``). Values follow the prediction's ``definitions``: a p99, q/s or
CPU per query is the median over an arm's passes of one kind (one thread, 2
threads, 4 threads); per-query time is the median of an arm's one-thread
passes; the slowest 1% are the ``n // 100`` queries slowest under plain
MaxScore in this run."""

from __future__ import annotations

import gzip
import json
import operator
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.evaluator_ab import BASE as PLAIN
from search_engine.bench.marco_v2_arms import median, paired_ratio

RESULTS = Path(__file__).resolve().parents[3] / "results"
BASE = "maxscore+nt+pf8"
RANGES = "maxscore+nt+pf8+r2+l0"
KINDS = {"one_thread": "one_client", "threads_2": "two_client", "all_cores": "loaded"}
PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")

# Each claim as (value of the ranges arm, comparison, factor): the claim holds
# when the value compares to the base's same value times the factor, or, for
# a value with no base counterpart (tail_ratio), to the factor itself.
# tests/test_marco_v2_ranges.py checks each number against the claim's text.
CLAIMS: dict[str, tuple[str, str, float]] = {
    "one_client_p99_down": ("one_client_p99_ms", "le", 0.80),
    "one_client_p99_much_down": ("one_client_p99_ms", "le", 0.65),
    "tail_faster": ("tail_ratio", "le", 0.70),
    "two_client_p99_down": ("two_client_p99_ms", "lt", 1.0),
    "loaded_p99_flat": ("loaded_p99_ms", "le", 1.05),
    "loaded_p99_bounded": ("loaded_p99_ms", "le", 1.15),
    "loaded_qps_kept": ("loaded_qps", "ge", 0.90),
    "cpu_bounded": ("cpu_ms_per_query", "le", 1.15),
    "cpu_paid": ("cpu_ms_per_query", "ge", 1.0),
}
# a query counts as slowed by the split when it took over SLOW_MS under the
# base and more than SLOW_FACTOR times that split (one-thread medians)
SLOW_MS = 20.0
SLOW_FACTOR = 1.2
# claims of the second run that are not a ratio to the base: (value, comparison, bound)
COUNTS: dict[str, tuple[str, str, float]] = {
    "few_slowed": ("slowed", "le", 5),
    "shares_bounded": ("shares_over_heap_pushes", "eq", 0),
}
OPS = {
    "eq": operator.eq,
    "le": operator.le,
    "ge": operator.ge,
    "lt": operator.lt,
    "gt": operator.gt,
}


def arm_values(run: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Per arm: p99 and q/s at each load, CPU per query at each load, the
    ratio of per-query times to plain MaxScore's overall and on its slowest
    1%, the paired ratio, and mismatches over every pass."""
    a_run, a_raw = run["arms"], raw["arms"]
    per_query = {
        arm: [median(list(q)) for q in zip(*passes, strict=True)]
        for arm, passes in a_raw["one_thread"].items()
    }
    plain = per_query[PLAIN]
    n = len(plain)
    # n // 100 for any real run; at least one query for the small test runs
    slowest = sorted(range(n), key=lambda i: (-plain[i], i))[: max(1, n // 100)]

    def ratio(arm: str, ix: list[int] | range) -> float:
        return sum(per_query[arm][i] for i in ix) / sum(plain[i] for i in ix)

    out: dict[str, Any] = {}
    for arm in a_run["order"]:
        v: dict[str, Any] = {
            "ratio": ratio(arm, range(n)),
            "slowest_ratio": ratio(arm, slowest),
            "mismatches": 0,
        }
        for kind, name in KINDS.items():
            passes = a_run[kind][arm]["passes"]
            v[f"{name}_p99_ms"] = median([p["summary"]["p99_ms"] for p in passes])
            v[f"{name}_qps"] = median([p["qps"] for p in passes])
            v[f"{name}_cpu_ms_per_query"] = median([p["cpu_ms_per_query"] for p in passes])
            v["mismatches"] += sum(p["mismatches"] for p in passes)
        v["cpu_ms_per_query"] = v["one_client_cpu_ms_per_query"]
        if arm in a_run["paired"]:
            pr = a_raw["paired"][arm]
            v["paired_ratio"] = paired_ratio(pr["ns"], pr["base_first"])
            v["mismatches"] += a_run["paired"][arm]["mismatches"]
        out[arm] = v
    out[RANGES]["tail_ratio"] = out[RANGES]["slowest_ratio"] / out[BASE]["slowest_ratio"]
    return {"queries": n, "slowest": len(slowest), "arms": out}


def by_group(raw: dict[str, Any]) -> dict[str, Any]:
    """Where the ranges arm's time and CPU went against the base's, from the
    one-thread passes (each query's median over them): by tenth of the base's
    per-query time, fastest first; on the base's slowest 1%; and on the ranges
    arm's own slowest 1%, which set its p99."""
    a_raw = raw["arms"]
    t = {
        a: [median(list(q)) for q in zip(*a_raw["one_thread"][a], strict=True)]
        for a in (BASE, RANGES)
    }
    c = {
        a: [median(list(q)) for q in zip(*a_raw["cpu"]["one_thread"][a], strict=True)]
        for a in (BASE, RANGES)
    }
    n = len(t[BASE])
    order = sorted(range(n), key=lambda i: (t[BASE][i], i))
    m = max(1, n // 100)

    terms = a_raw["work"][BASE]["terms"]

    def ratios(ix: list[int]) -> dict[str, float] | None:
        if not ix:  # a tenth of a run under 10 queries (tests only)
            return None
        return {
            "time": sum(t[RANGES][i] for i in ix) / sum(t[BASE][i] for i in ix),
            "cpu": sum(c[RANGES][i] for i in ix) / sum(c[BASE][i] for i in ix),
            "base_median_ms": median([t[BASE][i] for i in ix]) / 1e6,
            "terms_median": median([terms[i] for i in ix]),
        }

    own = sorted(range(n), key=lambda i: (t[RANGES][i], i))[-m:]
    slowed = [
        i
        for i in range(n)
        if t[BASE][i] > SLOW_MS * 1e6 and t[RANGES][i] > SLOW_FACTOR * t[BASE][i]
    ]
    work = a_raw["work"][RANGES]
    return {
        "slowed": len(slowed),
        "slowed_terms_median": median([terms[i] for i in slowed]) if slowed else None,
        # queries where a range published more often than it pushed into its
        # heap (None: the run predates the shares counter)
        "shares_over_heap_pushes": sum(
            s > h for s, h in zip(work["shares"], work["heap_pushes"], strict=True)
        )
        if "shares" in work
        else None,
        "base_tenths": [ratios(order[d * n // 10 : (d + 1) * n // 10]) for d in range(10)],
        "base_slowest_1pct": ratios(order[-m:]),
        "ranges_slowest_1pct": ratios(own),
        "all": ratios(order),
    }


def over_base(vals: dict[str, Any]) -> dict[str, float]:
    """The ranges arm's values over the base's, at each load."""
    r, b = vals["arms"][RANGES], vals["arms"][BASE]
    keys = [k for k in r if k in b and isinstance(r[k], float) and k.endswith(("_ms", "_qps"))]
    keys += [k for k in r if k.endswith("_cpu_ms_per_query") and k not in keys]
    return {k: r[k] / b[k] for k in keys}


def score(
    prediction: dict[str, Any], run: dict[str, Any], vals: dict[str, Any], groups: dict
) -> list[dict]:
    arms = vals["arms"]
    claims = []
    for c in prediction["claims"]:
        cid = c["id"]
        rec: dict[str, Any] = {"id": cid, "claim": c["text"]}
        if cid == "same_results":
            rec["value"] = {a: v["mismatches"] for a, v in arms.items()}
            rec["held"] = bool(run["same_top_k_every_phase"]) and not any(rec["value"].values())
        elif cid in COUNTS:
            key, op, bound = COUNTS[cid]
            rec["value"], rec["bound"] = groups[key], bound
            rec["held"] = rec["value"] is not None and OPS[op](rec["value"], bound)
        else:
            key, op, factor = CLAIMS[cid]
            rec["value"] = arms[RANGES][key]
            rec["bound"] = factor if key == "tail_ratio" else arms[BASE][key] * factor
            rec["held"] = OPS[op](rec["value"], rec["bound"])
        claims.append(rec)
    return claims


def ranges_outcome(
    prediction: dict[str, Any], run: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    """The computed part of results/marco_v2_ranges_outcome.json."""
    vals = arm_values(run, raw)
    groups = by_group(raw)
    claims = score(prediction, run, vals, groups)
    ranges = raw["arms"]["work"][RANGES]["ranges"]
    return {
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "values": vals,
        "ranges_over_base": over_base(vals),
        "by_group": groups,
        "queries_split": sum(r > 1 for r in ranges),
        "cpu": run["machine"]["cpu"],
        "lscpu": {
            k: run["machine"]["lscpu"][k]
            for k in ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "L3 cache")
        },
        "extension_build": run["machine"]["extension_build"],
    }


def load_run(name: str = "ranges") -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    run = json.loads((RESULTS / f"marco_v2_{name}.json").read_text())
    with gzip.open(RESULTS / f"marco_v2_{name}_raw.json.gz") as f:
        raw = json.loads(f.read())
    pred = json.loads((RESULTS / f"marco_v2_{name}_prediction.json").read_text())
    return pred, run, raw


def main(argv: list[str] | None = None) -> None:
    """``marco_v2_ranges`` scores the first run, ``marco_v2_ranges ranges2`` the
    second (after the fix to how a range shares its k-th score)."""
    args = argv if argv is not None else sys.argv[1:]
    if len(args) > 1 or (args and args[0] not in ("ranges", "ranges2")):
        raise SystemExit("usage: marco_v2_ranges [ranges|ranges2]")
    name = args[0] if args else "ranges"
    pred, run, raw = load_run(name)
    path = RESULTS / f"marco_v2_{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {**ranges_outcome(pred, run, raw), **{k: old[k] for k in PROSE if k in old}}
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}")


if __name__ == "__main__":
    main()
