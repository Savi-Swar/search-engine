"""Score the 50M evaluator-arms run against its frozen prediction.

    uv run python -m search_engine.bench.marco_v2_arms

reads ``results/marco_v2_arms.json``, its raw file and the frozen
``results/marco_v2_arms_prediction.json``, and rewrites the computed keys of
``results/marco_v2_arms_outcome.json``, keeping the notes written by hand
(``PROSE``). Every value follows the prediction's ``definitions``: an arm's
per-query time is the median of its one-thread passes, a ratio is a sum of
per-query times over plain MaxScore's, the slowest 1% are the ``n // 100``
queries slowest under plain MaxScore in this run."""

from __future__ import annotations

import gzip
import json
import operator
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.evaluator_ab import BASE

RESULTS = Path(__file__).resolve().parents[3] / "results"
NT = "maxscore+nt+pf8"
BMM = "block_maxscore"
PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
TAIL_COUNTERS = (
    "terms",
    "postings_total",
    "steps",
    "block_skips",
    "doc_skips",
    "range_skips",
    "block_checks",
    "scored",
    "seeks",
    "postings_skipped",
)

# Each claim of the prediction as (arm, value, comparison, threshold); a
# threshold that is a string names another value of the same arm, plus an
# offset. tests/test_marco_v2_arms.py checks each number against the claim's text.
CLAIMS: dict[str, tuple[str, str, str, float | tuple[str, float]]] = {
    "nt_faster": (NT, "ratio", "le", 0.95),
    "nt_not_huge": (NT, "ratio", "ge", 0.75),
    "nt_paired": (NT, "paired_ratio", "le", 0.95),
    "nt_tail_no_better": (NT, "tail_ratio", "ge", ("ratio", -0.02)),
    "bmm_slower": (BMM, "ratio", "gt", 1.0),
    "bmm_tail_relatively_better": (BMM, "tail_ratio", "lt", ("ratio", 0.0)),
}
OPS = {"le": operator.le, "ge": operator.ge, "lt": operator.lt, "gt": operator.gt}
P99_LINE_MS = 100.0


def median(xs: list[float]) -> float:
    """The middle value; with an even count, the mean of the two middle ones."""
    s = sorted(xs)
    h = len(s) // 2
    return s[h] if len(s) % 2 else (s[h - 1] + s[h]) / 2


def paired_ratio(ns: list[list[int]], base_first: list[bool]) -> float:
    """The arm's two runs over plain MaxScore's two, summed over every query;
    a query run base, arm, arm, base when the base led, else arm, base, base, arm."""
    arm = base = 0
    for four, led in zip(ns, base_first, strict=True):
        if led:
            base += four[0] + four[3]
            arm += four[1] + four[2]
        else:
            arm += four[0] + four[3]
            base += four[1] + four[2]
    return arm / base


def arm_values(run: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Per arm: ratios overall and on the slowest 1%, the paired ratio, the
    4-thread queries a second and p99 (medians over passes), mismatches."""
    a_run, a_raw = run["arms"], raw["arms"]
    n = len(raw["qid"])
    per_query = {
        arm: [median(list(q)) for q in zip(*passes, strict=True)]
        for arm, passes in a_raw["one_thread"].items()
    }
    base = per_query[BASE]
    slowest = sorted(range(n), key=lambda i: (-base[i], i))[: n // 100]

    def ratio(arm: str, ix: list[int] | range) -> float:
        return sum(per_query[arm][i] for i in ix) / sum(base[i] for i in ix)

    out: dict[str, Any] = {}
    for arm in a_run["order"]:
        one, many = a_run["one_thread"][arm]["passes"], a_run["all_cores"][arm]["passes"]
        v: dict[str, Any] = {
            "ratio": ratio(arm, range(n)),
            "tail_ratio": ratio(arm, slowest),
            "one_thread_qps": median([p["qps"] for p in one]),
            "loaded_qps": median([p["qps"] for p in many]),
            "loaded_p99_ms": median([p["summary"]["p99_ms"] for p in many]),
            "one_thread_p99_ms": median([p["summary"]["p99_ms"] for p in one]),
            "mismatches": sum(p["mismatches"] for p in one + many),
        }
        if arm in a_run["paired"]:
            pr = a_raw["paired"][arm]
            v["paired_ratio"] = paired_ratio(pr["ns"], pr["base_first"])
            v["mismatches"] += a_run["paired"][arm]["mismatches"]
        out[arm] = v
    return {"queries": n, "slowest": len(slowest), "arms": out, "_slowest_ix": slowest}


def same_work(raw: dict[str, Any], arm: str) -> bool:
    w = raw["arms"]["work"]
    return all(w[arm][c] == w[BASE][c] for c in w[BASE])


def tail_work(raw: dict[str, Any], slowest: list[int]) -> dict[str, Any]:
    """Mean work counters over the slowest 1% and over every query, per arm
    that does different work (plain MaxScore and block-max MaxScore)."""
    w = raw["arms"]["work"]
    out = {}
    for arm in (BASE, BMM):
        if arm not in w:
            continue
        rec = {}
        for c in TAIL_COUNTERS:
            col = w[arm].get(c)
            if col is None:
                continue
            rec[c] = {
                "slowest_mean": sum(col[i] for i in slowest) / len(slowest),
                "all_mean": sum(col) / len(col),
            }
        out[arm] = rec
    return out


def ns_per_step(raw: dict[str, Any], slowest: list[int]) -> dict[str, Any]:
    """Each arm's per-query time over plain MaxScore's steps, on the slowest
    1% and on the other queries: what one candidate costs there."""
    n = len(raw["qid"])
    steps = raw["arms"]["work"][BASE]["steps"]
    tail = set(slowest)
    rest = [i for i in range(n) if i not in tail]
    out = {}
    for arm, passes in raw["arms"]["one_thread"].items():
        pq = [median(list(q)) for q in zip(*passes, strict=True)]
        out[arm] = {
            "slowest": sum(pq[i] for i in slowest) / sum(steps[i] for i in slowest),
            "rest": sum(pq[i] for i in rest) / sum(steps[i] for i in rest),
        }
    return out


def docs_per_plain_step(run: dict[str, Any], raw: dict[str, Any], slowest: list[int]) -> dict:
    """The index's documents over plain MaxScore's mean steps, on the slowest
    1% and on the other queries: how far apart its candidates would sit if
    they were spread evenly. Arithmetic, not a measured spacing."""
    steps = raw["arms"]["work"][BASE]["steps"]
    tail = set(slowest)
    rest = [steps[i] for i in range(len(steps)) if i not in tail]
    docs = run["index"]["docs"]
    return {
        "slowest": docs / (sum(steps[i] for i in slowest) / len(slowest)),
        "rest": docs / (sum(rest) / len(rest)),
    }


def deciles(raw: dict[str, Any]) -> dict[str, list[float]]:
    """Each other arm's ratio in each tenth of the queries by plain MaxScore's time."""
    a = raw["arms"]["one_thread"]
    pq = {arm: [median(list(q)) for q in zip(*p, strict=True)] for arm, p in a.items()}
    base = pq[BASE]
    n = len(base)
    order = sorted(range(n), key=lambda i: (base[i], i))
    out = {}
    for arm in pq:
        if arm == BASE:
            continue
        row = []
        for d in range(10):
            ix = order[d * n // 10 : (d + 1) * n // 10]
            row.append(sum(pq[arm][i] for i in ix) / sum(base[i] for i in ix))
        out[arm] = row
    return out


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
        elif cid == "nt_same_work":
            rec["value"] = same_work(raw, NT)
            rec["held"] = rec["value"]
        elif cid == "nt_loaded":
            rec["value"] = arms[NT]["loaded_qps"]
            rec["against"] = arms[BASE]["loaded_qps"]
            rec["held"] = rec["value"] >= rec["against"]
        elif cid == "no_switch_meets_p99":
            rec["value"] = {a: v["loaded_p99_ms"] for a, v in arms.items()}
            rec["held"] = min(rec["value"].values()) >= P99_LINE_MS
        else:
            arm, key, op, threshold = CLAIMS[cid]
            if isinstance(threshold, tuple):
                other, offset = threshold
                bound = arms[arm][other] + offset
            else:
                bound = threshold
            rec["value"] = arms[arm][key]
            rec["bound"] = bound
            rec["held"] = OPS[op](rec["value"], bound)
        claims.append(rec)
    return claims


def arms_outcome(
    prediction: dict[str, Any], run: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    """The computed part of results/marco_v2_arms_outcome.json."""
    vals = arm_values(run, raw)
    slowest = vals.pop("_slowest_ix")
    claims = score(prediction, run, raw, vals)
    sound = [a for a, v in vals["arms"].items() if v["mismatches"] == 0]
    return {
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "values": vals,
        "deciles": deciles(raw),
        "ns_per_plain_step": ns_per_step(raw, slowest),
        "docs_per_plain_step": docs_per_plain_step(run, raw, slowest),
        "tail_work": tail_work(raw, slowest),
        "baseline_for_next": min(sound, key=lambda a: vals["arms"][a]["tail_ratio"]),
        "cpu": run["machine"]["cpu"],
        "lscpu": {
            k: run["machine"]["lscpu"][k]
            for k in ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "L3 cache")
        },
        "extension_build": run["machine"]["extension_build"],
    }


def load_run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    run = json.loads((RESULTS / "marco_v2_arms.json").read_text())
    with gzip.open(RESULTS / "marco_v2_arms_raw.json.gz") as f:
        raw = json.loads(f.read())
    pred = json.loads((RESULTS / "marco_v2_arms_prediction.json").read_text())
    return pred, run, raw


def main(argv: list[str] | None = None) -> None:
    if argv if argv is not None else sys.argv[1:]:
        raise SystemExit("usage: marco_v2_arms")
    pred, run, raw = load_run()
    path = RESULTS / "marco_v2_arms_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {**arms_outcome(pred, run, raw), **{k: old[k] for k in PROSE if k in old}}
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}")


if __name__ == "__main__":
    main()
