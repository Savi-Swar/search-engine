"""Two rounds: one shard first, its k-th score the other shards' floor.

    uv run python -m search_engine.bench.shard_lead nq --out shard_lead_nq

``bench/shard_floor.py`` found that the 4-shard NQ layout's excess MaxScore
steps are each shard's threshold warming up from nothing. With the layout's
own k-th score as every shard's floor (``oracle``, not deployable), 4 shards
took fewer steps than one index; with the shards searched one after another
(``seq``, each from the k-th score of the hits before it) 0.75 of the excess
went, at the cost of S rounds. The floor a coordinator could compute up front
from per-term scores (``term``) removed 0.10.

This measures the two-round protocol between them, ``lead``: shard 0
searches with no floor, then every other shard at once from shard 0's k-th
score, which is at most the collection's (shard 0's k hits are real documents
scored with the summed statistics), so the merged top k is unchanged. Arms
(``ARMS``): ``indep``, ``lead``, ``seq``, ``oracle`` and ``indep2`` (A/A), run
by ``shard_floor``'s harness: exact steps in an untimed pass, then CPU in
blocks with every query run once untimed and then every arm in a rotated
palindrome, every arm's merged top k checked against ``indep``'s.

Rounds cost latency, which a single-threaded process cannot time, so each run
also records the CPU on its critical path (``shard_floor.critical_ns``): the
largest shard's CPU for one round, shard 0's plus the largest other shard's
for ``lead``, every shard's for ``seq``. It leaves out the network round trip
a second round adds; that comes with the served A/B.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.shard_floor import layout, persist, query_order
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import DATA, build_indexes

ARMS = ("indep", "lead", "seq", "oracle", "indep2")
FLOORED = ("lead", "seq", "oracle")
PROSE = ("reading", "against_my_expectations", "limits", "next", "runs")


def ratios(run: dict) -> dict:
    """Per layout: each floored arm's steps against ``indep`` and against one
    index, the share of the split's excess steps it removes, and (timed
    layouts) the median over blocks of its CPU and critical-path CPU against
    ``indep``'s, with the A/A arm's largest distance from one for each."""
    lays = {lay["shards"]: lay for lay in run["layouts"]}
    one = lays[1]["steps_per_query"]["indep"]
    out: dict = {}
    for s, lay in lays.items():
        st = lay["steps_per_query"]
        r: dict = {
            "steps_over_indep": {a: st[a] / st["indep"] for a in FLOORED},
            "steps_over_one_shard": {a: st[a] / one for a in st},
        }
        if s > 1:
            r["excess_removed"] = {a: (st["indep"] - st[a]) / (st["indep"] - one) for a in FLOORED}
        if lay["blocks"]:
            for key, name in (("over_indep", "cpu"), ("critical_over_indep", "critical")):
                oi = [b[key] for b in lay["blocks"]]
                r[f"{name}_over_indep"] = {a: statistics.median(o[a] for o in oi) for a in ARMS}
                r[f"{name}_over_indep_blocks"] = {a: [o[a] for o in oi] for a in ARMS}
                r[f"{name}_aa_noise"] = max(abs(o["indep2"] - 1) for o in oi)
            r["steps_off"] = sum(b["steps_off"] for b in lay["blocks"])
        out[str(s)] = r
    return out


# shard_floor's NQ run: the same harness, evaluator and statistics, so the
# arms both runs have must repeat its step counts exactly
FLOOR_RUN = "shard_floor_nq.json"

# (id, what, op, bound), frozen in results/shard_lead_nq_prediction.json
CLAIMS: list[tuple[str, str, str, float]] = [
    (
        "exact",
        "top-k mismatches: every floored arm against indep, 4 and 8 shards against the whole index",
        "eq",
        0,
    ),
    ("steps_repeat", "timed runs whose steps differ from the exact pass", "eq", 0),
    (
        "repeat_floor",
        "indep, seq and oracle steps per query at 1, 4 and 8 shards: "
        "summed distance from shard_floor_nq's",
        "eq",
        0,
    ),
    (
        "lead_excess_4",
        "two rounds remove at least 40% of the 4-shard split's excess steps",
        "ge",
        0.40,
    ),
    (
        "lead_excess_8",
        "two rounds remove at least 30% of the 8-shard split's excess steps",
        "ge",
        0.30,
    ),
    ("lead_cpu_4", "the lead arm's CPU per query at 4 shards, over indep's", "le", 0.93),
    (
        "lead_critical_4_low",
        "the second round costs latency: lead's critical-path CPU "
        "at 4 shards at least 1.3 times indep's",
        "ge",
        1.30,
    ),
    ("lead_critical_4_high", "but less than twice indep's", "le", 2.00),
    ("lead_critical_8_high", "and less than twice indep's at 8 shards", "le", 2.00),
    (
        "cpu_aa",
        "A/A on total CPU: the largest distance from 1 over the 4- and 8-shard blocks",
        "le",
        0.02,
    ),
    ("critical_aa", "A/A on critical-path CPU, the same", "le", 0.03),
]


def claim_values(run: dict, floor_run: dict | None = None) -> dict[str, float]:
    if floor_run is None:
        floor_run = json.loads((loadgen.REPO / "results" / FLOOR_RUN).read_text())
    r = ratios(run)
    lays = {lay["shards"]: lay for lay in run["layouts"]}
    fl = {lay["shards"]: lay["steps_per_query"] for lay in floor_run["layouts"]}
    return {
        "exact": sum(sum(lay["mismatches"].values()) for lay in lays.values()),
        "steps_repeat": sum(x.get("steps_off", 0) for x in r.values()),
        "repeat_floor": sum(
            abs(lays[s]["steps_per_query"][a] - fl[s][a])
            for s in (1, 4, 8)
            for a in ("indep", "seq", "oracle")
        ),
        "lead_excess_4": r["4"]["excess_removed"]["lead"],
        "lead_excess_8": r["8"]["excess_removed"]["lead"],
        "lead_cpu_4": r["4"]["cpu_over_indep"]["lead"],
        "lead_critical_4_low": r["4"]["critical_over_indep"]["lead"],
        "lead_critical_4_high": r["4"]["critical_over_indep"]["lead"],
        "lead_critical_8_high": r["8"]["critical_over_indep"]["lead"],
        "cpu_aa": max(r[s]["cpu_aa_noise"] for s in ("4", "8")),
        "critical_aa": max(r[s]["critical_aa_noise"] for s in ("4", "8")),
    }


def score(run: dict) -> list[dict]:
    values = claim_values(run)
    out = []
    for cid, what, op, bound in CLAIMS:
        v = values[cid]
        held = {"eq": v == bound, "ge": v >= bound, "le": v <= bound}[op]
        out.append({"id": cid, "what": what, "value": v, "op": op, "bound": bound, "held": held})
    return out


def outcome(name: str, results: Path | None = None) -> dict:
    """Score ``results/NAME.json`` into ``NAME_outcome.json``, keeping the
    prose keys of an outcome already there."""
    results = results or loadgen.REPO / "results"
    run = json.loads((results / f"{name}.json").read_text())
    path = results / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(run)
    o: dict = {
        "run": f"results/{name}.json",
        "prediction": f"results/{name}_prediction.json",
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "claims": claims,
        "ratios": ratios(run),
    }
    for key in PROSE:
        if key in old:
            o[key] = old[key]
    path.write_text(json.dumps(o, indent=2) + "\n")
    return o


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "shard_lead_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--timed", type=int, nargs="+", default=[4, 8], help="layouts timed")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default shard_lead_<dataset>)")
    args = ap.parse_args()
    if 1 not in args.shards:
        raise SystemExit("--shards must include 1: the split is measured against it")
    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"shard_lead_{args.dataset}"
    builds = build_indexes(docs, sorted({s for s in args.shards if s > 1}), work)
    del docs
    out_name = args.out or f"shard_lead_{args.dataset}"
    layouts: list[dict] = []

    def payload() -> dict:
        return {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "build": os.environ.get("SE_BUILD_NOTE", "unknown"),
            "scope": "in process, one thread, one query at a time; every shard scored "
            "with the layout's summed statistics; critical path = CPU of the slowest "
            "shard per round, summed over rounds (no network)",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": list(ARMS),
            "query_order": [query_order(i, ARMS) for i in range(len(ARMS))],
            "blocks_per_timed_layout": args.blocks,
            "builds": builds,
            "layouts": layouts,
        }

    whole_top = None
    for s in sorted(args.shards):
        names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
        blocks = args.blocks if s in args.timed else 0
        lay, top = layout(
            [work / f"{n}.idx" for n in names], queries, args.k, blocks, whole_top, ARMS
        )
        if s == 1:
            whole_top = top
        layouts.append(lay)
        persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
