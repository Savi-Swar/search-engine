"""Two rounds served: ``se-coordinator`` with and without ``SE_COORD_LEAD``.

    cargo build --release -p shard -p coordinator -p loadgen
    uv run python -m search_engine.bench.lead_served nq --shards 4 8 \\
        --server-cpus 0-2 --client-cpus 3 --out lead_served_nq

``bench/shard_lead.py`` measured in process that searching shard 0 first and
starting every other shard from its k-th score (``Bm25Params::floor``) cuts the
CPU of a split query, and lengthens its critical path by a second round. This
measures the same two rounds across real processes: ``se-shard`` shards (which
take ``floor=``) behind one ``se-coordinator`` on one runtime thread, in two
arms:

- ``one``: ``SE_COORD_LEAD=0``, every shard at once (the one-trip path);
- ``two``: ``SE_COORD_LEAD=1``, shard 0 first, then the rest floored.

Per layout the blocks run ``ORDER`` (one, two, two, one, two, one, one, two),
each with fresh shards and a fresh coordinator. Every block gets an untimed
pass over every query, a top-k check against one process over the whole
corpus, and a check of its first ``--check`` queries against a coordinator of
the other arm over the same shards (hits and scores digit for digit; that
coordinator is stopped before the timed rows). Rows are ``shard_rs``'s:
closed loop per client count, the coordinator's CPU and path counts from its
``/health``, and the server side's CPU, so shard CPU per query is the server
side's CPU less the coordinator's over the queries the coordinator handled.

Single machine, multi-process: shards, the coordinator and the generator share
the machine's vCPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path

import httpx

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.coord_ab import persist, warm
from search_engine.bench.coord_rs import binary as coordinator_binary
from search_engine.bench.coord_rs import program
from search_engine.bench.coord_workers import coordinators_row
from search_engine.bench.shard_rs import binary as shard_binary
from search_engine.bench.shard_rs import shard_values, start_shard
from search_engine.bench.util import machine
from search_engine.bench.xproc_scale import DATA, Procs, build_indexes, check, wait_healthy

ARMS = {"one": "0", "two": "1"}
ORDER = ("one", "two", "two", "one", "two", "one", "one", "two")
PROSE = ("reading", "against_my_expectations", "decisions", "limits", "runs")
RATIOS = ("qps", "p50", "p99", "shard_cpu_ms_per_query", "coordinator_cpu_ms_per_query")


def start_coordinator(sp: Procs, shards: list[str], arm: str) -> str:
    env = {
        "SE_SHARDS": ";".join(shards),
        "SE_COORD_ONE_TRIP": "1",
        "SE_COORD_THREADS": "1",
        "SE_COORD_LEAD": ARMS[arm],
    }
    return sp.start("se-coordinator", env, command=[str(coordinator_binary())])


def compare(a: str, b: str, queries: list[str], k: int) -> dict:
    """``queries`` through coordinators ``a`` and ``b``: how many answer with
    other hits or scores (the raw JSON's doc ids and score text), or not 200."""
    differ = unanswered = 0
    with httpx.Client(timeout=60) as c:
        for q in queries:
            ra, rb = (c.get(f"{u}/search", params={"q": q, "k": k}) for u in (a, b))
            if ra.status_code != 200 or rb.status_code != 200:
                unanswered += 1
                continue
            ha, hb = (json.loads(r.text)["hits"] for r in (ra, rb))
            differ += [(h["doc_id"], h["score"]) for h in ha] != [
                (h["doc_id"], h["score"]) for h in hb
            ]
    return {"queries": len(queries), "differ": differ, "not_answered_200": unanswered}


def health(url: str) -> dict:
    return httpx.get(f"{url}/health", timeout=30).json()


def block(
    arm: str,
    order: int,
    indexes: list[Path],
    ref: str,
    queries: list[str],
    args: argparse.Namespace,
) -> dict:
    other = "two" if arm == "one" else "one"
    with Procs(args.server_cpus) as sp:
        shards = [start_shard(sp, "rust", p, args.shard_threads) for p in indexes]
        ready = max(wait_healthy(u) for u in shards)
        coord = start_coordinator(sp, shards, arm)
        wait_healthy(coord)
        pid = sp.procs[coord].pid
        out: dict = {"arm": arm, "order": order, "shards_ready_s": ready}
        out["programs"] = [program(sp.procs[u].pid) for u in shards]
        out["coordinator_program"] = program(pid)
        out["lead"] = health(coord)["lead"]
        out["warm"] = [warm(coord, queries, args.k)]
        out["check"] = [check(ref, coord, queries[: args.check], args.k)]
        with Procs(args.server_cpus) as op:
            o = start_coordinator(op, shards, other)
            wait_healthy(o)
            out["other_lead"] = health(o)["lead"]
            out["against_other"] = compare(coord, o, queries[: args.check], args.k)
        rows = []
        for c in args.concurrency:
            r = coordinators_row([coord], [pid], queries, args, sp, c)
            lat = r["external_latency_ms"]
            print(
                f"  {arm} #{order} c={c}: {r['qps']:.0f} qps, "
                f"p50 {lat['p50'] if lat else float('nan'):.2f} ms, "
                f"p99 {lat['p99'] if lat else float('nan'):.1f} ms, errors {r['errors']}, "
                f"server vCPUs {r['server_cpu_cores']}, paths {r['paths_each']}",
                flush=True,
            )
            rows.append(r)
        out["rows"] = rows
        return out


def summary(payload: dict) -> list[dict]:
    """Per layout and client count: each arm's median over its blocks of every
    row value (``shard_rs.shard_values``), two over one for ``RATIOS``, and per
    arm the spread of its blocks' q/s (largest over smallest, less one)."""
    out = []
    for lay in payload["layouts"]:
        for c in payload["closed_loop"]["clients"]:
            row: dict = {"shards": lay["shards"], "clients": c}
            for arm in ARMS:
                vals = [
                    shard_values(next(r for r in b["rows"] if r["concurrency"] == c))
                    for b in lay["blocks"]
                    if b["arm"] == arm
                ]
                row[arm] = {
                    k: None
                    if not vals or any(v[k] is None for v in vals)
                    else statistics.median(v[k] for v in vals)
                    for k in (vals[0] if vals else {})
                }
                qps = [v["qps"] for v in vals]
                row[arm]["blocks"] = len(vals)
                row[arm]["qps_spread"] = max(qps) / min(qps) - 1 if qps and min(qps) else None
            one, two = row["one"], row["two"]
            row["two_over_one"] = {
                k: None if one.get(k) in (None, 0) or two.get(k) is None else two[k] / one[k]
                for k in RATIOS
            }
            out.append(row)
    return out


# The prediction's claims (results/lead_served_nq_prediction.json), as
# (id, what, comparison, bound): see ``score``.
CLAIMS = (
    ("exact", "blocks' answers off one process (up to ties) or not 200", "eq", 0),
    ("arms_agree", "check queries where the two arms' hits or scores differ", "eq", 0),
    ("paths_pure", "timed rows' two-phase, stale and statistics-fetch queries", "eq", 0),
    ("lead_pure", "timed rows whose two-round count is not their arm's", "eq", 0),
    ("programs", "blocks with a shard or coordinator off its program", "eq", 0),
    ("cpu_4", "4 shards, 8 clients: two over one shard CPU per query", "le", 0.93),
    ("cpu_8", "8 shards, 8 clients: two over one shard CPU per query", "le", 0.92),
    ("qps_4", "4 shards, 8 clients: two over one q/s", "ge", 1.05),
    ("qps_8", "8 shards, 8 clients: two over one q/s", "ge", 1.05),
    (
        "qps_4_resolved",
        "4 shards, 8 clients: two over one q/s less 1, less the larger arm's block spread",
        "ge",
        0,
    ),
    ("p50_4_low", "4 shards, 1 client: two over one p50", "ge", 1.05),
    ("p50_4_high", "4 shards, 1 client: two over one p50", "le", 1.80),
    ("p50_8_high", "8 shards, 1 client: two over one p50", "le", 1.50),
    ("p99_4_high", "4 shards, 1 client: two over one p99", "le", 1.80),
)


def claim_values(run: dict) -> dict[str, float]:
    """The value each claim compares with its bound."""
    s = {(r["shards"], r["clients"]): r for r in run["summary"]}
    bad = differ = impure = mixed = wrong = 0
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for c in b["check"]:
                bad += c["queries"] - c["same_up_to_ties"] + c["not_answered_200"]
            bad += sum(w["not_200"] for w in b["warm"])
            differ += b["against_other"]["differ"] + b["against_other"]["not_answered_200"]
            for r in b["rows"]:
                impure += r["paths"]["two_phase"] + r["paths"]["stale"]
                impure += r["paths"]["stats_fetches"]
                led = sum(p.get("lead", 0) for p in r["paths_each"])
                mixed += led != (r["paths"]["one_trip"] if b["arm"] == "two" else 0)
            wrong += b["lead"] != (b["arm"] == "two") or b["other_lead"] == b["lead"]
            wrong += any(not (p or "").lower().startswith("se-shard") for p in b["programs"])
            wrong += not (b["coordinator_program"] or "").lower().startswith("se-coord")
    ratio = {(n, c): s[(n, c)]["two_over_one"] for n in (4, 8) for c in (1, 8)}
    return {
        "exact": bad,
        "arms_agree": differ,
        "paths_pure": impure,
        "lead_pure": mixed,
        "programs": wrong,
        "cpu_4": ratio[(4, 8)]["shard_cpu_ms_per_query"],
        "cpu_8": ratio[(8, 8)]["shard_cpu_ms_per_query"],
        "qps_4": ratio[(4, 8)]["qps"],
        "qps_8": ratio[(8, 8)]["qps"],
        "qps_4_resolved": ratio[(4, 8)]["qps"] - 1 - max(s[(4, 8)][a]["qps_spread"] for a in ARMS),
        "p50_4_low": ratio[(4, 1)]["p50"],
        "p50_4_high": ratio[(4, 1)]["p50"],
        "p50_8_high": ratio[(8, 1)]["p50"],
        "p99_4_high": ratio[(4, 1)]["p99"],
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
    """Score ``<results>/<name>.json`` into ``<results>/<name>_outcome.json``
    (``results/`` by default), keeping any prose keys already there."""
    from search_engine.bench.util import RESULTS_DIR

    res = results or RESULTS_DIR
    run = json.loads((res / f"{name}.json").read_text())
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(run)
    out = {
        "run": f"results/{name}.json",
        "prediction": f"results/{name}_prediction.json",
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "claims": claims,
        "summary": run["summary"],
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "lead_served_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", type=int, default=500)
    ap.add_argument("--shard-threads", type=int, default=3, help="SE_SHARD_THREADS of se-shard")
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default lead_served_<dataset>)")
    ap.add_argument("--gen-threads", type=int, default=1)
    ap.add_argument("--server-cpus", help="taskset list for every server process, e.g. 0-2")
    ap.add_argument("--client-cpus", help="taskset list for the generator (and this driver)")
    args = ap.parse_args()
    args.generator = "rust"
    shard, coordinator = shard_binary(), coordinator_binary()
    if args.client_cpus:
        os.sched_setaffinity(0, set(range(os.cpu_count() or 1)) & loadgen.cpu_set(args.client_cpus))

    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"lead_served_{args.dataset}"
    builds = build_indexes(docs, sorted(set(args.shards)), work)
    del docs
    out_name = args.out or f"lead_served_{args.dataset}"
    layouts: list[dict] = []

    def rel(p: Path) -> str:
        return str(p.relative_to(loadgen.REPO)) if p.is_relative_to(loadgen.REPO) else str(p)

    def payload() -> dict:
        p = {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "single machine, multi-process: every shard, the coordinator and the "
            "load generator share this machine's vCPUs",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": {
                "one": "SE_COORD_LEAD=0: every shard at once",
                "two": "SE_COORD_LEAD=1: shard 0 first, then the rest with floor= its k-th score",
            },
            "shards_run": f"se-shard, SE_LEXICAL_INDEX, SE_SHARD_THREADS={args.shard_threads}",
            "coordinator": "one se-coordinator, SE_COORD_ONE_TRIP=1, SE_COORD_THREADS=1",
            "shard_binary": rel(shard),
            "coordinator_binary": rel(coordinator),
            "order": list(ORDER),
            "check": args.check,
            "closed_loop": {
                "clients": args.concurrency,
                "seconds": args.seconds,
                "warmup_s": args.warmup,
            },
            "generator": args.generator,
            "generator_threads": args.gen_threads,
            "server_cpus": args.server_cpus,
            "client_cpus": args.client_cpus,
            "builds": builds,
            "layouts": layouts,
        }
        p["summary"] = summary(p)
        return p

    with Procs(args.server_cpus) as ref_procs:
        ref = ref_procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(work / "whole.idx")}
        )
        wait_healthy(ref)
        for s in args.shards:
            indexes = [work / f"s{s}_{j}.idx" for j in range(s)]
            lay: dict = {"shards": s, "blocks": []}
            layouts.append(lay)
            for order, arm in enumerate(ORDER):
                lay["blocks"].append(block(arm, order, indexes, ref, queries, args))
                persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
