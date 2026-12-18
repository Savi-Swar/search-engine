"""Cross-shard pruning: each shard's MaxScore threshold starts from a floor.

    uv run python -m search_engine.bench.shard_floor nq --out shard_floor_nq

``bench/shard_place.py`` found the 4-shard NQ layout doing 1.31 times the
MaxScore steps of one index, and costing about that much more CPU per query
with no two shard searches at once: each quarter of the index starts its k-th
score at nothing and raises it on its own quarter's documents, so it scores
documents the whole index would have passed over. A shard that knew a lower
bound on the collection's k-th score could start there
(``Bm25Params::floor``, ``profile_batch(..., floors=)``); while the floor is at
most the true k-th score the merged top k is unchanged.

Per layout the shards are searched in this process, one thread, one query at a
time, every shard with the layout's summed statistics (what a coordinator
sends), under these arms (``ARMS``):

- ``indep``: no floor, today's shards;
- ``term``: the term floor. For each query term, every shard's best ``k``
  scores for that term alone (``term_top_scores``), pooled over the shards;
  the k-th largest of them is at most the k-th full score, since every
  document's full score is at least any one term's part; the floor is the
  highest over the terms. A deployment would cache these per term and index
  generation, as the coordinator caches document frequencies, so their cost is
  recorded apart (``term_cache``) and not in the query's CPU;
- ``seq``: the shards searched in order, each starting from the k-th largest
  score of the hits the shards before it returned (two rounds on a cluster);
- ``oracle``: the layout's own k-th score, the most any floor can save;
- ``indep2``: ``indep`` again, the A/A arm: its ratio to ``indep`` is the
  timing's own noise in that block.

Steps (``EvalStats.steps``) are exact counts, the same on any machine, taken
in one untimed pass per layout. CPU is timed in blocks: in a block every
query runs once untimed (its first run reads its lists cold) and then every
arm, rotated by the query's number and then reversed (``query_order``), so
every arm takes every position equally often; each run sums its shards'
thread CPU; per block each arm's CPU per query is
divided by ``indep``'s. Each timed run's steps must equal the untimed pass's,
and every arm's merged top k (score bits and global document numbers) must
equal ``indep``'s, and at more than one shard ``indep``'s scores must equal the
whole index's.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import struct
import time
from pathlib import Path

from search_engine.beir import download, iter_corpus, load_queries
from search_engine.bench import loadgen
from search_engine.bench.shard_prof import summed_stats
from search_engine.bench.util import machine, save
from search_engine.bench.xproc_scale import DATA, build_indexes

ARMS = ("indep", "term", "seq", "oracle", "indep2")
FLOORED = ("term", "seq", "oracle")
PROSE = ("reading", "against_my_expectations", "limits", "next", "runs")
NONE = float("-inf")


def as_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def query_order(i: int, arms: tuple[str, ...] = ARMS) -> list[str]:
    """Query i's runs: the arms rotated by i, forward then back. Every arm
    takes every position equally often over each run of ``len(arms)``
    queries, so a cost that depends on the position (the first run after
    another query, the last before the next) falls on all arms alike."""
    r = i % len(arms)
    rot = list(arms[r:] + arms[:r])
    return rot + rot[::-1]


def kth(scores: list[float], k: int) -> float:
    """The k-th largest score, or no floor when there are fewer than k."""
    if len(scores) < k:
        return NONE
    return sorted(scores, reverse=True)[k - 1]


def term_floor(per_shard: list[list[tuple[str, float, list[float]]]], k: int) -> float:
    """The highest over the query's terms of the k-th largest one-term score
    pooled over the shards (``term_top_scores`` of each shard)."""
    pooled: dict[str, list[float]] = {}
    for rows in per_shard:
        for t, _count, scores in rows:
            pooled.setdefault(t, []).extend(scores)
    return max((kth(s, k) for s in pooled.values()), default=NONE)


def merged(hits: list[tuple[int, list[tuple[int, int]]]], shards: int, k: int) -> list:
    """The layout's top k from each shard's (shard, [(internal doc, score
    bits)]): global document number = internal * shards + shard (round-robin
    split), highest score first, ties by global number."""
    pool = [(as_f32(b), d * shards + j) for j, top in hits for d, b in top]
    pool.sort(key=lambda x: (-x[0], x[1]))
    return [(struct.unpack("<I", struct.pack("<f", s))[0], g) for s, g in pool[:k]]


def critical_ns(arm: str, cpu: list[int]) -> int:
    """The CPU on a query's critical path when each round's shards run at
    once: ``seq`` runs every shard in turn, ``lead`` shard 0 and then the
    rest together, every other arm all shards together."""
    if arm == "seq":
        return sum(cpu)
    if arm == "lead":
        return cpu[0] + max(cpu[1:], default=0)
    return max(cpu)


def search(ixs, q: str, k: int, stats, arm: str, floors: dict[str, float]) -> dict:
    """One query on every shard of a layout under ``arm``: steps, scored
    documents and thread CPU summed over the shards, each shard's CPU, and the
    merged top k. ``seq``: each shard from the k-th score of the hits before
    it; ``lead``: shard 0 without a floor, every other shard from shard 0's
    k-th score (two rounds)."""
    s = len(ixs)
    hits: list[tuple[int, list[tuple[int, int]]]] = []
    steps = scored = 0
    cpu: list[int] = []
    for j, ix in enumerate(ixs):
        if arm == "seq":
            f = kth([as_f32(b) for _, top in hits for _, b in top], k)
        elif arm == "lead":
            f = kth([as_f32(b) for _, b in hits[0][1]], k) if j else NONE
        else:
            f = floors.get(arm, NONE)
        ((top, _, w),) = ix.profile_batch([q], k, cpu=True, stats=stats, floors=[f])
        hits.append((j, top))
        steps, scored = steps + w["steps"], scored + w["scored"]
        cpu.append(w["cpu_ns"])
    return {
        "steps": steps,
        "scored": scored,
        "cpu_ns": sum(cpu),
        "cpu_by_shard": cpu,
        "top": merged(hits, s, k),
    }


def floors_for(
    ixs, queries: list[str], k: int, stats, term: bool = True
) -> tuple[list[dict], dict | None]:
    """Per query the ``term`` floor (unless ``term`` is false) and the
    ``oracle`` one, the layout's own k-th score without a floor, and what the
    term floors cost to compute."""
    out = []
    t0, terms = time.thread_time_ns(), set()
    for q in queries:
        if not term:
            out.append({})
            continue
        per = [ix.term_top_scores(q, k, stats=stats) for ix in ixs]
        terms.update(t for t, _, _ in per[0])
        out.append({"term": term_floor(per, k)})
    cache = (
        None
        if not term
        else {
            "cpu_s": (time.thread_time_ns() - t0) / 1e9,
            "distinct_terms": len(terms),
            "note": "every query's terms on every shard, computed per query here; a "
            "deployment computes each term once per index generation",
        }
    )
    for q, f in zip(queries, out, strict=True):
        top = search(ixs, q, k, stats, "indep", {})["top"]
        f["oracle"] = as_f32(top[k - 1][0]) if len(top) >= k else NONE
    return out, cache


def exact_pass(
    ixs,
    queries: list[str],
    k: int,
    stats,
    floors: list[dict],
    whole: list | None,
    arms: tuple[str, ...] = ARMS,
):
    """Untimed: per arm (all but the A/A arm, last) the steps and scored
    documents of every query, and the mismatches of the merged top k against
    ``indep`` (and of ``indep``'s scores against the whole index's)."""
    per: dict[str, dict] = {}
    tops: dict[str, list] = {}
    for arm in arms[:-1]:
        rows = [search(ixs, q, k, stats, arm, f) for q, f in zip(queries, floors, strict=True)]
        per[arm] = {"steps": [r["steps"] for r in rows], "scored": [r["scored"] for r in rows]}
        tops[arm] = [r["top"] for r in rows]
    mism = {
        a: sum(x != y for x, y in zip(tops[a], tops["indep"], strict=True))
        for a in arms[:-1]
        if a != "indep"
    }
    if whole is not None:
        mism["whole"] = sum(
            [b for b, _ in x] != [b for b, _ in y]
            for x, y in zip(tops["indep"], whole, strict=True)
        )
    return per, mism, tops["indep"]


def timed_block(
    ixs,
    queries: list[str],
    k: int,
    stats,
    floors: list[dict],
    steps: dict,
    arms: tuple[str, ...] = ARMS,
) -> dict:
    """Every query through every arm in ``query_order``: CPU ms per query per
    arm (mean of its two runs), the CPU on its critical path
    (``critical_ns``), and the runs whose steps differ from the exact pass's."""
    cpu = {a: 0 for a in arms}
    crit = {a: 0 for a in arms}
    off = 0
    for i, (q, f) in enumerate(zip(queries, floors, strict=True)):
        # untimed: the query's first run reads its lists cold, which would
        # land on whichever arm came first
        search(ixs, q, k, stats, "indep", f)
        for arm in query_order(i, arms):
            r = search(ixs, q, k, stats, arm, f)
            cpu[arm] += r["cpu_ns"]
            crit[arm] += critical_ns(arm, r["cpu_by_shard"])
            ref = steps["indep" if arm == "indep2" else arm]["steps"][i]
            off += r["steps"] != ref
    n = 2 * len(queries)
    ms = {a: cpu[a] / n / 1e6 for a in arms}
    cms = {a: crit[a] / n / 1e6 for a in arms}
    return {
        "cpu_ms_per_query": ms,
        "over_indep": {a: ms[a] / ms["indep"] for a in arms},
        "critical_ms_per_query": cms,
        "critical_over_indep": {a: cms[a] / cms["indep"] for a in arms},
        "steps_off": off,
    }


def layout(
    paths: list[Path],
    queries: list[str],
    k: int,
    blocks: int,
    whole: list | None,
    arms: tuple[str, ...] = ARMS,
):
    from search_engine._core import InvertedIndex

    stats = summed_stats(paths, queries)
    ixs = [InvertedIndex.load(str(p)) for p in paths]
    floors, cache = floors_for(ixs, queries, k, stats, term="term" in arms)
    per, mism, top = exact_pass(ixs, queries, k, stats, floors, whole, arms)
    out: dict = {
        "shards": len(paths),
        "term_cache": cache,
        "floor_known": {
            a: sum(f[a] > NONE for f in floors) for a in ("term", "oracle") if a in floors[0]
        },
        "steps_per_query": {a: statistics.fmean(per[a]["steps"]) for a in per},
        "scored_per_query": {a: statistics.fmean(per[a]["scored"]) for a in per},
        "steps_by_query": {a: per[a]["steps"] for a in per},
        "mismatches": mism,
        "blocks": [],
    }
    print(f"{len(paths)} shard(s): steps {out['steps_per_query']} mism {mism}", flush=True)
    for b in range(blocks):
        out["blocks"].append(timed_block(ixs, queries, k, stats, floors, per, arms))
        print(f"  block {b}: {out['blocks'][-1]}", flush=True)
    ixs.clear()
    return out, top


def ratios(run: dict) -> dict:
    """Steps and CPU of each arm against ``indep`` per layout, the split's
    steps against one index, and the share of the split's excess steps each
    arm removes."""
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
            oi = [b["over_indep"] for b in lay["blocks"]]
            r["cpu_over_indep"] = {a: statistics.median(o[a] for o in oi) for a in ARMS}
            r["cpu_over_indep_blocks"] = {a: [o[a] for o in oi] for a in ARMS}
            r["aa_noise"] = max(abs(o["indep2"] - 1) for o in oi)
            r["steps_off"] = sum(b["steps_off"] for b in lay["blocks"])
        out[str(s)] = r
    return out


# shard_place_nq.json's in-process steps per query (by query; NQ, k = 10),
# the same evaluator and statistics as this run's indep arm
SHARD_PLACE_STEPS = {1: 81151.57126303592, 4: 106304.91251448436}

# (id, what, op, bound), frozen in results/shard_floor_nq_prediction.json
CLAIMS: list[tuple[str, str, str, float]] = [
    (
        "exact",
        "top-k mismatches: every floored arm against indep, 4 and 8 shards against the whole index",
        "eq",
        0,
    ),
    ("steps_repeat", "timed runs whose steps differ from the exact pass", "eq", 0),
    (
        "indep_1",
        "indep steps per query at 1 shard repeat shard_place's",
        "eq",
        SHARD_PLACE_STEPS[1],
    ),
    (
        "indep_4",
        "indep steps per query at 4 shards repeat shard_place's",
        "eq",
        SHARD_PLACE_STEPS[4],
    ),
    (
        "term_excess_4",
        "the term floor removes at least a quarter of the 4-shard split's excess steps",
        "ge",
        0.25,
    ),
    (
        "term_8_vs_4",
        "the term floor saves a larger share of steps at 8 shards than "
        "at 4 (term/indep at 8 minus at 4)",
        "le",
        0.0,
    ),
    ("seq_excess_4", "sequential shards remove at least 60% of the excess", "ge", 0.60),
    (
        "oracle_excess_4",
        "the oracle floor removes at least 1.2 times the excess (4 shards below 1 unfloored shard)",
        "ge",
        1.20,
    ),
    (
        "oracle_split",
        "with the oracle floor, 4 shards take no more steps than 1 shard with it",
        "le",
        1.0,
    ),
    ("oracle_steps_1", "the oracle floor saves at least 8% of one index's steps", "le", 0.92),
    ("term_cpu_4", "the term floor's CPU per query at 4 shards, over indep's", "le", 0.97),
    ("oracle_cpu_4", "the oracle floor's CPU per query at 4 shards, over indep's", "le", 0.85),
    (
        "cpu_tracks_steps",
        "at 4 shards each floored arm's CPU ratio is within 0.10 of its steps ratio (largest gap)",
        "le",
        0.10,
    ),
    (
        "aa_noise_4",
        "A/A: indep2 over indep, the larger distance from 1 over the 4-shard blocks",
        "le",
        0.02,
    ),
]


def claim_values(run: dict) -> dict[str, float]:
    r = ratios(run)
    lays = {lay["shards"]: lay for lay in run["layouts"]}
    st = {s: lay["steps_per_query"] for s, lay in lays.items()}
    four = r["4"]
    return {
        "exact": sum(sum(lay["mismatches"].values()) for lay in lays.values()),
        "steps_repeat": sum(x.get("steps_off", 0) for x in r.values()),
        "indep_1": st[1]["indep"],
        "indep_4": st[4]["indep"],
        "term_excess_4": four["excess_removed"]["term"],
        "term_8_vs_4": r["8"]["steps_over_indep"]["term"] - four["steps_over_indep"]["term"],
        "seq_excess_4": four["excess_removed"]["seq"],
        "oracle_excess_4": four["excess_removed"]["oracle"],
        "oracle_split": st[4]["oracle"] / st[1]["oracle"],
        "oracle_steps_1": r["1"]["steps_over_indep"]["oracle"],
        "term_cpu_4": four["cpu_over_indep"]["term"],
        "oracle_cpu_4": four["cpu_over_indep"]["oracle"],
        "cpu_tracks_steps": max(
            abs(four["cpu_over_indep"][a] - four["steps_over_indep"][a]) for a in FLOORED
        ),
        "aa_noise_4": four["aa_noise"],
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


def persist(name: str, payload: dict) -> Path:
    """Save, and copy to ``SE_KEEP_DIR`` (or ``OUT``) when set: after every
    block, so a run that dies later still leaves its rows."""
    path = save(name, payload)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(keep) / path.name)
    print(f"saved {path}", flush=True)
    return path


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "shard_floor_nq", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="nq")
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--timed", type=int, nargs="+", default=[1, 4], help="layouts timed")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, help="first N documents only (a smoke run)")
    ap.add_argument("--max-queries", type=int, help="first N queries only (a smoke run)")
    ap.add_argument("--work-dir", type=Path, default=DATA)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", help="results name (default shard_floor_<dataset>)")
    args = ap.parse_args()
    if 1 not in args.shards:
        raise SystemExit("--shards must include 1: the split is measured against it")
    d = download(args.dataset)
    docs = list(iter_corpus(d))[: args.limit]
    queries = list(load_queries(d).values())[: args.max_queries]
    work = args.work_dir / f"shard_floor_{args.dataset}"
    builds = build_indexes(docs, sorted({s for s in args.shards if s > 1}), work)
    del docs
    out_name = args.out or f"shard_floor_{args.dataset}"
    layouts: list[dict] = []

    def payload() -> dict:
        return {
            "machine": machine(),
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "build": os.environ.get("SE_BUILD_NOTE", "unknown"),
            "scope": "in process, one thread, one query at a time; every shard scored "
            "with the layout's summed statistics",
            "dataset": args.dataset,
            "documents": builds["whole"]["docs"],
            "queries": len(queries),
            "k": args.k,
            "split": "round-robin by document number (i mod S)",
            "arms": list(ARMS),
            "query_order": [query_order(i) for i in range(len(ARMS))],
            "blocks_per_timed_layout": args.blocks,
            "builds": builds,
            "layouts": layouts,
        }

    whole_top = None
    for s in sorted(args.shards):
        names = ["whole"] if s == 1 else [f"s{s}_{j}" for j in range(s)]
        blocks = args.blocks if s in args.timed else 0
        lay, top = layout([work / f"{n}.idx" for n in names], queries, args.k, blocks, whole_top)
        if s == 1:
            whole_top = top
        layouts.append(lay)
        persist(out_name, payload())
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {persist(out_name, payload())}")


if __name__ == "__main__":
    main()
