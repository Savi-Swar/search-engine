"""Where block-max WAND wins and loses against exhaustive BM25, on one BEIR dataset.

    uv run python -m search_engine.bench.wand_profile scifact --out wand_profile_scifact

Same index as ``wand_equality`` (``title + " " + text``, k1 = 0.9, b = 0.4, exact
lengths). Up to ``--max-queries`` judged test queries (a seeded sample) run one
at a time on one thread through each configuration of a fixed grid:

* exhaustive at k = 10, 100, 1000;
* block-max at block size 128 (the default) and k = 10, 100, 1000;
* block-max at block sizes 32, 64, 256, 512 and k = 10, 1000;
* MaxScore (list bounds from 128-posting blocks) at k = 10, 100, 1000.

Each configuration records, per query, the wall time and exact work counters
(``EvalStats`` in ``inverted_index.rs``: documents and postings scored, pivot
steps, cursor sorts, block-bound checks and skips, seeks and the postings they
passed). Counters are machine-independent; times are not, so the grid runs in
``--rounds`` interleaved rounds and the file keeps every round, and speedups
are within-process ratios on the same runner. Every block-max top-k is checked
against exhaustive at the same k (same documents, bit-identical scores).

Built to run as a GitHub Actions matrix (``.github/workflows/wand-profile.yml``).
"""

from __future__ import annotations

import argparse
import random
import statistics
import time

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import machine, save

KS = (10, 100, 1000)
DEFAULT_BLOCK = 128
OTHER_BLOCKS = (32, 64, 256, 512)
# Query-length buckets by the number of query terms that have a posting list.
BUCKETS = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 10**9))
COUNTERS = (
    "terms",
    "postings_total",
    "scored",
    "postings_scored",
    "steps",
    "pivot_scan",
    "sorts",
    "sort_len",
    "block_checks",
    "block_skips",
    "seeks",
    "postings_skipped",
    "heap_pushes",
)


MAXSCORE = "maxscore"


def grid() -> list[tuple[int | str | None, int]]:
    """(block size, None for exhaustive or "maxscore"; k), grouped so block
    sizes change rarely."""
    configs: list[tuple[int | str | None, int]] = [(None, k) for k in KS]
    configs += [(MAXSCORE, k) for k in KS]
    configs += [(DEFAULT_BLOCK, k) for k in KS]
    for b in OTHER_BLOCKS:
        configs += [(b, 10), (b, 1000)]
    return configs


def label(block: int | str | None, k: int) -> str:
    if block is None:
        return f"exhaustive k={k}"
    if block == MAXSCORE:
        return f"maxscore k={k}"
    return f"block-max b={block} k={k}"


def bucket_of(terms: int) -> str:
    for lo, hi in BUCKETS:
        if lo <= terms <= hi:
            return f"{lo}+" if hi >= 10**9 else f"{lo}-{hi}"
    return "0"


def summarize(runs: dict, n_rounds: int) -> list[dict]:
    """Per configuration: counter totals, times per round, ratios to exhaustive."""
    out = []
    for (block, k), r in runs.items():
        exh = runs[(None, k)]
        tot = {c: sum(q[c] for q in r["work"]) for c in COUNTERS}
        ex_tot = {c: sum(q[c] for q in exh["work"]) for c in COUNTERS}
        round_s = [sum(ns) / 1e9 for ns in r["ns"]]
        ex_round_s = [sum(ns) / 1e9 for ns in exh["ns"]]
        speedups = [e / b if b else None for e, b in zip(ex_round_s, round_s, strict=True)]
        med_ns = [statistics.median(col) for col in zip(*r["ns"], strict=True)]
        ex_med_ns = [statistics.median(col) for col in zip(*exh["ns"], strict=True)]
        ratios = [e / b for e, b in zip(ex_med_ns, med_ns, strict=True) if b]
        row = {
            "config": label(block, k),
            "evaluator": "exhaustive"
            if block is None
            else (MAXSCORE if block == MAXSCORE else "block_max"),
            "block_size": DEFAULT_BLOCK if block == MAXSCORE else block,
            "k": k,
            "queries": len(r["work"]),
            "mismatches": r.get("mismatches", 0),
            "seconds_per_round": round_s,
            "speedup_per_round": speedups,
            "speedup_median": statistics.median(s for s in speedups if s is not None),
            "per_query_speedup_median": statistics.median(ratios) if ratios else None,
            "queries_faster": sum(x > 1 for x in ratios),
            "totals": tot,
            "scored_fraction": tot["scored"] / ex_tot["scored"] if ex_tot["scored"] else None,
            "postings_scored_fraction": (
                tot["postings_scored"] / ex_tot["postings_scored"]
                if ex_tot["postings_scored"]
                else None
            ),
            "ns_per_step": statistics.median(round_s) * 1e9 / tot["steps"]
            if tot["steps"]
            else None,
            "steps_per_scored": tot["steps"] / tot["scored"] if tot["scored"] else None,
            "sort_len_per_step": tot["sort_len"] / tot["steps"] if tot["steps"] else None,
            "block_skip_rate": tot["block_skips"] / tot["steps"] if tot["steps"] else None,
        }
        by: dict[str, dict] = {}
        for i, w in enumerate(r["work"]):
            b = by.setdefault(
                bucket_of(w["terms"]), {"queries": 0, "ns": 0, "ex_ns": 0, "scored": 0, "ex": 0}
            )
            b["queries"] += 1
            b["ns"] += med_ns[i]
            b["ex_ns"] += ex_med_ns[i]
            b["scored"] += w["scored"]
            b["ex"] += exh["work"][i]["scored"]
        row["by_query_terms"] = {
            name: {
                "queries": b["queries"],
                "speedup": b["ex_ns"] / b["ns"] if b["ns"] else None,
                "scored_fraction": b["scored"] / b["ex"] if b["ex"] else None,
            }
            for name, b in sorted(by.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+")))
        }
        out.append(row)
    return out


def run(name: str, max_queries: int, rounds: int, seed: int) -> dict:
    info = machine()
    d = download(name)
    queries, _ = judged_queries(d, split_for(name))
    qids = sorted(queries)
    if len(qids) > max_queries:
        qids = sorted(random.Random(seed).sample(qids, max_queries))
    texts = [queries[q] for q in qids]
    t0 = time.perf_counter()
    ix = InvertedIndex(k1=0.9, b=0.4)
    docs = 0
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
        docs += 1
    ix.build()
    build_s = time.perf_counter() - t0
    runs: dict = {}
    configs = grid()
    for rnd in range(rounds):
        for block, k in configs:
            ix.maxscore = block == MAXSCORE
            ix.block_max = block is not None and block != MAXSCORE
            size = DEFAULT_BLOCK if block in (None, MAXSCORE) else block
            if ix.block_size != size:
                ix.block_size = size
            rows = ix.profile_batch(texts, k=k)
            r = runs.setdefault((block, k), {"ns": [], "work": None})
            r["ns"].append([ns for _, ns, _ in rows])
            work = [w for _, _, w in rows]
            if r["work"] is None:
                r["work"] = work
                r["top"] = [top for top, _, _ in rows]
            elif work != r["work"]:
                raise SystemExit(f"{label(block, k)}: counters differ between rounds")
            print(
                f"{name} round {rnd} {label(block, k)}: {sum(r['ns'][-1]) / 1e9:.2f} s", flush=True
            )
    for (block, k), r in runs.items():
        if block is not None:
            want = runs[(None, k)]["top"]
            r["mismatches"] = sum(a != b for a, b in zip(r["top"], want, strict=True))
    ix.block_max, ix.maxscore = False, True  # back to the defaults
    ix.block_size = DEFAULT_BLOCK
    summary = summarize(runs, rounds)
    for row in summary:
        if row["evaluator"] != "exhaustive":
            print(
                f"{name} {row['config']}: speedup {row['speedup_median']:.2f}x, "
                f"scored {row['scored_fraction']:.3f}, skip rate {row['block_skip_rate']:.2f}, "
                f"mismatches {row['mismatches']}"
            )
    return {
        "dataset": name,
        "machine": info,
        "docs": docs,
        "queries": len(texts),
        "queries_available": len(queries),
        "query_sample_seed": seed,
        "rounds": rounds,
        "build_s": build_s,
        "params": {"k1": 0.9, "b": 0.4, "lucene_norms": False},
        "note": "single thread, one query at a time; times are relative within this run "
        "(shared CI runner), counters are exact",
        "configs": summary,
        "mismatches": sum(r["mismatches"] for r in summary),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    payload = run(args.dataset, args.max_queries, args.rounds, args.seed)
    print(f"wrote {save(args.out or f'wand_profile_{args.dataset}', payload)}")
    raise SystemExit(1 if payload["mismatches"] else 0)


if __name__ == "__main__":
    main()
