"""Plain MaxScore against block-max MaxScore and block-max WAND, on one BEIR dataset.

    uv run python -m search_engine.bench.evaluator_ab nq --out evaluator_ab_nq

Same index as ``wand_profile`` (``title + " " + text``, k1 = 0.9, b = 0.4,
exact lengths, 128-posting blocks). Up to ``--max-queries`` judged test queries
(a seeded sample) run one at a time on one thread (``profile_batch``: the Rust
evaluation alone, timed inside Rust) through three arms at every k:

* ``maxscore``: MaxScore as published (the default evaluator);
* ``block_maxscore``: MaxScore that first checks the essential lists' current
  block bounds and skips the whole range when they cannot beat the k-th score;
* ``block_max``: block-max WAND.

``--arms`` replaces that list (the first must be ``maxscore``); the two
MaxScore evaluators take ``+pfN`` (prefetch the length of the document each
essential list offers N postings ahead) and ``+nt`` (a per-document norm
table), as in ``maxscore+nt+pf8``.

Every top-k is checked against exhaustive scoring at the same k (same
documents, bit-identical scores) before any ratio is reported. Rounds run the
arms in rotating order (every rotation, then every rotation reversed: for
three arms, all six orders), so each arm runs in every position equally
often; a ratio is reported per round and by which arm ran first.

The queries are split once, by a seeded shuffle, into a tuning part
(``--tune-fraction``) and a held-out part. Block-max MaxScore has no tunable
beyond the block size, which stays at the index default; the split is there so
that any later tuning is picked on the tuning part and scored on the held-out
part, and the claims are scored on the held-out part.

The summary JSON and the raw per-round, per-query times (gzipped) are saved
after every phase and copied to ``SE_KEEP_DIR`` or ``OUT`` (the folder an
offload runner uploads), failed runs included.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import statistics
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import RESULTS_DIR, machine, save
from search_engine.bench.wand_profile import COUNTERS, bucket_of

ARMS = ("maxscore", "block_maxscore", "block_max")
BASE = "maxscore"
EXTRA_COUNTERS = ("range_skips", "doc_skips", "ranges", "shares")


def _is_number(x: str) -> bool:
    try:
        return float(x) >= 0 and x.replace(".", "", 1).isdigit()
    except ValueError:
        return False


def parse_arm(arm: str) -> dict:
    """``exhaustive``, ``maxscore``, ``block_maxscore`` or ``block_max``, with
    optional ``+pfN`` (prefetch N postings ahead) and ``+nt`` (norm table) on
    the two MaxScore evaluators: ``maxscore+nt+pf8``; ``+fp`` (fused pivot),
    ``+tN`` (high tiers of 1/N, N >= 2), ``+rN`` (a long query as N doc-id
    ranges at once, N >= 2; ``+rNp`` cuts them by postings) and ``+lX`` (with
    ``+rN``: split only queries holding at least X postings a document) on
    plain MaxScore only, ``+rN`` not with ``+tN``."""
    base, *mods = arm.split("+")
    if base not in ("exhaustive", *ARMS):
        raise ValueError(f"unknown evaluator in arm {arm!r}")
    out = {
        "base": base,
        "prefetch": 0,
        "norm_table": False,
        "fused_pivot": False,
        "tiers": 0,
        "ranges": 0,
        "range_mass": False,
        "range_min": 0.0,
    }
    has_min = False
    for m in mods:
        if m == "nt":
            out["norm_table"] = True
        elif m == "fp":
            if base != "maxscore":
                raise ValueError(f"{arm!r}: +fp applies to plain MaxScore only")
            out["fused_pivot"] = True
        elif m.startswith("t") and m[1:].isdigit() and int(m[1:]) >= 2:
            if base != "maxscore":
                raise ValueError(f"{arm!r}: +tN applies to plain MaxScore only")
            out["tiers"] = int(m[1:])
        elif m.startswith("r") and (n := m[1:].rstrip("p")).isdigit() and 2 <= int(n) < 256:
            if base != "maxscore":
                raise ValueError(f"{arm!r}: +rN applies to plain MaxScore only")
            out["ranges"] = int(n)
            out["range_mass"] = m.endswith("p")
        elif m.startswith("l") and _is_number(m[1:]):
            out["range_min"] = float(m[1:])
            has_min = True
        elif m.startswith("pf") and m[2:].isdigit() and 0 < int(m[2:]) < 256:
            out["prefetch"] = int(m[2:])
        else:
            raise ValueError(f"unknown modifier {m!r} in arm {arm!r}")
    if out["ranges"] and out["tiers"]:
        raise ValueError(f"{arm!r}: +rN and +tN do not combine")
    if has_min and not out["ranges"]:
        raise ValueError(f"{arm!r}: +lX needs +rN")
    if mods and base not in ("maxscore", "block_maxscore"):
        raise ValueError(f"{arm!r}: modifiers apply to the MaxScore evaluators only")
    return out


def set_arm(ix: InvertedIndex, arm: str) -> None:
    a = parse_arm(arm)
    ix.maxscore = a["base"] in ("maxscore", "block_maxscore")
    ix.block_maxscore = a["base"] == "block_maxscore"
    ix.block_max = a["base"] == "block_max"
    ix.prefetch = a["prefetch"]
    ix.norm_table = a["norm_table"]
    ix.fused_pivot = a["fused_pivot"]
    ix.tiers = a["tiers"]
    ix.ranges = a["ranges"]
    ix.range_mass = a["range_mass"]
    ix.range_min = a["range_min"]


def split_queries(qids: list[str], seed: int, tune_fraction: float) -> dict[str, str]:
    """qid -> "tune" or "held_out", by a seeded shuffle of the sorted ids."""
    order = sorted(qids)
    random.Random(seed).shuffle(order)
    n_tune = round(len(order) * tune_fraction)
    return {q: ("tune" if i < n_tune else "held_out") for i, q in enumerate(order)}


def norm_table_cost(ix: InvertedIndex, arms: tuple[str, ...], query: str, k: int) -> dict | None:
    """What the norm table costs, measured at its first use: its size, and its
    build time as one query's time with the table cold minus the same query
    again with it built. None when no arm uses the table."""
    arm = next((a for a in arms if parse_arm(a)["norm_table"]), None)
    if arm is None:
        return None
    before = ix.norm_table_bytes
    set_arm(ix, arm)
    cold = ix.profile_batch([query], k=k)[0][1]
    warm = ix.profile_batch([query], k=k)[0][1]
    set_arm(ix, BASE)
    return {
        "bytes": ix.norm_table_bytes,
        "bytes_per_doc": ix.norm_table_bytes / ix.num_docs,
        "bytes_before_first_use": before,
        "build_ms": (cold - warm) / 1e6,
        "first_query_ms": cold / 1e6,
        "same_query_again_ms": warm / 1e6,
        "index_heap_bytes": ix.heap_bytes,
    }


def tier_cost(ix: InvertedIndex, arm: str, query: str, k: int) -> dict:
    """What an arm's high tiers (``+tN``) cost, measured at their first use:
    their bytes (a copy of the postings they hold, 8 bytes each), the terms
    split and postings held, and the build time as one query's time with the
    tiers unbuilt minus the same query again with them built. The tiers stay
    cached for the arm's later passes."""
    if not parse_arm(arm)["tiers"]:
        raise ValueError(f"{arm!r} has no tiers")
    before = ix.tier_table_bytes
    set_arm(ix, arm)
    t0 = time.perf_counter()
    cold = ix.profile_batch([query], k=k)[0][1]
    wall = time.perf_counter() - t0
    warm = ix.profile_batch([query], k=k)[0][1]
    set_arm(ix, BASE)
    split, held = ix.tier_table_stats
    return {
        "arm": arm,
        "bytes": ix.tier_table_bytes,
        "bytes_before_first_use": before,
        "terms_split": split,
        "postings_held": held,
        "postings_held_share": held / ix.num_postings,
        "bytes_over_index_file": None,
        "build_ms": (cold - warm) / 1e6,
        "first_query_ms": cold / 1e6,
        "first_query_wall_ms": wall * 1e3,
        "same_query_again_ms": warm / 1e6,
    }


def round_orders(rounds: int, arms: tuple[str, ...] = ARMS) -> list[tuple[str, ...]]:
    """Every rotation of the arms, then every rotation of them reversed (for
    three arms, all six orders): over ``2 * len(arms)`` rounds each arm runs in
    every position twice, and each ordered pair of arms appears both ways."""
    n = len(arms)
    rev = arms[::-1]
    orders = [arms[i:] + arms[:i] for i in range(n)] + [rev[i:] + rev[:i] for i in range(n)]
    return [orders[r % len(orders)] for r in range(rounds)]


def keep(name: str, payload: dict, raw: dict | None = None) -> Path:
    """Save the summary (and the raw times, gzipped) and copy both to
    ``SE_KEEP_DIR`` or ``OUT`` when set."""
    path = save(name, payload)
    paths = [path]
    if raw is not None:
        rp = RESULTS_DIR / f"{name}_raw.json.gz"
        with gzip.open(rp, "wt") as f:
            json.dump(raw, f)
        paths.append(rp)
    dest = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if dest:
        Path(dest).mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, Path(dest) / p.name)
    print(f"saved {path} (phase {payload.get('phase')}){f', kept in {dest}' if dest else ''}")
    return path


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson's r in plain float arithmetic (the same bits on every Python
    version, unlike ``statistics.correlation``); None when either is constant."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / (sxx * syy) ** 0.5


def round_dependence(raw: dict, arm: str, k: int, part: str = "held_out") -> dict:
    """From a run's raw per-query times: how steady plain MaxScore and ``arm``
    were across rounds, and whether the arm's ratio followed plain MaxScore's
    round time (a correlation near -1 means the ratio measured how much plain
    MaxScore was slowed in a round, not a constant gain)."""
    idx = [i for i, p in enumerate(raw["parts"]) if p == part]
    plain, new = raw["ns"][f"{BASE} k={k}"], raw["ns"][f"{arm} k={k}"]
    plain_s = [sum(ns[i] for i in idx) / 1e9 for ns in plain]
    arm_s = [sum(ns[i] for i in idx) / 1e9 for ns in new]
    ratio = [a / b for a, b in zip(arm_s, plain_s, strict=True)]
    fastest = sorted(range(len(plain_s)), key=plain_s.__getitem__)[:3]
    return {
        "plain_seconds_per_round": plain_s,
        "arm_seconds_per_round": arm_s,
        "plain_spread": max(plain_s) / min(plain_s),
        "arm_spread": max(arm_s) / min(arm_s),
        "ratio_per_round": ratio,
        "ratio_min": min(ratio),
        "ratio_max": max(ratio),
        "ratio_in_plains_three_fastest_rounds": [ratio[j] for j in fastest],
        "correlation_of_plain_seconds_and_ratio": pearson(plain_s, ratio),
        "ratio_of_query_minimums": sum(min(ns[i] for ns in new) for i in idx)
        / sum(min(ns[i] for ns in plain) for i in idx),
    }


def total_mismatches(runs: dict, paired: list[dict]) -> int:
    """Every result that differed from exhaustive scoring: in the rounds, and
    in the interleaved passes (which compare on their first pass only; the
    later passes repeat the same deterministic searches for timing)."""
    return sum(sum(r["mismatch"]) for r in runs.values()) + sum(p["mismatches"] for p in paired)


def run_summary(result: dict, raw: dict, arm: str) -> dict:
    """One run's numbers for ``arm`` on the held-out queries, by timing design:
    ``rounds`` (the arms take turns over all queries) from the raw times, and
    ``paired`` (the arms alternate inside each query) from the run's own
    summary. A design the run did not use is left out."""
    lscpu = result["machine"].get("lscpu", {})
    out: dict = {
        "cpu": result["machine"]["cpu"],
        "l2_cache": lscpu.get("L2 cache"),
        "l3_cache": lscpu.get("L3 cache"),
        "mismatches": result["mismatches"],
    }
    for k in result["ks"]:
        row: dict = {}
        if f"{arm} k={k}" in raw.get("ns", {}):
            rd = round_dependence(raw, arm, k)
            n = raw["parts"].count("held_out")
            row["rounds"] = {
                "ratio_median": statistics.median(rd["ratio_per_round"]),
                "ratio_min": rd["ratio_min"],
                "ratio_max": rd["ratio_max"],
                "ratio_of_query_minimums": rd["ratio_of_query_minimums"],
                "plain_spread": rd["plain_spread"],
                "arm_spread": rd["arm_spread"],
                "correlation_of_plain_seconds_and_ratio": rd[
                    "correlation_of_plain_seconds_and_ratio"
                ],
                "plain_ms_per_query": statistics.fmean(rd["plain_seconds_per_round"]) * 1e3 / n,
                "arm_ms_per_query": statistics.fmean(rd["arm_seconds_per_round"]) * 1e3 / n,
            }
        for pr in result.get("paired", []):
            if pr["arm"] == arm and pr["k"] == k:
                h = pr["held_out"]
                base1, base2 = h["base_first_touch_ms_per_query"], h["base_repeat_ms_per_query"]
                row["paired"] = {
                    "ratio_first_touch": h["ratio_first_touch"],
                    "ratio_repeat": h["ratio_repeat"],
                    "ratio_all_four": h["ratio_total"],
                    "ratio_first_touch_by_block_min": min(h["ratio_first_touch_by_block"]),
                    "ratio_first_touch_by_block_max": max(h["ratio_first_touch_by_block"]),
                    "ratio_by_first_arm": h["ratio_by_first_arm"],
                    "plain_first_touch_ms_per_query": base1,
                    "plain_repeat_ms_per_query": base2,
                    "arm_first_touch_ms_per_query": base1 * h["ratio_first_touch"],
                    "arm_repeat_ms_per_query": base2 * h["ratio_repeat"],
                    "ratio_first_touch_by_query_terms": {
                        b: v["ratio_first_touch"] for b, v in h["by_query_terms"].items()
                    },
                }
        out[f"k{k}"] = row
    return out


def paired_times(
    ix: InvertedIndex, texts: list[str], k: int, arm: str, passes: int, ref_top: list
) -> dict:
    """Time ``arm`` against plain MaxScore inside each query: base, arm, arm,
    base back to back (arm, base, base, arm for every other query, and the
    two swap on every pass), so anything that drifts on the machine hits both
    arms of a pair alike. Returns, per pass and query, the four times in the
    order they ran, whether the base led, and the mismatches against
    ``ref_top``.

    Running one query four times in a row warms the cache for the later runs:
    the second run of each arm finds its postings, and the per-document
    lengths or norms it reads, already loaded. A change that removes cache
    misses therefore shows in the first two runs (each arm's first touch) and
    much less in the last two; ``paired_summary`` reports them apart."""
    out: dict = {"ns": [], "base_first": [], "mismatches": 0}
    for p in range(passes):
        ns_pass, first = [], []
        for j, q in enumerate(texts):
            base_leads = (j + p) % 2 == 0
            seq = (BASE, arm, arm, BASE) if base_leads else (arm, BASE, BASE, arm)
            four = []
            for a in seq:
                set_arm(ix, a)
                top, ns, _ = ix.profile_batch([q], k=k)[0]
                four.append(ns)
                if top != ref_top[j]:
                    out["mismatches"] += 1
            ns_pass.append(four)
            first.append(base_leads)
        out["ns"].append(ns_pass)
        out["base_first"].append(first)
    set_arm(ix, BASE)
    return out


def paired_summary(pt: dict, labels: list[str], terms: list[int], blocks: int = 8) -> dict:
    """Per query part: the paired ratio (arm time over plain MaxScore's, each
    query timed in interleaved pairs): over all four runs, over each arm's
    first touch only (the first two runs) and over the repeats (the last
    two); per query; by which arm led; by consecutive blocks of the run
    (drift over time); and by query length."""
    n = len(labels)
    base, arm = [0] * n, [0] * n  # all four runs
    base1, arm1, base2, arm2 = [0] * n, [0] * n, [0] * n, [0] * n  # first touch, repeat
    led = {True: [[0, 0] for _ in range(n)], False: [[0, 0] for _ in range(n)]}
    for ns_pass, first in zip(pt["ns"], pt["base_first"], strict=True):
        for i, (four, lead) in enumerate(zip(ns_pass, first, strict=True)):
            # base, arm, arm, base when the base led; arm, base, base, arm otherwise
            b_first, a_first, a_rep, b_rep = four if lead else (four[1], four[0], four[3], four[2])
            base[i] += b_first + b_rep
            arm[i] += a_first + a_rep
            base1[i] += b_first
            arm1[i] += a_first
            base2[i] += b_rep
            arm2[i] += a_rep
            led[lead][i][0] += a_first + a_rep
            led[lead][i][1] += b_first + b_rep

    def total(a: list[int], b: list[int], idx: list[int]) -> float:
        return sum(a[i] for i in idx) / sum(b[i] for i in idx)

    out = {}
    for part in ("all", "tune", "held_out"):
        idx = [i for i in range(n) if part == "all" or labels[i] == part]
        if not idx:
            continue
        per_query = sorted(arm[i] / base[i] for i in idx)
        size = -(-len(idx) // blocks)
        chunks = [idx[c : c + size] for c in range(0, len(idx), size)]
        by: dict[str, list[int]] = {}
        for i in idx:
            b = by.setdefault(bucket_of(terms[i]), [0, 0, 0, 0, 0])
            b[0] += 1
            b[1] += arm[i]
            b[2] += base[i]
            b[3] += arm1[i]
            b[4] += base1[i]
        by_first = {}
        for name, lead in (("base_first", True), ("arm_first", False)):
            a = sum(led[lead][i][0] for i in idx)
            b = sum(led[lead][i][1] for i in idx)
            if b:
                by_first[name] = a / b
        out[part] = {
            "queries": len(idx),
            "passes": len(pt["ns"]),
            "ratio_total": total(arm, base, idx),
            "ratio_first_touch": total(arm1, base1, idx),
            "ratio_repeat": total(arm2, base2, idx),
            "ratio_per_query_median": statistics.median(per_query),
            "ratio_per_query_p25": _pct(per_query, 0.25),
            "ratio_per_query_p75": _pct(per_query, 0.75),
            "queries_faster_than_maxscore": sum(r < 1 for r in per_query),
            "ratio_by_first_arm": by_first,
            "ratio_by_block": [total(arm, base, c) for c in chunks],
            "ratio_first_touch_by_block": [total(arm1, base1, c) for c in chunks],
            "base_first_touch_ms_per_query": sum(base1[i] for i in idx)
            / len(idx)
            / len(pt["ns"])
            / 1e6,
            "base_repeat_ms_per_query": sum(base2[i] for i in idx) / len(idx) / len(pt["ns"]) / 1e6,
            "by_query_terms": {
                name: {
                    "queries": q,
                    "ratio_to_maxscore": a / b,
                    "ratio_first_touch": a1 / b1,
                }
                for name, (q, a, b, a1, b1) in sorted(
                    by.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+"))
                )
            },
        }
    return out


def summarize(
    runs: dict,
    ref_work: dict,
    labels: list[str],
    orders: list[tuple[str, ...]],
    ks: list[int],
    arms: tuple[str, ...] = ARMS,
) -> list[dict]:
    """Per arm, k and query part (all, tune, held_out): times, exact counters
    and ratios to plain MaxScore, per round and pooled."""
    parts = {
        "all": list(range(len(labels))),
        "tune": [i for i, s in enumerate(labels) if s == "tune"],
        "held_out": [i for i, s in enumerate(labels) if s == "held_out"],
    }
    out = []
    for k in ks:
        base = runs[(BASE, k)]
        for arm in arms:
            r = runs[(arm, k)]
            for part, idx in parts.items():
                if not idx:
                    continue
                n = len(idx)
                round_s = [sum(ns[i] for i in idx) / 1e9 for ns in r["ns"]]
                base_s = [sum(ns[i] for i in idx) / 1e9 for ns in base["ns"]]
                cpu_s = [sum(c[i] for i in idx) / 1e9 for c in r.get("cpu", [])]
                base_cpu = [sum(c[i] for i in idx) / 1e9 for c in base.get("cpu", [])]
                cpu_ratio = [a / b for a, b in zip(cpu_s, base_cpu, strict=True) if b]
                ratio = [a / b for a, b in zip(round_s, base_s, strict=True)]
                med_ns = [statistics.median(ns[i] for ns in r["ns"]) for i in idx]
                base_med = [statistics.median(ns[i] for ns in base["ns"]) for i in idx]
                work = [r["work"][i] for i in idx]
                tot = {c: sum(w.get(c, 0) for w in work) for c in COUNTERS + EXTRA_COUNTERS}
                ex_scored = sum(ref_work[k][i]["scored"] for i in idx)
                by_first: dict[str, list[float]] = {}
                for o, x in zip(orders, ratio, strict=True):
                    by_first.setdefault(o[0], []).append(x)
                by: dict[str, dict] = {}
                for j, i in enumerate(idx):
                    b = by.setdefault(bucket_of(r["work"][i]["terms"]), {"q": 0, "ns": 0, "bns": 0})
                    b["q"] += 1
                    b["ns"] += med_ns[j]
                    b["bns"] += base_med[j]
                out.append(
                    {
                        "arm": arm,
                        "k": k,
                        "part": part,
                        "queries": n,
                        "mismatches": sum(r["mismatch"][i] for i in idx),
                        "seconds_per_round": round_s,
                        "mean_ms": statistics.median(round_s) * 1e3 / n,
                        "p50_ms": _pct(med_ns, 0.50) / 1e6,
                        "p99_ms": _pct(med_ns, 0.99) / 1e6,
                        "ratio_to_maxscore_per_round": ratio,
                        "ratio_to_maxscore_median": statistics.median(ratio),
                        # CPU time of every thread a query ran on (Rust's
                        # thread clocks), against plain MaxScore's, per round
                        "cpu_ms_per_query": statistics.median(cpu_s) * 1e3 / n if cpu_s else None,
                        "cpu_ratio_to_maxscore_per_round": cpu_ratio,
                        "cpu_ratio_to_maxscore_median": statistics.median(cpu_ratio)
                        if cpu_ratio
                        else None,
                        "ratio_to_maxscore_max": max(ratio),
                        # Each query's fastest round, summed, over plain
                        # MaxScore's: what the ratio would be if every query
                        # had run in its quietest round. Far from the median
                        # when one arm's rounds were disturbed and the
                        # other's were not.
                        "ratio_of_query_minimums": sum(min(ns[i] for ns in r["ns"]) for i in idx)
                        / sum(min(ns[i] for ns in base["ns"]) for i in idx),
                        "ratio_to_maxscore_by_first_arm": {
                            a: statistics.median(v) for a, v in sorted(by_first.items())
                        },
                        "queries_faster_than_maxscore": sum(
                            a < b for a, b in zip(med_ns, base_med, strict=True)
                        ),
                        "per_query": {c: tot[c] / n for c in tot},
                        "scored_fraction_of_exhaustive": tot["scored"] / ex_scored
                        if ex_scored
                        else None,
                        "by_query_terms": {
                            name: {
                                "queries": b["q"],
                                "ratio_to_maxscore": b["ns"] / b["bns"] if b["bns"] else None,
                            }
                            for name, b in sorted(
                                by.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+"))
                            )
                        },
                    }
                )
    return out


def run(args: argparse.Namespace) -> int:
    name, out = args.dataset, args.out or f"evaluator_ab_{args.dataset}"
    payload: dict = {
        "dataset": name,
        "machine": machine(),
        "phase": "started",
        "params": {"k1": 0.9, "b": 0.4, "lucene_norms": False, "block_size": 128},
        "ks": args.k,
        "rounds": args.rounds,
        "query_sample_seed": args.seed,
        "tune_fraction": args.tune_fraction,
        "note": "one thread, one query at a time, the Rust evaluation timed inside Rust; "
        "ratios are within this run, counters are exact",
    }
    keep(out, payload)
    d = download(name)
    queries, _ = judged_queries(d, split_for(name))
    qids = sorted(queries)
    if len(qids) > args.max_queries:
        qids = sorted(random.Random(args.seed).sample(qids, args.max_queries))
    part_of = split_queries(qids, args.seed + 1, args.tune_fraction)
    labels = [part_of[q] for q in qids]
    texts = [queries[q] for q in qids]
    t0 = time.perf_counter()
    ix = InvertedIndex(k1=0.9, b=0.4)
    docs = 0
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
        docs += 1
    ix.build()
    if args.packed:
        ix.pack()
    payload.update(
        phase="built",
        is_packed=ix.is_packed,
        docs=docs,
        queries=len(texts),
        queries_available=len(queries),
        queries_by_part={p: labels.count(p) for p in ("tune", "held_out")},
        build_s=time.perf_counter() - t0,
    )
    keep(out, payload)
    ref_top, ref_work = {}, {}
    for k in args.k:
        set_arm(ix, "exhaustive")
        rows = ix.profile_batch(texts, k=k)
        ref_top[k] = [top for top, _, _ in rows]
        ref_work[k] = [w for _, _, w in rows]
    arms = tuple(args.arms)
    if arms[0] != BASE:
        raise SystemExit(f"the first arm must be {BASE}, the one ratios are taken to")
    payload["arms"] = list(arms)
    orders = round_orders(args.rounds, arms)
    payload["norm_table"] = norm_table_cost(ix, arms, texts[0], args.k[0])
    runs: dict = {}
    raw: dict = {"qids": qids, "parts": labels, "orders": [], "ns": {}}
    payload["phase"] = "reference"
    keep(out, payload)
    paired_raw: dict = {}
    payload["paired"] = []
    for arm in args.paired_arms:
        for k in args.k:
            pt = paired_times(ix, texts, k, arm, args.paired_passes, ref_top[k])
            paired_raw[f"{arm} k={k}"] = pt
            terms = [w["terms"] for w in ref_work[k]]
            row = {"arm": arm, "k": k, "mismatches": pt["mismatches"]}
            row.update(paired_summary(pt, labels, terms))
            payload["paired"].append(row)
            h = row["held_out"]
            print(
                f"{name} paired {arm} k={k} held-out: first touch {h['ratio_first_touch']:.3f}, "
                f"repeat {h['ratio_repeat']:.3f}, all four {h['ratio_total']:.3f} "
                f"(first touch by block {min(h['ratio_first_touch_by_block']):.3f} to "
                f"{max(h['ratio_first_touch_by_block']):.3f}), mismatches {pt['mismatches']}",
                flush=True,
            )
            raw["paired"] = paired_raw
            payload["phase"] = f"paired {arm} k={k}"
            keep(out, payload, raw)
    for rnd, order in enumerate(orders):
        for arm in order:
            set_arm(ix, arm)
            if parse_arm(arm)["tiers"]:
                # the cache holds one tier size: rebuilt here, untimed, when
                # the last arm had another
                ix.profile_batch(texts[:1], k=args.k[0])
            for k in args.k:
                rows = ix.profile_batch(texts, k=k, cpu=True)
                r = runs.setdefault((arm, k), {"ns": [], "cpu": [], "work": None})
                r["ns"].append([ns for _, ns, _ in rows])
                r["cpu"].append([w.pop("cpu_ns") for _, _, w in rows])
                work = [w for _, _, w in rows]
                miss = [
                    int(top != want) for (top, _, _), want in zip(rows, ref_top[k], strict=True)
                ]
                if r["work"] is None:
                    r["work"] = work
                    r["mismatch"] = miss
                else:
                    # every round's top-k is checked: a split query's pruning
                    # depends on timing, so each run is a fresh check
                    r["mismatch"] = [a + b for a, b in zip(r["mismatch"], miss, strict=True)]
                    if work != r["work"] and not parse_arm(arm)["ranges"]:
                        raise SystemExit(f"{arm} k={k}: counters differ between rounds")
                print(
                    f"{name} round {rnd} {arm} k={k}: {sum(r['ns'][-1]) / 1e9:.2f} s, "
                    f"mismatches {sum(r['mismatch'])}",
                    flush=True,
                )
        raw["orders"].append(list(order))
        raw["ns"] = {f"{a} k={k}": r["ns"] for (a, k), r in runs.items()}
        raw["cpu"] = {f"{a} k={k}": r["cpu"] for (a, k), r in runs.items()}
        payload.update(phase=f"round {rnd}", orders=raw["orders"])
        keep(out, payload, raw)
    set_arm(ix, "maxscore")
    payload["configs"] = summarize(runs, ref_work, labels, orders, args.k, arms) if runs else []
    payload["mismatches"] = total_mismatches(runs, payload["paired"])
    payload["exhaustive_per_query"] = {
        str(k): {c: sum(w.get(c, 0) for w in ref_work[k]) / len(texts) for c in COUNTERS}
        for k in args.k
    }
    payload["phase"] = "done"
    keep(out, payload, raw)
    for row in payload["configs"]:
        print("CONFIG " + json.dumps({k: v for k, v in row.items() if k != "by_query_terms"}))
    for row in payload["configs"]:
        if row["part"] == "held_out":
            print(
                f"{name} {row['arm']} k={row['k']} held-out: {row['mean_ms']:.3f} ms/query, "
                f"ratio to maxscore {row['ratio_to_maxscore_median']:.3f} "
                f"(max {row['ratio_to_maxscore_max']:.3f}), "
                f"steps {row['per_query']['steps']:,.0f}, mismatches {row['mismatches']}"
            )
    if payload["norm_table"]:
        t = payload["norm_table"]
        print(f"norm table: {t['bytes']:,} bytes, built in {t['build_ms']:.1f} ms")
    return 1 if payload["mismatches"] else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), help="first must be maxscore")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--max-queries", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tune-fraction", type=float, default=0.3)
    ap.add_argument(
        "--paired-arms",
        nargs="*",
        default=[],
        help="arms also timed against maxscore inside each query (base, arm, arm, base)",
    )
    ap.add_argument("--paired-passes", type=int, default=4)
    ap.add_argument("--packed", action="store_true", help="time the packed format (version 3)")
    ap.add_argument("--out")
    raise SystemExit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
