"""Exact work counters for the arms of a committed ``evaluator_ab`` run, by group.

    uv run python -m search_engine.bench.tier_steps evaluator_ab_hotpotqa_tiers2

Rebuilds the run's index (same dataset, parameters and format), runs the
run's queries through each arm once with ``profile_batch`` and sums the work
counters, which are exact and do not depend on the machine, over three groups
of queries: all of them, the held-out part, and the slowest 1% by the base
arm's time in the committed run (the median of its rounds on the runner). With
the committed times beside them it says where an arm's steps went and whether
the time followed: a step count that falls in the body of the distribution but
not in the slowest 1% does not move the tail. No timing is taken here.

Writes ``results/<run>_steps.json`` (and each query's counters to
``<run>_steps_raw.json.gz``): per arm and group, the queries, the
counters per query, ``pivot_scan`` per step (essential lists scanned a step),
and the committed time of the group against the base arm's.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import DATA_DIR, download, iter_corpus, judged_queries, split_for
from search_engine.bench.evaluator_ab import set_arm
from search_engine.bench.util import RESULTS_DIR, machine, save

KEYS = ("steps", "pivot_scan", "seeks", "postings_skipped", "scored", "block_skips")


def round_medians(raw: dict, arm: str, k: int) -> list[float]:
    """Each query's median time over the committed run's rounds."""
    rounds = raw["ns"][f"{arm} k={k}"]
    return [statistics.median(r[q] for r in rounds) for q in range(len(raw["qids"]))]


def slowest(times: list[float], fraction: float) -> list[int]:
    """Indices of the slowest ``fraction`` of queries (at least one), slowest first;
    equal times keep query order."""
    n = max(1, int(len(times) * fraction))
    return sorted(range(len(times)), key=lambda i: (-times[i], i))[:n]


def group_summary(work: list[dict], times: list[float], base: list[float], idx: list[int]) -> dict:
    """Counters per query and per step over ``idx``, and the group's time over the base's."""
    tot = {key: sum(work[i][key] for i in idx) for key in KEYS}
    return {
        "queries": len(idx),
        "per_query": {key: tot[key] / len(idx) for key in KEYS},
        "pivot_scan_per_step": tot["pivot_scan"] / tot["steps"] if tot["steps"] else None,
        "time_over_base": sum(times[i] for i in idx) / sum(base[i] for i in idx),
    }


def paired_sums(
    raw: dict, arm: str, k: int, lead: bool | None = None
) -> tuple[list[int], list[int]]:
    """Per query, plain MaxScore's and the arm's summed times in the committed
    paired passes (base, arm, arm, base when the base led), over all passes or
    only those where the base led (``lead=True``) or followed (``False``)."""
    pt = raw["paired"][f"{arm} k={k}"]
    n = len(raw["qids"])
    base, new = [0] * n, [0] * n
    for ns_pass, first in zip(pt["ns"], pt["base_first"], strict=True):
        for i, (four, bf) in enumerate(zip(ns_pass, first, strict=True)):
            if lead is not None and bf != lead:
                continue
            outer, inner = four[0] + four[3], four[1] + four[2]
            base[i] += outer if bf else inner
            new[i] += inner if bf else outer
    return base, new


def paired_over_base(
    raw: dict, arm: str, base: str, k: int, idx: list[int], lead: bool | None
) -> float:
    """The arm's paired time over the base arm's on ``idx``: each timed against
    plain MaxScore inside every query, then one ratio over the other."""

    def ratio(a: str) -> float:
        b, t = paired_sums(raw, a, k, lead)
        return sum(t[i] for i in idx) / sum(b[i] for i in idx)

    return ratio(arm) / ratio(base)


def summarize(raw: dict, work: dict[str, list[dict]], base: str, k: int, fraction: float) -> dict:
    times = {arm: round_medians(raw, arm, k) for arm in work}
    n = len(raw["qids"])
    groups = {
        "all": list(range(n)),
        "held_out": [i for i in range(n) if raw["parts"][i] == "held_out"],
        "slowest_1pct": slowest(times[base], fraction),
    }
    out = {
        arm: {
            g: group_summary(work[arm], times[arm], times[base], idx) for g, idx in groups.items()
        }
        for arm in work
    }
    paired = raw.get("paired", {})
    for arm in work:
        if f"{arm} k={k}" in paired and f"{base} k={k}" in paired:
            for g, idx in groups.items():
                out[arm][g]["paired_over_base"] = {
                    name: paired_over_base(raw, arm, base, k, idx, lead)
                    for name, lead in (("both", None), ("base_first", True), ("arm_first", False))
                }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="committed evaluator_ab run, e.g. evaluator_ab_hotpotqa_tiers2")
    ap.add_argument("--arms", nargs="+", help="default: every arm of the run")
    ap.add_argument("--base", default="maxscore+nt+pf8+fp")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--fraction", type=float, default=0.01)
    ap.add_argument("--beir-root", type=Path, default=DATA_DIR, help="where BEIR datasets live")
    args = ap.parse_args()
    summary = json.loads((RESULTS_DIR / f"{args.run}.json").read_text())
    with gzip.open(RESULTS_DIR / f"{args.run}_raw.json.gz", "rt") as f:
        raw = json.load(f)
    arms = args.arms or summary["arms"]
    if args.base not in arms:
        raise SystemExit(f"--base {args.base} is not among the arms {arms}")
    name = summary["dataset"]
    d = download(name, root=args.beir_root)
    queries, _ = judged_queries(d, split_for(name))
    texts = [queries[q] for q in raw["qids"]]
    p = summary["params"]
    ix = InvertedIndex(k1=p["k1"], b=p["b"])
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
    ix.build()
    if summary.get("is_packed"):
        ix.pack()
    work = {}
    for arm in arms:
        set_arm(ix, arm)
        work[arm] = [w for _, _, w in ix.profile_batch(texts, k=args.k)]
        print(f"{arm}: {sum(w['steps'] for w in work[arm]) / len(texts):,.0f} steps a query")
    with gzip.open(RESULTS_DIR / f"{args.run}_steps_raw.json.gz", "wt") as f:
        json.dump({arm: {key: [w[key] for w in ws] for key in KEYS} for arm, ws in work.items()}, f)
    path = save(
        f"{args.run}_steps",
        {
            "run": args.run,
            "machine": machine(),
            "note": "counters are exact and machine-independent; time_over_base is the "
            "committed run's (median of its rounds), not timed here",
            "is_packed": ix.is_packed,
            "base": args.base,
            "k": args.k,
            "fraction": args.fraction,
            "arms": summarize(raw, work, args.base, args.k, args.fraction),
        },
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
