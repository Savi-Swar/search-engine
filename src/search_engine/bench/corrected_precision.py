"""Citation precision corrected for the judge's error measured on human labels.

The answer eval's precision is the fraction of (sentence, cited passage) pairs
a model judge accepts. That judge's recall (sensitivity) and specificity were
measured against public human attribution labels (bench/judge_validation.py;
none of the labels are ours). If the judge errs on our pairs at those rates,
the true supported fraction is the Rogan-Gladen estimate

    pi = (p + specificity - 1) / (recall + specificity - 1)

clipped to [0, 1]. The interval is a percentile bootstrap that resamples both
sources of uncertainty at once: our questions (pairs from one answer move
together) and the validation items (within each source dataset).

The correction assumes the judge errs on our arXiv pairs as it does on the
validation data (other answer systems, Wikipedia and web evidence). That is
an assumption, not a measurement, so the per-source estimates are reported
next to the pooled one to show how much it matters. It can also be refuted:
if the judge accepts our pairs more often than its measured recall (or less
often than 1 - specificity), no true rate is consistent with the measured
errors; the estimate clips and is marked ``identifiable: false``.

    uv run python -m search_engine.bench.corrected_precision
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[3] / "results"
ITEMS = Path(__file__).resolve().parents[3] / "eval" / "judge_validation" / "items.json.gz"


def rogan_gladen(p: float, recall: float, specificity: float) -> float | None:
    """True-positive rate from an observed rate and the test's error rates."""
    d = recall + specificity - 1
    if d <= 0:
        return None  # the judge is no better than chance: nothing to correct with
    return min(1.0, max(0.0, (p + specificity - 1) / d))


def _rates(val: list[tuple[bool, bool]]) -> tuple[float, float]:
    tp = sum(h and j for h, j in val)
    fn = sum(h and not j for h, j in val)
    tn = sum(not h and not j for h, j in val)
    fp = sum(j and not h for h, j in val)
    return tp / (tp + fn), tn / (tn + fp)


def _inside(p: float, val: list[tuple[bool, bool]]) -> bool:
    """Is accept rate ``p`` possible for a judge with these error rates?"""
    rec, spec = _rates(val)
    return 1 - spec <= p <= rec


def corrected(
    groups: list[list[bool]],
    val_by_source: dict[str, list[tuple[bool, bool]]],
    resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Point estimate and bootstrap interval of the corrected precision.

    ``groups``: our judge verdicts, one list per question. ``val_by_source``:
    (human label, judge verdict) per validation item, by source dataset."""
    flat = [v for g in groups for v in g]
    val = [x for xs in val_by_source.values() for x in xs]
    p = sum(flat) / len(flat)
    rec, spec = _rates(val)
    rng = random.Random(seed)
    stats = []
    undefined = 0
    inside = 0
    sums = [(sum(g), len(g)) for g in groups]
    for _ in range(resamples):
        k = n = 0
        for _ in sums:
            s, m = sums[rng.randrange(len(sums))]
            k += s
            n += m
        boot_val = []
        for xs in val_by_source.values():
            boot_val += [xs[rng.randrange(len(xs))] for _ in xs]
        r, sp = _rates(boot_val)
        inside += 1 - sp <= k / n <= r
        est = rogan_gladen(k / n, r, sp)
        if est is None:
            undefined += 1
        else:
            stats.append(est)
    stats.sort()
    lo = stats[int(len(stats) * (1 - level) / 2)]
    hi = stats[int(len(stats) * (1 + level) / 2) - 1]
    # The judge's accept rate on any population lies between 1 - specificity
    # (nothing supported) and recall (everything supported). If ours falls
    # outside, the measured error rates cannot be the judge's error rates on
    # our pairs, the estimate is clipped, and it carries no information.
    identifiable = 1 - spec <= p <= rec
    # A clipped estimate carries no information, so it is not reported at all
    # (null), lest anyone quote a corrected precision of 1.0 from this file.
    return {
        "identifiable": identifiable,
        "accept_rate_range_if_rates_transfer": [1 - spec, rec],
        # how often the accept rate falls inside that range when both our
        # questions and the validation items are resampled
        "identifiable_in_resamples": inside / resamples,
        "pairs": len(flat),
        "questions": len(groups),
        "observed_precision": p,
        "judge_recall": rec,
        "judge_specificity": spec,
        "corrected_precision": rogan_gladen(p, rec, spec) if identifiable else None,
        "bootstrap95": [lo, hi] if identifiable else None,
        "validation_items": len(val),
        "resamples": resamples,
        "resamples_undefined": undefined,
        "seed": seed,
    }


def validation_pairs(result: dict, items: dict[str, dict]) -> dict[str, list[tuple[bool, bool]]]:
    by: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for v in result["verdicts"]:
        it = items[v["id"]]
        by[it["source"]].append((bool(it["human_supported"]), bool(v["judge_supported"])))
    return dict(by)


def closer_pairs(result: dict) -> dict[str, dict[str, list[tuple[bool, bool]]]]:
    """The pre-registered closer validation sets (judge_validation.export_closer):
    SciFact, full ExpertQA, and its science-field subset; verdicts carry labels."""
    by: dict[str, dict[str, list[tuple[bool, bool]]]] = {
        "SciFact": defaultdict(list),
        "ExpertQA-full": defaultdict(list),
        "ExpertQA-science": defaultdict(list),
    }
    for v in result["verdicts"]:
        pair = (bool(v["human_supported"]), bool(v["judge_supported"]))
        by[v["source"]][v["source"]].append(pair)
        if v.get("science"):
            by["ExpertQA-science"]["ExpertQA-science"].append(pair)
    return {k: dict(v) for k, v in by.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default="answer_eval_7b_judge_llama8b")
    ap.add_argument("--out", default="answer_eval_7b_corrected")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args()
    pairs = json.loads((RESULTS / f"{args.pairs}.json").read_text())["pairs"]
    with gzip.open(ITEMS, "rt") as f:
        items = {it["id"]: it for it in json.load(f)["items"]}
    judges = {
        # judge whose verdicts on our pairs we correct -> its validation run
        "source": ("model_supported", "judge_validation_qwen7b"),
        "rejudge": ("rejudged_supported", "judge_validation_llama8b"),
    }
    out: dict = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pairs_file": f"results/{args.pairs}.json",
        "labels": "judge error measured on public human labels (ALCE, AttributionBench); "
        "none are ours",
        "assumption": "the judge errs on our arXiv pairs at the rates measured on the "
        "validation data",
        "judges": {},
    }
    for key, (field, vname) in judges.items():
        vpath = RESULTS / f"{vname}.json"
        if not vpath.exists():
            print(f"skip {key}: {vpath.name} not found")
            continue
        val = json.loads(vpath.read_text())
        by_q: dict[str, list[bool]] = defaultdict(list)
        for p in pairs:
            by_q[p["qid"]].append(bool(p[field]))
        groups = list(by_q.values())
        vp = validation_pairs(val, items)
        alce = {s: v for s, v in vp.items() if s.startswith("ALCE")}
        ab = {s: v for s, v in vp.items() if not s.startswith("ALCE")}
        out["judges"][key] = {
            "judge": val["judge"],
            "validation_file": f"results/{vname}.json",
            "pooled": corrected(groups, vp, args.resamples),
            "ALCE_only": corrected(groups, alce, args.resamples),
            "AttributionBench_only": corrected(groups, ab, args.resamples),
            # per source: is our accept rate inside that source's allowed range?
            "per_source_identifiable": {
                s: _inside(sum(map(sum, groups)) / len(pairs), x) for s, x in sorted(vp.items())
            },
        }
    closer = RESULTS / "judge_validation_closer_qwen7b.json"
    if closer.exists() and "source" in out["judges"]:
        val = json.loads(closer.read_text())
        by_q = defaultdict(list)
        for p in pairs:
            by_q[p["qid"]].append(bool(p["model_supported"]))
        out["judges"]["source"]["closer_sources"] = {
            "validation_file": "results/judge_validation_closer_qwen7b.json",
            "decision_rule": "correct only where the accept rate on our pairs lies in "
            "[1 - specificity, recall] on that source; fixed before judging",
            **{
                name: corrected(list(by_q.values()), vp, args.resamples)
                for name, vp in closer_pairs(val).items()
            },
        }
    (RESULTS / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["judges"], indent=1))


if __name__ == "__main__":
    main()
