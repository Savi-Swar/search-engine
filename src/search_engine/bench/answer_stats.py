"""Uncertainty and judge agreement for the 200-question answer eval.

Reads the committed re-judge result (every (sentence, cited passage) pair with
both judges' verdicts) and writes ``results/answer_eval_7b_stats.json``:

* citation precision per judge with a Wilson 95% interval over pairs, and a
  bootstrap 95% interval that resamples questions (pairs from one answer are
  not independent, so the pair-level interval is too narrow);
* the 2x2 table of the two judges' verdicts, raw agreement and Cohen's kappa
  (with about nine in ten pairs judged supported, raw agreement is mostly the
  base rate).

No model runs here; both judges are models, not humans.

    uv run python -m search_engine.bench.answer_stats
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[3] / "results"
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        raise ValueError("n must be positive")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def cluster_bootstrap(
    groups: list[list[bool]], resamples: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of the pooled rate, resampling whole groups with replacement."""
    rng = random.Random(seed)
    sums = [(sum(g), len(g)) for g in groups]
    stats = []
    for _ in range(resamples):
        k = n = 0
        for _ in sums:
            s, m = sums[rng.randrange(len(sums))]
            k += s
            n += m
        stats.append(k / n)
    stats.sort()
    lo = stats[int(resamples * (1 - level) / 2)]
    hi = stats[int(resamples * (1 + level) / 2) - 1]
    return lo, hi


def agreement(a: list[bool], b: list[bool]) -> dict:
    """2x2 table, raw agreement and Cohen's kappa of two judges' verdicts."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal, non-empty verdict lists")
    n = len(a)
    yy = sum(x and y for x, y in zip(a, b, strict=True))
    nn = sum(not x and not y for x, y in zip(a, b, strict=True))
    yn = sum(x and not y for x, y in zip(a, b, strict=True))
    ny = n - yy - nn - yn
    po = (yy + nn) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {
        "pairs": n,
        "both_supported": yy,
        "both_unsupported": nn,
        "only_first_supported": yn,
        "only_second_supported": ny,
        "agreement": po,
        "chance_agreement": pe,
        "cohen_kappa": kappa,
    }


def precision(verdicts: list[bool], qids: list[str], resamples: int, seed: int) -> dict:
    by_q: dict[str, list[bool]] = defaultdict(list)
    for q, v in zip(qids, verdicts, strict=True):
        by_q[q].append(v)
    k, n = sum(verdicts), len(verdicts)
    return {
        "supported": k,
        "pairs": n,
        "precision": k / n,
        "wilson95": list(wilson(k, n)),
        "question_bootstrap95": list(cluster_bootstrap(list(by_q.values()), resamples, seed)),
        "questions_with_pairs": len(by_q),
    }


def stats(rejudge: dict, source: dict, resamples: int = 10_000, seed: int = 0) -> dict:
    pairs = rejudge["pairs"]
    qids = [p["qid"] for p in pairs]
    first = [bool(p["model_supported"]) for p in pairs]
    second = [bool(p["rejudged_supported"]) for p in pairs]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "results/answer_eval_7b_judge_llama8b.json",
        "judge_kind": "model",
        "answer_model": source["llm"],
        "bootstrap": {"resamples": resamples, "seed": seed, "unit": "question"},
        "judges": {
            "source": {
                "judge": source["judge"],
                "self_judged": source["judge"] == source["llm"],
                **precision(first, qids, resamples, seed),
            },
            "rejudge": {
                "judge": rejudge["judge"],
                "self_judged": False,
                **precision(second, qids, resamples, seed),
            },
        },
        "agreement": agreement(first, second),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rejudge", default="answer_eval_7b_judge_llama8b")
    ap.add_argument("--source", default="answer_eval_7b")
    ap.add_argument("--out", default="answer_eval_7b_stats")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args()
    rejudge = json.loads((RESULTS / f"{args.rejudge}.json").read_text())
    source = json.loads((RESULTS / f"{args.source}.json").read_text())
    out = stats(rejudge, source, args.resamples)
    out["source"] = f"results/{args.rejudge}.json"
    (RESULTS / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("judges", "agreement")}, indent=1))


if __name__ == "__main__":
    main()
