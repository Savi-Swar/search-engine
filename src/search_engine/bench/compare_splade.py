"""Paired comparison of two SPLADE evaluations, query by query.

Both files come from ``bench/beir_splade.py`` and must carry
``ndcg@10_by_query`` (written from the commit that added it). For each dataset
both have, the change is the mean over queries of (candidate - baseline)
nDCG@10, in points; its 95% interval comes from a paired bootstrap that
resamples queries. The mean over datasets gets its interval the same way,
resampling every dataset's queries in each round. The interval covers query
sampling only: a second training seed would add its own spread, which one run
per configuration cannot measure.

    uv run python -m search_engine.bench.compare_splade \\
        beir_splade_abl_d128 beir_splade_abl_d256 --out splade_abl_dlen

The baseline can also be BM25 per query (``bench/bm25_by_query.py``).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from search_engine.bench.util import RESULTS_DIR, save

ROUNDS = 10_000


def rows_by_dataset(payload: dict, q_len: int | None) -> dict[str, dict]:
    """Rows at ``q_len``; a BM25 file (``bench/bm25_by_query.py``, which reads
    whole queries) is not filtered by query length."""
    if payload.get("ranker") == "bm25":
        q_len = None
    out = {}
    for r in payload["results"]:
        if q_len is not None and r.get("q_len") != q_len:
            continue
        if "ndcg@10_by_query" not in r:
            raise SystemExit(f"{r['dataset']}: no per-query nDCG in this file")
        out[r["dataset"]] = r
    return out


def paired_diffs(base: dict[str, float], cand: dict[str, float]) -> np.ndarray:
    if base.keys() != cand.keys():
        raise SystemExit("the two runs scored different queries")
    qids = sorted(base)
    return np.array([cand[q] - base[q] for q in qids]) * 100


def compare(base: dict, cand: dict, q_len: int | None = 64, seed: int = 0) -> dict:
    b, c = rows_by_dataset(base, q_len), rows_by_dataset(cand, q_len)
    names = [n for n in b if n in c]
    if not names:
        raise SystemExit("no dataset in common")
    rng = np.random.default_rng(seed)
    diffs = {n: paired_diffs(b[n]["ndcg@10_by_query"], c[n]["ndcg@10_by_query"]) for n in names}
    boots = {
        n: d[rng.integers(0, len(d), size=(ROUNDS, len(d)))].mean(axis=1) for n, d in diffs.items()
    }
    datasets = []
    for n in names:
        lo, hi = np.percentile(boots[n], [2.5, 97.5])
        datasets.append(
            {
                "dataset": n,
                "queries": len(diffs[n]),
                "baseline_ndcg@10": b[n]["ndcg@10"],
                "candidate_ndcg@10": c[n]["ndcg@10"],
                "delta_points": float(diffs[n].mean()),
                "ci95_points": [float(lo), float(hi)],
                "queries_better": int((diffs[n] > 0).sum()),
                "queries_worse": int((diffs[n] < 0).sum()),
            }
        )
    mean_boot = np.mean([boots[n] for n in names], axis=0)
    lo, hi = np.percentile(mean_boot, [2.5, 97.5])
    return {
        "datasets": datasets,
        "mean_delta_points": float(np.mean([d["delta_points"] for d in datasets])),
        "mean_ci95_points": [float(lo), float(hi)],
        "bootstrap_rounds": ROUNDS,
        "seed": seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("baseline", help="results file name without .json")
    ap.add_argument("candidate")
    ap.add_argument("--q-len", type=int, default=64, help="rows at this query length")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load = lambda name: json.loads((RESULTS_DIR / f"{name}.json").read_text())  # noqa: E731
    base, cand = load(args.baseline), load(args.candidate)
    out = compare(base, cand, args.q_len)
    payload = {"baseline": args.baseline, "candidate": args.candidate, "q_len": args.q_len, **out}
    payload["training"] = {"baseline": base.get("training"), "candidate": cand.get("training")}
    print("| dataset | baseline | candidate | change (points) | 95% interval |")
    print("|---|---|---|---|---|")
    for d in out["datasets"]:
        lo, hi = d["ci95_points"]
        print(
            f"| {d['dataset']} | {d['baseline_ndcg@10']:.4f} | {d['candidate_ndcg@10']:.4f} "
            f"| {d['delta_points']:+.2f} | {lo:+.2f} to {hi:+.2f} |"
        )
    lo, hi = out["mean_ci95_points"]
    print(f"| mean | | | {out['mean_delta_points']:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
