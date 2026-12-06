"""How often a parallel HNSW build comes out with low self-recall, before and
after the self-link fix (results/hnsw_lowrecall.json).

The run itself is a Kaggle CPU kernel (``scripts/kaggle_hnsw_lowrecall.py``):
for each of two commits it applies an ignored diagnostic test
(``scripts/hnsw-lowrecall/{pre,fixed}.patch``) that builds the same 3,000
Gaussian vectors (48 dimensions, seed 0) over and over with the parallel
insert, once per metric (L2, cosine), and searches every point for itself at
``ef`` = 64. A build is *bad* when fewer than 2,950 of the 3,000 points find
themselves. The test stops at the first bad build (saving it and printing its
structure) or after ``DIAG_BUILDS`` builds per metric. Since the data never
changes, only the thread interleaving differs between builds.

    uv run python -m search_engine.bench.hnsw_lowrecall report \\
        --src results/hnsw_lowrecall --out results/hnsw_lowrecall.json

reads the committed raw logs (``{pre,fixed}_diag.log`` and the kernel's
``summary.txt``) and writes the counts, the structure of each bad build, and
an exact (Clopper-Pearson) 95% interval for the bad-build rate.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path

from search_engine.bench.util import RESULTS_DIR

ROOT = RESULTS_DIR.parent
PATCHES = ROOT / "scripts" / "hnsw-lowrecall"
CONFIG = {
    "points": 3000,
    "dim": 48,
    "data": "gaussian_data(3000, 48, seed 0): the same vectors in every build",
    "self_recall": "points whose top-1 search result at ef 64 is the point itself",
    "bad_below": 2950,
    "max_builds_per_metric": 1500,
    "stops_at_first_bad_build": True,
    "kernel": "saviturswarup1/search-engine-hnsw-lowrecall (Kaggle CPU, private)",
    "run_date": "2026-12-05",
}

# sha256 of the two patches as embedded (base64) in the kernel of the
# 2026-12-05 run; the committed patch files must still hash to these.
AS_RUN_PATCH_SHA256 = {
    "pre": "40c7c0152f10272f3c7ff2d9eff0d163352da1bdf00621e73eaf1a63b5858ac7",
    "fixed": "10b7213c3ac507da1176a3bc22fcfbea7de9bae30e78c1fc78af8fb925ebd8fe",
}

HIST = re.compile(r"HIST (\w+): builds (\d+) min (\d+) p1 (\d+) median (\d+) max (\d+)")
BUILD = re.compile(r"=== (bad|normal) build (\d+) (\w+): self-recall (\d+) of (\d+)")
SELF = re.compile(r"self-linked nodes \(id, level, len0, top-layer len\): (\[.*\])")
MISSES = re.compile(
    r"misses (\d+) \| rescued at ef 128: (\d+), 256: (\d+), 1024: (\d+) \| miss levels (\{.*\})"
)
LANDING = re.compile(r"most common landing nodes for misses \(count, node\): (\[.*\])")


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval for ``k`` events in ``n`` trials."""
    alpha = 1 - conf

    def cdf(x: int, p: float) -> float:  # P(X <= x) for X ~ Binomial(n, p)
        if p <= 0:
            return 1.0
        if p >= 1:
            return 1.0 if x >= n else 0.0
        return sum(
            math.exp(
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * math.log(p)
                + (n - i) * math.log1p(-p)
            )
            for i in range(x + 1)
        )

    def solve(f) -> float:  # f decreasing in p from positive to negative
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    # P(X >= k) rises with p; P(X <= k) falls
    lower = 0.0 if k == 0 else solve(lambda p: alpha / 2 - (1 - cdf(k - 1, p)))
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) - alpha / 2)
    return lower, upper


def first_event_interval(n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact interval for a per-trial rate when trials ran until the first
    event and it came at trial ``n`` (inverse sampling: ``n`` is random, so a
    binomial interval for 1 of ``n`` does not fit the design)."""
    alpha = 1 - conf
    lower = 1 - (1 - alpha / 2) ** (1 / n)  # P(first event by trial n) = alpha/2
    upper = 1.0 if n == 1 else 1 - (alpha / 2) ** (1 / (n - 1))  # P(none in n-1) = alpha/2
    return lower, upper


def common_rate_bound(n_first: int, n_none: int) -> tuple[float, float]:
    """The largest probability, over one common rate ``p``, of a first event
    within ``n_first`` trials on one side and no event in ``n_none`` trials on
    the other: ``max_p (1 - (1-p)^n_first) (1-p)^n_none``, and the ``p`` that
    attains it. A one-sided p-value for "the rate did not change"."""
    q_first = n_none / (n_first + n_none)  # (1-p)^n_first at the maximum
    prob = (1 - q_first) * q_first ** (n_none / n_first)
    return prob, 1 - q_first ** (1 / n_first)


def parse_log(text: str) -> dict:
    """Histograms per metric and every saved build of one diag.log."""
    hist = {
        m.group(1): dict(
            zip(("builds", "min", "p1", "median", "max"), map(int, m.groups()[1:]), strict=True)
        )
        for m in HIST.finditer(text)
    }
    builds: list[dict] = []
    for line in text.splitlines():
        if m := BUILD.search(line):
            builds.append(
                {
                    "kind": m.group(1),
                    "build": int(m.group(2)),
                    "metric": m.group(3),
                    "self_recall": int(m.group(4)),
                    "points": int(m.group(5)),
                }
            )
        elif builds and (m := SELF.search(line)):
            nodes = ast.literal_eval(m.group(1))
            builds[-1]["self_linked_nodes"] = [
                dict(zip(("id", "level", "layer0_degree", "top_layer_degree"), t, strict=True))
                for t in nodes
            ]
        elif builds and (m := MISSES.search(line)):
            builds[-1]["misses"] = int(m.group(1))
            builds[-1]["rescued_at_ef"] = {
                "128": int(m.group(2)),
                "256": int(m.group(3)),
                "1024": int(m.group(4)),
            }
        elif builds and (m := LANDING.search(line)):
            builds[-1]["miss_landing_nodes"] = [
                {"misses": c, "node": node} for c, node in ast.literal_eval(m.group(1))
            ]
    return {"hist": hist, "saved_builds": builds}


def sig(x: float, digits: int = 10) -> float:
    """``x`` to ``digits`` significant digits. The intervals go through libm
    pow, lgamma and exp, whose last bits differ between macOS and Linux; the
    stored values must be the same wherever the report is regenerated."""
    return float(f"{x:.{digits}g}")


def report(src: Path) -> dict:
    summary = ast.literal_eval((src / "summary.txt").read_text())
    runs = {}
    for name in ("pre", "fixed"):
        log = parse_log((src / f"{name}_diag.log").read_text())
        bad = [b for b in log["saved_builds"] if b["kind"] == "bad"]
        rates = {}
        for metric, h in log["hist"].items():
            k = sum(b["metric"] == metric for b in bad)
            lo, hi = clopper_pearson(k, h["builds"])
            rates[metric] = {"bad": k, "builds": h["builds"], "ci95": [sig(lo), sig(hi)]}
            if k and any(b["metric"] == metric and b["build"] == h["builds"] - 1 for b in bad):
                # the run stopped at this bad build: the interval for that design
                rates[metric]["ci95_stopping_rule"] = [
                    sig(x) for x in first_event_interval(h["builds"])
                ]
        patch = (PATCHES / f"{name}.patch").read_bytes()
        runs[name] = {
            "sha": summary[name]["sha"],
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "patch_is_as_run": hashlib.sha256(patch).hexdigest() == AS_RUN_PATCH_SHA256[name],
            "test_exit": summary[name]["test_exit"],
            "seconds": summary[name]["seconds"],
            **log,
            "rates": rates,
        }
    pre, fixed = runs["pre"]["rates"]["L2"], runs["fixed"]["rates"]["L2"]
    prob, at = common_rate_bound(pre["builds"], fixed["builds"])
    comparison = {
        "metric": "L2",
        "test": "max over one common rate of P(first bad build within the pre-fix builds "
        "and none in the fixed builds)",
        "max_probability": sig(prob),
        "at_rate": sig(at),
    }
    return {
        "config": {
            **CONFIG,
            "cores": summary["cores"],
            "rayon_threads": summary["rayon_threads"],
        },
        "runs": runs,
        "comparison": comparison,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--src", type=Path, default=RESULTS_DIR / "hnsw_lowrecall")
    r.add_argument("--out", type=Path, default=RESULTS_DIR / "hnsw_lowrecall.json")
    args = ap.parse_args()
    out = report(args.src)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for name, run in out["runs"].items():
        for metric, rate in run["rates"].items():
            lo, hi = rate["ci95"]
            print(f"{name} {metric}: {rate['bad']} bad of {rate['builds']} (95% {lo:.4%}-{hi:.4%})")


if __name__ == "__main__":
    main()
