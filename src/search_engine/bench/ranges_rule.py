"""The rule that picks how a long query is split into doc-id ranges, fixed
before the HotpotQA run it is applied to.

    uv run python -m search_engine.bench.ranges_rule evaluator_ab_hotpotqa_ranges

`Bm25Params::ranges` runs a long query as several MaxScore runs over
consecutive doc-id ranges at once, sharing their k-th scores. Two choices are
left open and are fixed here, on HotpotQA's tune part, before any 50M run:

* the split: equal doc-id spans (``+r2``) or equal shares of the query's
  postings (``+r2p``);
* the long-query rule: split only a query whose lists hold at least X postings
  a document of the collection (``+lX``), X in ``LONG``. A rule in postings
  per document carries over from 5.2M documents to 50M, where every list is
  longer.

The number of ranges is 2, one per physical core of the 4-vCPU runners the
50M runs land on (2 cores, 2 threads each). The base is ``maxscore+nt+pf8``,
the 50M baseline.

The pick, on the tune part only: the candidate with the lowest one-client p99
(each query's median time over the rounds, then the 99th percentile) among
those whose CPU per query is at most ``MAX_CPU`` times the base's; equal p99s
go to the larger X (fewer queries split), then to the doc-id split (no
sampling). With no candidate under the CPU bound, the one with the least CPU.
"""

from __future__ import annotations

import json
import sys

from search_engine.bench.util import RESULTS_DIR

BASE = "maxscore+nt+pf8"
RANGES = 2
LONG = (0.0, 0.1, 0.25, 0.5, 1.0)
MAX_CPU = 1.15


def candidates() -> list[str]:
    """Every arm the rule chooses between, doc-id splits first."""
    return [f"{BASE}+r{RANGES}{p}+l{x:g}" for p in ("", "p") for x in LONG]


def arms() -> list[str]:
    """The run's arms: plain MaxScore (what every ratio is taken to), the base
    and the candidates."""
    return ["maxscore", BASE, *candidates()]


def pick(summary: dict, k: int = 10) -> dict:
    """Apply the rule to an ``evaluator_ab`` summary: the chosen arm, and for
    every candidate its tune-part p99 and CPU per query over the base's."""

    def cfg(arm: str) -> dict:
        return next(
            c for c in summary["configs"] if c["arm"] == arm and c["part"] == "tune" and c["k"] == k
        )

    base_cpu = cfg(BASE)["cpu_ratio_to_maxscore_median"]
    rows = {}
    for arm in candidates():
        c = cfg(arm)
        rows[arm] = {
            "p99_ms": c["p99_ms"],
            "cpu_over_base": c["cpu_ratio_to_maxscore_median"] / base_cpu,
            "long": float(arm.rsplit("+l", 1)[1]),
            "postings_split": arm.split("+r")[1].split("+")[0].endswith("p"),
        }
    ok = [a for a, r in rows.items() if r["cpu_over_base"] <= MAX_CPU]
    if ok:
        chosen = min(
            ok, key=lambda a: (rows[a]["p99_ms"], -rows[a]["long"], rows[a]["postings_split"])
        )
    else:
        chosen = min(rows, key=lambda a: rows[a]["cpu_over_base"])
    return {
        "chosen": chosen,
        "under_cpu_bound": bool(ok),
        "base_p99_ms": cfg(BASE)["p99_ms"],
        "candidates": rows,
    }


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "evaluator_ab_hotpotqa_ranges"
    summary = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    print(json.dumps(pick(summary), indent=2))


if __name__ == "__main__":
    main()
