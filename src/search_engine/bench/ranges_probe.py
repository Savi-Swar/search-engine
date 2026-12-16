"""A local diagnostic of how a split query shares its k-th score: one synthetic
index, the base and the ranges arm on three queries, wall time, CPU and steps.

    uv run python -m search_engine.bench.ranges_probe LABEL

appends the rows under ``LABEL`` to ``results/ranges_probe.json`` with the
machine. It found the per-step publish of the first 50M ranges run
(``results/marco_v2_ranges_outcome.json``): a diagnostic on a laptop, not a
benchmark result.
"""

from __future__ import annotations

import json
import random
import statistics
import sys

from search_engine import InvertedIndex
from search_engine.bench.evaluator_ab import set_arm
from search_engine.bench.util import RESULTS_DIR, machine

ARMS = ("maxscore+nt+pf8", "maxscore+nt+pf8+r2+l0")
QUERIES = ("common", "common w7x", "w1x w2x w3x w4x common")
DOCS = 1_500_000


def build() -> InvertedIndex:
    rng = random.Random(1)
    ix = InvertedIndex(k1=0.9, b=0.4)
    for d in range(DOCS):
        words = " ".join(f"w{rng.randrange(5000)}x" for _ in range(rng.randrange(1, 12)))
        ix.add(f"d{d}", "common " + words)
    ix.build()
    return ix


def probe(ix: InvertedIndex) -> list[dict]:
    """Each query 5 times in each of 3 alternating rounds per arm; the medians."""
    rows = []
    for q in QUERIES:
        res: dict[str, list[tuple[int, int, int]]] = {}
        for arm in ARMS * 3:
            set_arm(ix, arm)
            for _, ns, w in ix.profile_batch([q] * 5, k=10, cpu=True):
                res.setdefault(arm, []).append((ns, w["cpu_ns"], w["steps"]))
        for arm, v in res.items():
            rows.append(
                {
                    "query": q,
                    "arm": arm,
                    "wall_ms": statistics.median(x[0] for x in v) / 1e6,
                    "cpu_ms": statistics.median(x[1] for x in v) / 1e6,
                    "steps": v[0][2],
                }
            )
    return rows


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: ranges_probe LABEL")
    path = RESULTS_DIR / "ranges_probe.json"
    out = json.loads(path.read_text()) if path.exists() else {"docs": DOCS, "runs": {}}
    rows = probe(build())
    out["runs"][sys.argv[1]] = {"machine": machine(), "rows": rows}
    path.write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(f"{r['query']!r:28} {r['arm']:24} {r['wall_ms']:7.2f} ms  {r['cpu_ms']:7.2f} ms cpu")


if __name__ == "__main__":
    main()
