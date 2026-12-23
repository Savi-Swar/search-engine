"""DESIGN.md section 8's measured cost per vector, rebuilt from its results file."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_cost_per_vector_follows_from_the_100k_run() -> None:
    r = json.loads((ROOT / "results" / "hnsw_100000.json").read_text())
    n, dim = r["n"], r["dim"]
    reported = r["build"]["ours"]["memory_bytes_reported"]
    vectors = n * dim * 4  # float32
    graph_per_vector = round((reported - vectors) / n)
    design = (ROOT / "DESIGN.md").read_text()
    for fragment in (
        f"The 100k-vector index reports {reported:,} bytes (`results/hnsw_100000.json`, "
        "`build.ours.memory_bytes_reported`;",
        f"The float32 vectors are {n:,} x {dim} x 4 = {vectors:,} bytes, so the graph at "
        f"`M = {r['m']}` is {graph_per_vector} bytes per vector:",
    ):
        assert fragment in design, fragment
