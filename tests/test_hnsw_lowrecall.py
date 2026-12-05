"""results/hnsw_lowrecall.json is what the committed raw logs say."""

import json

import pytest

from search_engine.bench.hnsw_lowrecall import (
    RESULTS_DIR,
    clopper_pearson,
    common_rate_bound,
    first_event_interval,
    parse_log,
    report,
)


def _rounded(x):
    """Floats to 12 significant digits: lgamma, exp and pow differ in the last
    bits between the macOS and Linux C libraries."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v) for v in x]
    return x


def test_committed_json_is_regenerated_from_the_committed_logs() -> None:
    committed = json.loads((RESULTS_DIR / "hnsw_lowrecall.json").read_text())
    assert _rounded(report(RESULTS_DIR / "hnsw_lowrecall")) == _rounded(committed)
    assert all(r["patch_is_as_run"] for r in committed["runs"].values())


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"),
    # reference values: scipy.stats.binomtest(k, n).proportion_ci(method="exact")
    [(5, 20, 0.0865715, 0.4910459), (1, 65, 0.0003894, 0.0827631), (0, 1500, 0.0, 0.0024562)],
)
def test_clopper_pearson_matches_the_exact_interval(k, n, lo, hi) -> None:
    got = clopper_pearson(k, n)
    assert got == pytest.approx((lo, hi), abs=1e-6)


def test_parse_log_attaches_structure_to_the_build_it_follows() -> None:
    log = "\n".join(
        [
            "=== bad build 7 L2: self-recall 2800 of 3000, saved /x/bad_L2_7.hnsw",
            "self-linked nodes (id, level, len0, top-layer len): [(5, 1, 2, 16)]",
            "entry 1 level 3 max_level 3 repaired 0 unreachable_before 0",
            "  misses 200 | rescued at ef 128: 1, 256: 2, 1024: 3 | miss levels {0: 200}",
            "  most common landing nodes for misses (count, node): [(190, 5), (1, 9)]",
            "HIST L2: builds 8 min 2800 p1 2800 median 2990 max 3000",
        ]
    )
    out = parse_log(log)
    assert out["hist"] == {
        "L2": {"builds": 8, "min": 2800, "p1": 2800, "median": 2990, "max": 3000}
    }
    (b,) = out["saved_builds"]
    assert (b["kind"], b["build"], b["self_recall"], b["misses"]) == ("bad", 7, 2800, 200)
    assert b["self_linked_nodes"] == [
        {"id": 5, "level": 1, "layer0_degree": 2, "top_layer_degree": 16}
    ]
    assert b["rescued_at_ef"]["1024"] == 3
    assert b["miss_landing_nodes"][0] == {"misses": 190, "node": 5}


def test_first_event_interval_and_common_rate_bound() -> None:
    lo, hi = first_event_interval(65)
    assert lo == pytest.approx(1 - 0.975 ** (1 / 65))
    assert hi == pytest.approx(1 - 0.025 ** (1 / 64))
    assert (round(lo, 6), round(hi, 4)) == (0.000389, 0.056)
    prob, at = common_rate_bound(65, 1500)
    # brute force over a fine grid of common rates
    grid = [i / 1e6 for i in range(1, 20000)]
    best = max(grid, key=lambda p: (1 - (1 - p) ** 65) * (1 - p) ** 1500)
    assert at == pytest.approx(best, abs=1e-6)
    assert prob == pytest.approx((1 - (1 - at) ** 65) * (1 - at) ** 1500)
    assert round(prob, 4) == 0.0156
