"""results/hnsw_lowrecall.json is what the committed raw logs say."""

import json

import pytest

from search_engine.bench.hnsw_lowrecall import (
    RESULTS_DIR,
    clopper_pearson,
    parse_log,
    report,
)


def test_committed_json_is_regenerated_from_the_committed_logs() -> None:
    committed = json.loads((RESULTS_DIR / "hnsw_lowrecall.json").read_text())
    assert report(RESULTS_DIR / "hnsw_lowrecall") == committed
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
