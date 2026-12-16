from search_engine.bench.evaluator_ab import parse_arm
from search_engine.bench.ranges_rule import BASE, arms, candidates, pick


def summary(rows: dict[str, tuple[float, float]]) -> dict:
    """(tune p99 ms, cpu ratio to plain MaxScore) per arm."""
    return {
        "configs": [
            {"arm": a, "part": "tune", "k": 10, "p99_ms": p, "cpu_ratio_to_maxscore_median": c}
            for a, (p, c) in rows.items()
        ]
        + [{"arm": BASE, "part": "held_out", "k": 10, "p99_ms": 1.0}]
    }


def test_the_candidates_parse_and_split_two_ways():
    assert arms()[:2] == ["maxscore", BASE] and len(candidates()) == 10
    parsed = [parse_arm(a) for a in candidates()]
    assert {p["ranges"] for p in parsed} == {2}
    assert sum(p["range_mass"] for p in parsed) == 5
    assert sorted({p["range_min"] for p in parsed}) == [0.0, 0.1, 0.25, 0.5, 1.0]


def test_the_lowest_p99_under_the_cpu_bound_wins():
    rows = {BASE: (40.0, 0.8)} | {a: (30.0, 0.8) for a in candidates()}
    rows[f"{BASE}+r2+l0"] = (20.0, 0.8 * 1.30)  # fastest, but too much CPU
    rows[f"{BASE}+r2p+l0.25"] = (25.0, 0.8 * 1.15)  # at the bound: allowed
    out = pick(summary(rows))
    assert out["chosen"] == f"{BASE}+r2p+l0.25" and out["under_cpu_bound"]
    assert out["base_p99_ms"] == 40.0
    assert abs(out["candidates"][f"{BASE}+r2+l0"]["cpu_over_base"] - 1.30) < 1e-12


def test_equal_p99s_go_to_the_larger_x_then_the_doc_id_split():
    rows = {BASE: (40.0, 0.8)} | {a: (30.0, 0.8) for a in candidates()}
    for a in (f"{BASE}+r2+l0.5", f"{BASE}+r2p+l1", f"{BASE}+r2+l1"):
        rows[a] = (25.0, 0.8)
    assert pick(summary(rows))["chosen"] == f"{BASE}+r2+l1"


def test_with_none_under_the_bound_the_cheapest_is_chosen():
    rows = {BASE: (40.0, 1.0)} | {a: (30.0, 2.0) for a in candidates()}
    rows[f"{BASE}+r2p+l0.5"] = (35.0, 1.2)
    out = pick(summary(rows))
    assert out["chosen"] == f"{BASE}+r2p+l0.5" and not out["under_cpu_bound"]
