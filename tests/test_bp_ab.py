"""The pure parts of bench/bp_ab.py: the exactness rule and the summaries."""

from __future__ import annotations

import pytest

from search_engine.bench.bp_ab import (
    mapped,
    paired_ratios,
    ratio_of_sums,
    same_top,
    slowest,
    time_summary,
)


def test_same_top_allows_other_documents_only_at_the_kth_score() -> None:
    a = [(1, 9), (2, 7), (3, 5), (4, 5)]
    assert same_top(a, list(a))
    # a different document tied at the k-th score is the same top k
    assert same_top(a, [(1, 9), (2, 7), (3, 5), (8, 5)])
    # a different document above it is not
    assert not same_top(a, [(1, 9), (6, 7), (3, 5), (4, 5)])
    # nor is any other score
    assert not same_top(a, [(1, 9), (2, 7), (3, 5), (4, 4)])
    assert not same_top(a, a[:3])
    assert same_top([], [])


def test_mapped_reads_the_order_as_new_to_old() -> None:
    assert mapped([(0, 3), (2, 1)], [5, 6, 7]) == [(5, 3), (7, 1)]


def test_slowest_takes_one_percent_and_at_least_one() -> None:
    t = list(range(200))
    assert slowest(t) == [199, 198]
    assert slowest([3.0, 1.0]) == [0]
    assert ratio_of_sums([1, 2, 4], [2, 2, 2], [2]) == 0.5


def test_time_summary_ratios() -> None:
    orig = [1.0] * 99 + [100.0]
    bp = [1.0] * 99 + [50.0]
    s = time_summary(orig, bp)
    assert s["ratio_slowest_1pct"] == 0.5
    assert s["ratio_total"] == pytest.approx(149 / 199)
    assert s["median_query_ratio"] == 1.0


def test_paired_ratios_read_each_side_by_who_led() -> None:
    # query 0: original led (o, b, b, o); query 1: BP led (b, o, o, b)
    ns = [[[10, 5, 5, 10], [5, 10, 10, 5]]]
    r = paired_ratios(ns, [[True, False]])
    assert r["first_touch"] == 0.5
    assert r["all_four"] == 0.5


def _run(arms: list[str], sha: str = "s") -> dict:
    from search_engine.bench.bp_ab import COUNTERS

    work = {c: {"ratio": 1.0, "ratio_slowest_1pct": 1.0} for c in COUNTERS}
    t = {"ratio_total": 0.9, "ratio_slowest_1pct": 0.8}
    return {
        "arms": arms,
        "exact": {
            **{a: {"mismatches": 0} for a in arms},
            "arms_against_exhaustive": {a: 0 for a in arms},
        },
        "paired": {a: {"mismatches": 0, "first_touch": 0.92} for a in arms},
        "bp": {"order_sha256": sha, "wall_s": 300.0},
        "peak_rss_kib": 5 * 2**20,
        "packed_ratio": 0.94,
        "log_gap_bits": {"orig": 100.0, "bp": 60.0},
        "times": {a: dict(t) for a in arms},
        "work": {a: {c: dict(v) for c, v in work.items()} for a in arms},
        "against_baseline": {
            a: {"ratio_total": 0.9 if i == 0 else 1.2, "ratio_slowest_1pct": 0.8 if i == 0 else 1.3}
            for i, a in enumerate(arms)
        },
    }


def _files() -> dict:
    from search_engine.bench.bp_ab import ARMS, BMW, DATASETS

    out = {}
    for d in DATASETS:
        out[f"bp_ab_{d}"] = _run(list(ARMS))
        out[f"bp_ab_{d}"]["work"][BMW]["steps"]["ratio"] = 0.5
        out[f"bp_ab_{d}"]["times"][BMW]["ratio_total"] = 0.6
        out[f"bp_ab_{d}_order"] = {
            "bp": {"order_sha256": "s", "wall_s": 310.0},
            "peak_rss_kib": 2**22,
        }
    return out


def test_every_claim_is_scored_at_its_bound() -> None:
    from search_engine.bench.bp_ab import CLAIMS, score

    s = score(_files())
    assert [c["id"] for c in s] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in s), [c for c in s if not c["held"]]


def test_a_mismatch_or_another_order_fails_its_claim() -> None:
    from search_engine.bench.bp_ab import score

    f = _files()
    f["bp_ab_nq"]["paired"]["block_maxscore+nt+pf8"]["mismatches"] = 1
    f["bp_ab_hotpotqa_order"]["bp"]["order_sha256"] = "other"
    f["bp_ab_hotpotqa_order"]["peak_rss_kib"] = 9 * 2**20
    missed = {c["id"] for c in score(f) if not c["held"]}
    assert missed == {"exact_nq", "bp_repeat_hotpotqa", "bp_rss_hotpotqa"}


def test_order_sha256_is_the_u32_bytes() -> None:
    import hashlib

    from search_engine.bench.bp_ab import order_sha256

    order = list(range(70000))[::-1]
    want = hashlib.sha256(b"".join(x.to_bytes(4, "little") for x in order)).hexdigest()
    assert order_sha256(order) == want


def test_the_prediction_holds_claims_and_basis_from_the_committed_files() -> None:
    import json

    from search_engine.bench.bp_ab import CLAIMS
    from search_engine.bench.util import RESULTS_DIR

    pred = json.loads((RESULTS_DIR / "bp_ab_prediction.json").read_text())
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in CLAIMS
    ]
    files = {"sizing_dbpedia": "bp_ab_size_dbpedia.json"}
    files |= {f"smoke {k}": f"bp_ab_smoke_{k}.json" for k in pred["basis"]["smoke"]["files"]}
    for key, name in files.items():
        b = (
            pred["basis"]["sizing_dbpedia"]
            if key == "sizing_dbpedia"
            else pred["basis"]["smoke"]["files"][key.split(" ", 1)[1]]
        )
        d = json.loads((RESULTS_DIR / name).read_text())
        assert b["docs"] == d["docs"] and b["queries"] == d["queries"]
        assert b["packed_ratio"] == d["packed_ratio"]
        assert b["gap_ratio"] == d["log_gap_bits"]["bp"] / d["log_gap_bits"]["orig"]
        assert b["bp_wall_s"] == d["bp"]["wall_s"]
        for a in d["arms"]:
            assert b["steps_ratio"][a] == d["work"][a]["steps"]["ratio"]
            assert b["time_ratio"][a] == d["times"][a]["ratio_total"]
            assert b["slow_ratio"][a] == d["times"][a]["ratio_slowest_1pct"]
            assert b["against_baseline_slow"][a] == d["against_baseline"][a]["ratio_slowest_1pct"]
            assert b["tie_only"][a] == d["exact"][a]["tie_only"]
        assert b["mismatches"] == 0 == sum(d["exact"][a]["mismatches"] for a in d["arms"])
