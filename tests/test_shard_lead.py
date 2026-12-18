"""bench/shard_lead.py and the lead arm of shard_floor's harness."""

from __future__ import annotations

import pytest
from test_shard_floor import QUERIES, layouts  # noqa: F401  (fixture)

from search_engine._core import InvertedIndex
from search_engine.bench import shard_floor as sf
from search_engine.bench import shard_lead as sl
from search_engine.bench.shard_prof import summed_stats


def test_the_critical_path_follows_the_rounds() -> None:
    cpu = [5, 2, 9, 1]
    assert sf.critical_ns("indep", cpu) == 9
    assert sf.critical_ns("oracle", cpu) == 9
    assert sf.critical_ns("lead", cpu) == 5 + 9
    assert sf.critical_ns("seq", cpu) == 17
    assert sf.critical_ns("lead", [4]) == 4


def test_the_lead_arm_floors_every_other_shard_at_shard_0_s_k_th_score(layouts) -> None:  # noqa: F811
    paths = layouts[4]
    stats = summed_stats(paths, QUERIES)
    ixs = [InvertedIndex.load(str(p)) for p in paths]
    k = 5
    for q in QUERIES:
        lead = sf.search(ixs, q, k, stats, "lead", {})
        ((top0, _, _),) = ixs[0].profile_batch([q], k, stats=stats)
        f = sf.kth([sf.as_f32(b) for _, b in top0], k)
        want_steps = 0
        for j, ix in enumerate(ixs):
            ((_, _, w),) = ix.profile_batch([q], k, stats=stats, floors=[f if j else sf.NONE])
            want_steps += w["steps"]
        assert lead["steps"] == want_steps, q
        assert len(lead["cpu_by_shard"]) == 4
        assert lead["top"] == sf.search(ixs, q, k, stats, "indep", {})["top"], q


def test_the_lead_layout_is_exact_and_times_every_arm(layouts) -> None:  # noqa: F811
    whole = None
    for s in (1, 4):
        lay, top = sf.layout(layouts[s], QUERIES, 5, 1, whole, sl.ARMS)
        whole = top if s == 1 else whole
        assert set(lay["mismatches"]) == {"lead", "seq", "oracle"} | ({"whole"} if s > 1 else set())
        assert sum(lay["mismatches"].values()) == 0
        assert set(lay["steps_per_query"]) == {"indep", "lead", "seq", "oracle"}
        # no term floors computed; every query but the unknown "zz" has k hits
        assert lay["term_cache"] is None and lay["floor_known"] == {"oracle": len(QUERIES) - 1}
        b = lay["blocks"][0]
        assert b["steps_off"] == 0
        assert set(b["critical_ms_per_query"]) == set(sl.ARMS)
        if s == 1:
            # one shard: lead and seq are indep
            assert lay["steps_per_query"]["lead"] == lay["steps_per_query"]["indep"]
        else:
            assert lay["steps_per_query"]["lead"] <= lay["steps_per_query"]["indep"]
            # seq's critical path is all of its CPU
            assert b["critical_ms_per_query"]["seq"] == pytest.approx(b["cpu_ms_per_query"]["seq"])


def fake_run() -> dict:
    def lay(s, steps, blocks):
        return {
            "shards": s,
            "steps_per_query": steps,
            "blocks": [
                {
                    "over_indep": dict(zip(sl.ARMS, c, strict=True)),
                    "critical_over_indep": dict(zip(sl.ARMS, cr, strict=True)),
                    "steps_off": off,
                }
                for c, cr, off in blocks
            ],
        }

    return {
        "layouts": [
            lay(1, {"indep": 100, "lead": 100, "seq": 100, "oracle": 80}, []),
            lay(
                4,
                {"indep": 130, "lead": 110, "seq": 105, "oracle": 85},
                [
                    ((1, 0.85, 0.80, 0.65, 0.99), (1, 1.6, 3.2, 0.7, 1.02), 0),
                    ((1, 0.87, 0.82, 0.66, 1.01), (1, 1.7, 3.3, 0.8, 0.96), 2),
                ],
            ),
        ]
    }


def test_the_ratios_follow_from_the_steps_and_blocks() -> None:
    r = sl.ratios(fake_run())
    assert r["4"]["excess_removed"]["lead"] == pytest.approx(20 / 30)
    assert r["4"]["steps_over_indep"]["lead"] == pytest.approx(110 / 130)
    assert r["4"]["cpu_over_indep"]["lead"] == pytest.approx(0.86)
    assert r["4"]["critical_over_indep"]["seq"] == pytest.approx(3.25)
    assert r["4"]["cpu_aa_noise"] == pytest.approx(0.01)
    # a drop counts like a rise
    assert r["4"]["critical_aa_noise"] == pytest.approx(0.04)
    assert r["4"]["steps_off"] == 2
    assert "excess_removed" not in r["1"] and "cpu_over_indep" not in r["1"]
