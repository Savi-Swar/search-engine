import random

import pytest

from search_engine import InvertedIndex
from search_engine.bench.evaluator_ab import (
    ARMS,
    norm_table_cost,
    parse_arm,
    round_orders,
    set_arm,
    split_queries,
    summarize,
)


def _index(n=3000, seed=5):
    rng = random.Random(seed)
    ix = InvertedIndex()
    for d in range(n):
        words = [f"w{int(rng.random() ** 3 * 200)}x" for _ in range(3 + rng.randrange(40))]
        ix.add(f"d{d}", " ".join(words))
    ix.build()
    return ix, rng


def test_block_maxscore_is_exact_and_skips_ranges():
    ix, rng = _index()
    qs = [
        " ".join(f"w{rng.randrange(80)}x" for _ in range(1 + rng.randrange(8))) for _ in range(40)
    ]
    assert ix.maxscore and not ix.block_maxscore and not ix.block_max  # defaults unchanged
    for k in (1, 10, 100):
        set_arm(ix, "exhaustive")
        want = [r[0] for r in ix.profile_batch(qs, k=k)]
        got = {}
        for arm in ARMS:
            set_arm(ix, arm)
            rows = ix.profile_batch(qs, k=k)
            assert [r[0] for r in rows] == want, (arm, k)  # same docs, same score bits
            got[arm] = rows
        ms = sum(r[2]["steps"] for r in got["maxscore"])
        bmm = sum(r[2]["steps"] for r in got["block_maxscore"])
        assert sum(r[2]["range_skips"] for r in got["maxscore"]) == 0
        if k == 10:
            assert sum(r[2]["range_skips"] for r in got["block_maxscore"]) > 0
            assert bmm < ms
    set_arm(ix, "block_maxscore")
    assert ix.maxscore and ix.block_maxscore and not ix.block_max


def test_orders_cover_every_permutation_and_split_is_stable():
    orders = round_orders(6)
    assert len(set(orders)) == 6
    for pos in range(3):
        assert {o[pos] for o in orders} == set(ARMS)
    assert round_orders(7)[6] == orders[0]
    five = ("maxscore", "maxscore+pf4", "maxscore+pf8", "maxscore+nt", "maxscore+nt+pf8")
    o5 = round_orders(10, five)
    assert len(set(o5)) == 10 and all(sorted(o) == sorted(five) for o in o5)
    for pos in range(5):
        assert [o[pos] for o in o5].count("maxscore") == 2
    qids = [f"q{i}" for i in range(100)]
    a = split_queries(qids, 1, 0.3)
    assert a == split_queries(list(reversed(qids)), 1, 0.3)
    assert sum(v == "tune" for v in a.values()) == 30


def test_summarize_ratios_per_round_and_part():
    ix, rng = _index(n=800)
    qs = [
        " ".join(f"w{rng.randrange(60)}x" for _ in range(1 + rng.randrange(5))) for _ in range(20)
    ]
    labels = ["tune"] * 6 + ["held_out"] * 14
    set_arm(ix, "exhaustive")
    ref = [r[2] for r in ix.profile_batch(qs, k=10)]
    runs = {}
    for i, arm in enumerate(ARMS):
        set_arm(ix, arm)
        rows = ix.profile_batch(qs, k=10)
        # fixed fake times: arm i takes (i + 1) ns per query in every round
        runs[(arm, 10)] = {
            "ns": [[i + 1] * len(qs)] * 2,
            "work": [r[2] for r in rows],
            "mismatch": [0] * len(qs),
        }
    rows = summarize(runs, {10: ref}, labels, round_orders(2), [10])
    by = {(r["arm"], r["part"]): r for r in rows}
    assert by[("maxscore", "held_out")]["ratio_to_maxscore_median"] == 1.0
    assert by[("block_maxscore", "held_out")]["ratio_to_maxscore_per_round"] == [2.0, 2.0]
    assert by[("block_max", "tune")]["queries"] == 6
    # two rounds: the arms in order, then rotated by one
    assert by[("block_max", "all")]["ratio_to_maxscore_by_first_arm"] == {
        "maxscore": pytest.approx(3.0),
        "block_maxscore": pytest.approx(3.0),
    }
    assert by[("block_maxscore", "held_out")]["per_query"]["range_skips"] >= 0


def test_hotspots_busy_loop_counts_queries_and_work():
    import time

    from search_engine.bench.eval_hotspots import busy

    ix, rng = _index(n=500)
    qs = [f"w{rng.randrange(40)}x w{rng.randrange(40)}x" for _ in range(70)]
    r = busy(ix, qs, 10, time.monotonic() + 0.2)
    assert r["queries"] >= 50 and r["queries"] % 50 == 0
    assert r["work"]["terms"] > 0 and r["seconds"] >= 0.2


def test_arm_modifiers_are_exact_and_do_the_same_work():
    assert parse_arm("maxscore+nt+pf8") == {"base": "maxscore", "prefetch": 8, "norm_table": True}
    for bad in ("maxscore+pf0", "maxscore+pf256", "block_max+nt", "wand", "maxscore+x"):
        with pytest.raises(ValueError):
            parse_arm(bad)
    ix, rng = _index()
    qs = [
        " ".join(f"w{rng.randrange(80)}x" for _ in range(1 + rng.randrange(8))) for _ in range(30)
    ]
    set_arm(ix, "exhaustive")
    want = [r[0] for r in ix.profile_batch(qs, k=10)]
    set_arm(ix, "maxscore")
    plain = ix.profile_batch(qs, k=10)
    for arm in ("maxscore+pf4", "maxscore+nt", "maxscore+nt+pf16", "block_maxscore+nt+pf8"):
        set_arm(ix, arm)
        rows = ix.profile_batch(qs, k=10)
        assert [r[0] for r in rows] == want, arm  # same docs, same score bits
        if arm.startswith("maxscore"):
            assert [r[2] for r in rows] == [r[2] for r in plain], arm  # same steps
    set_arm(ix, "maxscore")
    assert ix.prefetch == 0 and not ix.norm_table and ix.maxscore


def test_norm_table_cost_reports_size_and_build_time():
    ix, _ = _index(n=2000)
    assert norm_table_cost(ix, ARMS, "w1x w2x", 10) is None and ix.norm_table_bytes == 0
    t = norm_table_cost(ix, ("maxscore", "maxscore+nt+pf8"), "w1x w2x", 10)
    assert t["bytes_before_first_use"] == 0
    assert t["bytes"] == 4 * ix.num_docs == ix.norm_table_bytes and t["bytes_per_doc"] == 4
    assert t["first_query_ms"] > 0 and t["build_ms"] == pytest.approx(
        t["first_query_ms"] - t["same_query_again_ms"]
    )
    assert not ix.norm_table and ix.prefetch == 0  # back on plain MaxScore
