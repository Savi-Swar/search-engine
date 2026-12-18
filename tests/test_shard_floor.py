"""bench/shard_floor.py: the floors, the arm order, the exactness checks."""

from __future__ import annotations

import random
import struct

import pytest

from search_engine._core import InvertedIndex
from search_engine.bench import shard_floor as sf
from search_engine.bench.shard_prof import summed_stats
from search_engine.bench.xproc_scale import build_indexes


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def corpus(n: int = 600, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(80)]
    return [
        (f"d{i}", " ".join(rng.choices(words, weights=range(80, 0, -1), k=rng.randint(4, 40))))
        for i in range(n)
    ]


QUERIES = ["w1 w5 w30", "w2", "w70 w71 w3 w3", "w0 w1 w2 w3 w4 w5 w6", "w79 w60", "zz"]


@pytest.fixture(scope="module")
def layouts(tmp_path_factory) -> dict[int, list]:
    work = tmp_path_factory.mktemp("floor")
    build_indexes(corpus(), [4], work)
    return {1: [work / "whole.idx"], 4: [work / f"s4_{j}.idx" for j in range(4)]}


def test_every_arm_takes_every_position_equally_often() -> None:
    n = len(sf.ARMS)
    seen = {a: [0] * (2 * n) for a in sf.ARMS}
    for i in range(n):
        o = sf.query_order(i)
        assert o == o[::-1] and sorted(o[:n]) == sorted(sf.ARMS)
        for pos, a in enumerate(o):
            seen[a][pos] += 1
    assert all(v == [1] * (2 * n) for v in seen.values())
    assert sf.query_order(n) == sf.query_order(0)


def test_kth_needs_k_scores() -> None:
    assert sf.kth([3.0, 1.0], 3) == sf.NONE
    assert sf.kth([1.0, 5.0, 3.0, 4.0], 3) == 3.0
    assert sf.kth([2.0, 2.0, 2.0], 3) == 2.0


def test_the_term_floor_pools_a_term_over_shards_and_takes_the_best_term() -> None:
    per = [
        [("a", 1.0, [5.0, 1.0]), ("b", 1.0, [9.0])],
        [("a", 1.0, [4.0, 3.0]), ("b", 1.0, [])],
    ]
    # a pooled: 5 4 3 1 -> 3rd is 3; b pooled: 9 -> fewer than 3
    assert sf.term_floor(per, 3) == 3.0
    assert sf.term_floor(per, 1) == 9.0
    assert sf.term_floor(per, 5) == sf.NONE
    assert sf.term_floor([[], []], 1) == sf.NONE


def test_merging_maps_internal_ids_round_robin_and_breaks_ties_by_global_id() -> None:
    hits = [(0, [(1, bits(2.0)), (0, bits(1.0))]), (1, [(0, bits(2.0))]), (2, [(5, bits(3.0))])]
    # shard 0 doc 1 -> 3, shard 1 doc 0 -> 1, shard 2 doc 5 -> 17
    assert sf.merged(hits, 3, 3) == [(bits(3.0), 17), (bits(2.0), 1), (bits(2.0), 3)]


def test_floors_must_match_the_queries_and_not_be_nan(layouts) -> None:
    ix = InvertedIndex.load(str(layouts[1][0]))
    with pytest.raises(ValueError, match="2 values for 1 queries"):
        ix.profile_batch(["w1"], 3, floors=[0.0, 1.0])
    with pytest.raises(ValueError, match="NaN"):
        ix.profile_batch(["w1"], 3, floors=[float("nan")])
    ((top, _, work),) = ix.profile_batch(["w1 w2"], 3)
    ((top2, _, work2),) = ix.profile_batch(["w1 w2"], 3, floors=[float("-inf")])
    assert (top2, work2) == (top, work)


def test_term_scores_are_the_one_term_searches(layouts) -> None:
    ix = InvertedIndex.load(str(layouts[1][0]))
    rows = ix.term_top_scores("w3 w1 w3 zz", 4)
    # first-seen order, counted, an unknown term with no scores
    assert [(t, c) for t, c, _ in rows] == [("w3", 2.0), ("w1", 1.0), ("zz", 1.0)]
    assert rows[2][2] == []
    for _t, _c, scores in rows[:2]:
        assert len(scores) == 4 and scores == sorted(scores, reverse=True)
    # the w3 part of a document counts the term twice
    w1 = ix.search("w1", 4)
    assert rows[1][2] == pytest.approx([s for _, s in w1], rel=1e-6)


def test_every_floor_keeps_the_top_k_and_the_term_floor_is_below_the_oracle(layouts) -> None:
    for s, paths in layouts.items():
        stats = summed_stats(paths, QUERIES)
        ixs = [InvertedIndex.load(str(p)) for p in paths]
        floors, cache = sf.floors_for(ixs, QUERIES, 5, stats)
        assert cache["distinct_terms"] > 5
        for f in floors:
            assert f["term"] <= f["oracle"]
        known = [f for f in floors if f["term"] > sf.NONE]
        assert len(known) >= 3
        per, mism, _top = sf.exact_pass(ixs, QUERIES, 5, stats, floors, None)
        assert mism == {"term": 0, "seq": 0, "oracle": 0}
        for a in sf.FLOORED:
            assert all(x <= y for x, y in zip(per[a]["steps"], per["indep"]["steps"], strict=True))
        assert sum(per["oracle"]["steps"]) < sum(per["indep"]["steps"])
        if s == 4:
            assert sum(per["seq"]["steps"]) < sum(per["indep"]["steps"])
        block = sf.timed_block(ixs, QUERIES, 5, stats, floors, per)
        assert block["steps_off"] == 0 and block["over_indep"]["indep"] == 1.0
        assert set(block["cpu_ms_per_query"]) == set(sf.ARMS)


def test_a_floor_above_the_k_th_score_is_caught(layouts) -> None:
    paths = layouts[4]
    stats = summed_stats(paths, QUERIES)
    ixs = [InvertedIndex.load(str(p)) for p in paths]
    floors, _ = sf.floors_for(ixs, QUERIES, 5, stats)
    bad = [{**f, "oracle": f["oracle"] * 1.2} for f in floors]
    _, mism, _ = sf.exact_pass(ixs, QUERIES, 5, stats, bad, None)
    assert mism["oracle"] > 0 and mism["term"] == 0


def test_the_split_layout_matches_the_whole_index(layouts) -> None:
    whole = None
    for s in (1, 4):
        lay, top = sf.layout(layouts[s], QUERIES, 5, 1, whole)
        if s == 1:
            whole = top
            assert "whole" not in lay["mismatches"]
        else:
            assert lay["mismatches"]["whole"] == 0
        assert lay["blocks"][0]["steps_off"] == 0
    # a changed score in the whole index's top k is counted
    bad = [list(t) for t in whole]
    bad[0][0] = (bad[0][0][0] + 1, bad[0][0][1])
    lay, _ = sf.layout(layouts[4], QUERIES, 5, 0, bad)
    assert lay["mismatches"]["whole"] == 1 and lay["blocks"] == []


def fake_run() -> dict:
    def lay(s, steps, blocks):
        return {
            "shards": s,
            "steps_per_query": steps,
            "mismatches": {"term": 0, "seq": 0, "oracle": 0},
            "blocks": [
                {"over_indep": dict(zip(sf.ARMS, b, strict=True)), "steps_off": 0} for b in blocks
            ],
        }

    return {
        "layouts": [
            lay(
                1, {"indep": 100, "term": 95, "seq": 100, "oracle": 80}, [(1, 0.97, 1, 0.85, 1.01)]
            ),
            lay(
                4,
                {"indep": 130, "term": 115, "seq": 105, "oracle": 85},
                [(1, 0.90, 0.85, 0.70, 0.98), (1, 0.92, 0.83, 0.72, 1.03)],
            ),
        ]
    }


def test_the_ratios_follow_from_the_steps_and_blocks() -> None:
    r = sf.ratios(fake_run())
    assert r["4"]["steps_over_indep"]["term"] == pytest.approx(115 / 130)
    assert r["4"]["excess_removed"]["term"] == pytest.approx(0.5)
    assert r["4"]["excess_removed"]["oracle"] == pytest.approx(1.5)
    assert r["4"]["steps_over_one_shard"]["indep"] == pytest.approx(1.3)
    assert r["4"]["cpu_over_indep"]["oracle"] == pytest.approx(0.71)
    # A/A: the larger distance from one, a drop counted like a rise
    assert r["4"]["aa_noise"] == pytest.approx(0.03)
    assert r["1"]["aa_noise"] == pytest.approx(0.01)
    assert "excess_removed" not in r["1"]


def test_the_prediction_holds_the_module_s_claims_and_its_basis() -> None:
    import json

    from search_engine.bench import loadgen

    pred = json.loads((loadgen.REPO / "results/shard_floor_nq_prediction.json").read_text())
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in sf.CLAIMS
    ]
    assert pred["pushed_before_the_run"] is True
    smoke = json.loads((loadgen.REPO / pred["basis"]["smoke"]["file"]).read_text())
    assert smoke["machine"]["extension_build"] == "release"
    assert pred["basis"]["smoke"]["claims_on_smoke"] == {
        c["id"]: c["value"] for c in sf.score(smoke)
    }
    assert pred["basis"]["smoke"]["excess_removed_4"] == sf.ratios(smoke)["4"]["excess_removed"]
    known = pred["basis"]["nq_known"]
    place = json.loads((loadgen.REPO / "results/shard_place_nq.json").read_text())
    for lay in place["layouts"]:
        steps = lay["in_process"]["by_query"]["steps_per_query"]
        assert sf.SHARD_PLACE_STEPS[lay["shards"]] == steps
    assert known["split"] == pytest.approx(1.31, abs=0.005)
    # the prose numbers: excess, one warm-up, SciFact's readings
    excess = sf.SHARD_PLACE_STEPS[4] - sf.SHARD_PLACE_STEPS[1]
    text = " ".join(pred["basis"]["reasoning"])
    assert f"{round(excess):,} steps" in text and f"{round(sf.SHARD_PLACE_STEPS[1]):,}" in text
    assert round(excess / 3, -2) == 8400 and "8,400" in text
    s = pred["basis"]["smoke"]["claims_on_smoke"]
    for frag, val in [
        ("SciFact 0.72", s["oracle_steps_1"]),
        ("SciFact\n1.72", s["oracle_excess_4"]),
        ("SciFact 0.98", s["oracle_split"]),
        ("SciFact 0.41", s["term_excess_4"]),
        ("SciFact 0.92", s["seq_excess_4"]),
        ("largest gap 0.058", s["cpu_tracks_steps"]),
    ]:
        num = frag.split()[-1]
        assert frag.split()[-1] in text and f"{val:.{len(num.split('.')[1])}f}" == num
    r8 = pred["basis"]["smoke"]["steps_over_indep_8"]["term"]
    r4 = smoke["layouts"][1]["steps_per_query"]
    assert f"SciFact {r8:.2f} against {r4['term'] / r4['indep']:.2f}" in text
    assert f"{s['aa_noise_4']:.1%}" in text


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """The outcome prose's numbers, each rebuilt from the run and the outcome."""
    r = o["ratios"]
    lays = {lay["shards"]: lay for lay in run["layouts"]}
    st = {s: lay["steps_per_query"] for s, lay in lays.items()}
    sc = {s: lay["scored_per_query"] for s, lay in lays.items()}
    n = run["queries"]
    return {
        "mism": f"no top-10 mismatch over {n:,} queries, 3 floored arms and 3 layouts, "
        "and 4 and 8 shards gave the whole index's scores",
        "repeat": f"the unfloored arm repeated shard_place's {st[1]['indep']:,.0f} and "
        f"{st[4]['indep']:,.0f} steps a query to the last digit",
        "oracle4": f"took 4 shards to {st[4]['oracle']:,.0f} steps a query, "
        f"{r['4']['steps_over_one_shard']['oracle']:.3f} of one unfloored index "
        f"({r['4']['excess_removed']['oracle']:.2f} of the excess removed), at "
        f"{r['4']['cpu_over_indep']['oracle']:.3f} of the unfloored 4-shard CPU per query",
        "oracle1": f"and saved {1 - r['1']['steps_over_indep']['oracle']:.1%} of one "
        "index's own steps",
        "seq": f"removed {r['4']['excess_removed']['seq']:.2f} of the excess at 4 shards "
        f"and {r['8']['excess_removed']['seq']:.2f} at 8, at "
        f"{r['4']['cpu_over_indep']['seq']:.3f} of the CPU",
        "term": f"removed {r['4']['excess_removed']['term']:.2f} of it at 4 shards and "
        f"{r['8']['excess_removed']['term']:.2f} at 8, at "
        f"{r['4']['cpu_over_indep']['term']:.3f} of the CPU",
        "scored": f"it halved the documents scored in full ({sc[4]['indep']:,.0f} to "
        f"{sc[4]['term']:,.0f} a query at 4 shards)",
        "aa": f"within {r['4']['aa_noise']:.2%} in every block",
        "term_excess": f"{r['4']['excess_removed']['term']:.2f}",
        "term_cpu_saved": f"{1 - r['4']['cpu_over_indep']['term']:.1%}",
        "term_steps_saved": f"{1 - r['4']['steps_over_indep']['term']:.1%}",
        "oracle1_saved": f"{1 - r['1']['steps_over_indep']['oracle']:.1%}",
        "cache": f"{lays[4]['term_cache']['cpu_s']:.0f} s of CPU at 4 shards for "
        f"{lays[4]['term_cache']['distinct_terms']:,} distinct terms, computed per query here",
        "offload": "50144935829",
    }


def test_the_outcome_s_prose_numbers_follow_from_its_values() -> None:
    import json

    from search_engine.bench import loadgen

    res = loadgen.REPO / "results"
    o = json.loads((res / "shard_floor_nq_outcome.json").read_text())
    run = json.loads((res / "shard_floor_nq.json").read_text())
    prose = " ".join(o[k] for k in sf.PROSE)
    for key, frag in outcome_fragments(o, run).items():
        assert frag in prose, key
    assert (o["held"], o["of"]) == (12, 14)
    assert o["missed"] == ["term_excess_4", "term_cpu_4"]
    assert run["machine"]["extension_build"] == "release" and run["where"].startswith("GitHub")
    # the claims the prose leans on
    v = sf.claim_values(run)
    assert v["exact"] == 0 and v["steps_repeat"] == 0 and v["oracle_split"] < 1
    assert "1,723 s" in o["runs"] and run["machine"]["cpu"] in o["runs"]


def test_the_outcome_command_rescores_the_committed_run(tmp_path) -> None:
    import json
    import shutil
    import subprocess
    import sys

    from search_engine.bench import loadgen

    res = loadgen.REPO / "results"
    for name in ("shard_floor_nq.json", "shard_floor_nq_outcome.json"):
        shutil.copy(res / name, tmp_path / name)
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.shard_floor",
            "outcome",
            "shard_floor_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "12 of 14 held" in out.stdout
    assert json.loads((tmp_path / "shard_floor_nq_outcome.json").read_text()) == json.loads(
        (res / "shard_floor_nq_outcome.json").read_text()
    )


def test_a_timed_run_whose_steps_differ_is_counted(layouts) -> None:
    paths = layouts[4]
    stats = summed_stats(paths, QUERIES)
    ixs = [InvertedIndex.load(str(p)) for p in paths]
    floors, _ = sf.floors_for(ixs, QUERIES, 5, stats)
    per, _, _ = sf.exact_pass(ixs, QUERIES, 5, stats, floors, None)
    per["indep"]["steps"][0] += 1
    # indep and indep2 each run twice against indep's count
    assert sf.timed_block(ixs, QUERIES, 5, stats, floors, per)["steps_off"] == 4


def test_a_drop_in_the_a_a_arm_counts_as_noise() -> None:
    run = fake_run()
    run["layouts"][1]["blocks"][1]["over_indep"]["indep2"] = 0.96
    assert sf.ratios(run)["4"]["aa_noise"] == pytest.approx(0.04)


def test_a_value_exactly_at_its_bound_holds(monkeypatch) -> None:
    monkeypatch.setattr(sf, "claim_values", lambda run: {c[0]: c[3] for c in sf.CLAIMS})
    scored = sf.score({})
    assert {c["op"] for c in scored} == {"eq", "ge", "le"}
    assert all(c["held"] for c in scored)


def test_a_block_s_off_steps_reach_the_score() -> None:
    run = fake_run()
    run["layouts"][1]["blocks"][1]["steps_off"] = 3
    assert sf.ratios(run)["4"]["steps_off"] == 3
    assert sf.ratios(run)["1"]["steps_off"] == 0


def test_cpu_per_query_is_the_mean_over_both_runs_of_an_arm(monkeypatch) -> None:
    calls: list[str] = []

    def fake(ixs, q, k, stats, arm, floors):
        calls.append(arm)
        return {
            "steps": 7,
            "scored": 1,
            "cpu_ns": 1_000_000,
            "cpu_by_shard": [1_000_000],
            "top": [],
        }

    monkeypatch.setattr(sf, "search", fake)
    queries = ["a", "b", "c"]
    steps = {a: {"steps": [7] * 3} for a in sf.ARMS[:-1]}
    b = sf.timed_block([], queries, 5, None, [{}] * 3, steps)
    # one untimed run and two of each arm per query
    assert len(calls) == 3 * (1 + 2 * len(sf.ARMS))
    assert b["cpu_ms_per_query"] == {a: 1.0 for a in sf.ARMS}
    assert b["steps_off"] == 0


def test_each_query_in_a_batch_takes_its_own_floor(layouts) -> None:
    ix = InvertedIndex.load(str(layouts[1][0]))
    saved = []
    for q in QUERIES:
        ((top, _, w),) = ix.profile_batch([q], 5)
        if len(top) == 5:
            kth = sf.as_f32(top[4][1])
            ((_, _, wf),) = ix.profile_batch([q], 5, floors=[kth])
            if wf["steps"] < w["steps"]:
                saved.append((q, kth, w["steps"], wf["steps"]))
    assert len(saved) >= 2
    (q1, f1, s1, s1f), (q2, f2, s2, s2f) = saved[:2]
    rows = ix.profile_batch([q1, q2], 5, floors=[sf.NONE, f2])
    assert [r[2]["steps"] for r in rows] == [s1, s2f]
    rows = ix.profile_batch([q1, q2], 5, floors=[f1, sf.NONE])
    assert [r[2]["steps"] for r in rows] == [s1f, s2]
