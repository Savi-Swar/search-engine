"""bench/shard_lead.py and the lead arm of shard_floor's harness."""

from __future__ import annotations

import statistics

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


def test_the_prediction_holds_the_module_s_claims_and_its_basis() -> None:
    import json

    from search_engine.bench import loadgen

    res = loadgen.REPO / "results"
    pred = json.loads((res / "shard_lead_nq_prediction.json").read_text())
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in sl.CLAIMS
    ]
    assert pred["pushed_before_the_run"] is True
    smoke = json.loads((res / "shard_lead_smoke.json").read_text())
    fsm = json.loads((res / "shard_floor_smoke.json").read_text())
    assert smoke["machine"]["extension_build"] == "release"
    b = pred["basis"]
    assert b["smoke"]["claims_on_smoke"] == sl.claim_values(smoke, fsm)
    assert b["smoke"]["claims_on_smoke"]["repeat_floor"] == 0
    r = sl.ratios(smoke)
    assert b["smoke"]["excess_removed_4"] == r["4"]["excess_removed"]
    nqf = json.loads((res / "shard_floor_nq_outcome.json").read_text())
    assert b["nq_shard_floor"]["excess_removed_4"] == nqf["ratios"]["4"]["excess_removed"]
    text = " ".join(b["reasoning"])
    lead4, seq4 = r["4"]["excess_removed"]["lead"], r["4"]["excess_removed"]["seq"]
    nq_seq4 = nqf["ratios"]["4"]["excess_removed"]["seq"]
    for frag in (
        f"removed {lead4:.2f} of the 4-shard",
        f"removed {seq4:.2f}, about {lead4 / seq4:.2f}",
        f"NQ seq removed {nq_seq4:.2f}",
        f"about {nq_seq4 * lead4 / seq4:.2f}",
        f"SciFact {r['8']['excess_removed']['lead']:.2f} at 8 against {lead4:.2f} at 4",
        f"(SciFact {r['4']['cpu_over_indep']['lead']:.2f})",
        f"SciFact {r['4']['critical_over_indep']['lead']:.2f} at 4, "
        f"{r['8']['critical_over_indep']['lead']:.2f} at 8",
        f"(SciFact {r['8']['critical_aa_noise']:.1%} at 8)",
        f"within {nqf['ratios']['4']['aa_noise']:.2%}",
    ):
        assert frag in text, frag
    gaps = [
        abs(nqf["ratios"]["4"]["cpu_over_indep"][a] - nqf["ratios"]["4"]["steps_over_indep"][a])
        for a in ("term", "seq", "oracle")
    ]
    assert f"largest gap {max(gaps):.3f}" in text


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """The outcome prose's numbers, each rebuilt from the run and the outcome."""
    r = o["ratios"]
    lays = {lay["shards"]: lay for lay in run["layouts"]}

    def ms(s: int, key: str, a: str) -> float:
        return statistics.median(b[key][a] for b in lays[s]["blocks"])

    return {
        "exact": f"no top-10 mismatch over {run['queries']:,} queries, 3 floored arms and "
        "3 layouts, and indep, seq and oracle repeated shard_floor's NQ step counts exactly",
        "lead4": f"removed {r['4']['excess_removed']['lead']:.2f} of the 4-shard split's "
        f"excess steps and {r['8']['excess_removed']['lead']:.2f} of the 8-shard one's, at "
        f"{r['4']['cpu_over_indep']['lead']:.3f} and {r['8']['cpu_over_indep']['lead']:.3f} "
        "of the unfloored CPU per query",
        "seq": f"sequential shards {r['4']['excess_removed']['seq']:.2f} and "
        f"{r['8']['excess_removed']['seq']:.2f}",
        "crit": f"{r['4']['critical_over_indep']['lead']:.2f} times the unfloored layout's "
        f"at 4 shards ({ms(4, 'critical_ms_per_query', 'indep'):.2f} to "
        f"{ms(4, 'critical_ms_per_query', 'lead'):.2f} ms of CPU) and "
        f"{r['8']['critical_over_indep']['lead']:.2f} at 8",
        "seqcrit": f"{r['4']['critical_over_indep']['seq']:.2f} and "
        f"{r['8']['critical_over_indep']['seq']:.2f} for sequential shards",
        "aa": f"within {max(r[s]['cpu_aa_noise'] for s in ('4', '8')):.2%} on total CPU and "
        f"{max(r[s]['critical_aa_noise'] for s in ('4', '8')):.2%} on the critical path",
        "offload": "50313036076",
        "failed": "50312062446",
    }


def test_the_outcome_s_prose_numbers_follow_from_its_values() -> None:
    import json

    from search_engine.bench import loadgen

    res = loadgen.REPO / "results"
    o = json.loads((res / "shard_lead_nq_outcome.json").read_text())
    run = json.loads((res / "shard_lead_nq.json").read_text())
    prose = " ".join(o[k] for k in sl.PROSE)
    for key, frag in outcome_fragments(o, run).items():
        assert frag in prose, key
    assert (o["held"], o["of"], o["missed"]) == (11, 11, [])
    assert run["machine"]["extension_build"] == "release" and run["where"].startswith("GitHub")
    assert "1,519 s" in o["runs"] and run["machine"]["cpu"] in o["runs"]


def test_the_outcome_command_rescores_the_committed_run(tmp_path) -> None:
    import json
    import shutil
    import subprocess
    import sys

    from search_engine.bench import loadgen

    res = loadgen.REPO / "results"
    for name in ("shard_lead_nq.json", "shard_lead_nq_outcome.json"):
        shutil.copy(res / name, tmp_path / name)
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.shard_lead",
            "outcome",
            "shard_lead_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "11 of 11 held" in out.stdout
    assert json.loads((tmp_path / "shard_lead_nq_outcome.json").read_text()) == json.loads(
        (res / "shard_lead_nq_outcome.json").read_text()
    )


def test_a_block_s_critical_path_takes_each_arm_s_rounds(monkeypatch) -> None:
    def fake(ixs, q, k, stats, arm, floors):
        return {
            "steps": 7,
            "scored": 1,
            "cpu_ns": 6_000_000,
            "cpu_by_shard": [1_000_000, 2_000_000, 3_000_000],
            "top": [],
        }

    monkeypatch.setattr(sf, "search", fake)
    steps = {a: {"steps": [7, 7]} for a in sl.ARMS[:-1]}
    b = sf.timed_block([], ["a", "b"], 5, None, [{}, {}], steps, sl.ARMS)
    assert b["cpu_ms_per_query"] == {a: 6.0 for a in sl.ARMS}
    assert b["critical_ms_per_query"] == {
        "indep": 3.0,
        "lead": 4.0,
        "seq": 6.0,
        "oracle": 3.0,
        "indep2": 3.0,
    }
    assert b["critical_over_indep"]["lead"] == pytest.approx(4 / 3)


def test_the_repeat_claim_adds_distances_both_ways() -> None:
    import copy
    import json

    from search_engine.bench import loadgen

    run = json.loads((loadgen.REPO / "results/shard_lead_nq.json").read_text())
    floor = {
        "layouts": [
            {"shards": lay["shards"], "steps_per_query": dict(lay["steps_per_query"])}
            for lay in copy.deepcopy(run)["layouts"]
        ]
    }
    assert sl.claim_values(run, floor)["repeat_floor"] == 0
    floor["layouts"][1]["steps_per_query"]["seq"] += 1
    floor["layouts"][2]["steps_per_query"]["oracle"] -= 1
    assert sl.claim_values(run, floor)["repeat_floor"] == 2


def test_a_value_exactly_at_its_bound_holds(monkeypatch) -> None:
    monkeypatch.setattr(sl, "claim_values", lambda run: {c[0]: c[3] for c in sl.CLAIMS})
    scored = sl.score({})
    assert {c["op"] for c in scored} == {"eq", "ge", "le"}
    assert all(c["held"] for c in scored)


def _nq_run() -> dict:
    import json

    from search_engine.bench import loadgen

    return json.loads((loadgen.REPO / "results/shard_lead_nq.json").read_text())


def _held(scored: list[dict], cid: str) -> bool:
    return next(c["held"] for c in scored if c["id"] == cid)


def test_a_mismatch_in_any_floored_arm_of_any_layout_breaks_exact() -> None:
    import copy

    run = _nq_run()
    assert _held(sl.score(run), "exact")
    arms = set()
    for i, lay in enumerate(run["layouts"]):
        for arm in lay["mismatches"]:
            arms.add(arm)
            bad = copy.deepcopy(run)
            bad["layouts"][i]["mismatches"][arm] = 1
            assert sl.claim_values(bad)["exact"] == 1, (lay["shards"], arm)
            assert not _held(sl.score(bad), "exact"), (lay["shards"], arm)
    assert arms == {"lead", "seq", "oracle", "whole"}
    assert sorted(lay["shards"] for lay in run["layouts"]) == [1, 4, 8]


def test_a_steps_drift_at_any_layout_breaks_the_repeat_claim(monkeypatch) -> None:
    import copy

    run = _nq_run()
    floor = {
        "layouts": [
            {"shards": lay["shards"], "steps_per_query": dict(lay["steps_per_query"])}
            for lay in run["layouts"]
        ]
    }
    orig = sl.claim_values
    assert orig(run, floor)["repeat_floor"] == 0
    for i, lay in enumerate(floor["layouts"]):
        for arm in ("indep", "seq", "oracle"):
            moved = copy.deepcopy(floor)
            moved["layouts"][i]["steps_per_query"][arm] += 0.5
            assert orig(run, moved)["repeat_floor"] == 0.5, (lay["shards"], arm)
            monkeypatch.setattr(sl, "claim_values", lambda r, m=moved: orig(r, m))
            assert not _held(sl.score(run), "repeat_floor"), (lay["shards"], arm)
            monkeypatch.setattr(sl, "claim_values", orig)
