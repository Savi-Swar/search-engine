"""bench/shard50m: the sharded 50M run's plan, build, order and scoring."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

import pytest
from test_marco_v2_scale import FILES, PER_FILE, make_tar, pid, write_queries

from search_engine import InvertedIndex
from search_engine.bench import evaluator_ab, shard50m, util
from search_engine.bench.marco_v2_scale import fetch_member, iter_passages, members
from search_engine.bench.shard50m import (
    CLAIMS,
    build_shard,
    pass_order,
    pct,
    plan_ranges,
    score,
    summarize_pass,
    values,
)


def _files(names: list[str]) -> list[dict]:
    return [{"name": n, "offset": 0, "size": 1} for n in names]


def _plan_view(plan: list[list[dict]]) -> list[list[tuple]]:
    return [[(s["member"]["name"], s["skip"], s["take"], s["to_end"]) for s in p] for p in plan]


def test_plan_cuts_the_stream_into_equal_contiguous_ranges() -> None:
    files = _files(["a", "b", "c"])
    plan = plan_ranges(files, {"a": 40, "b": 40, "c": 40}, 4, 100)
    assert _plan_view(plan) == [
        [("a", 0, 25, False)],
        [("a", 25, 15, True), ("b", 0, 10, False)],
        [("b", 10, 25, False)],
        [("b", 35, 5, True), ("c", 0, 20, False)],
    ]
    # a range ending exactly at a member's end reads it to the end
    assert _plan_view(plan_ranges(files, {"a": 40, "b": 40}, 2, 80)) == [
        [("a", 0, 40, True)],
        [("b", 0, 40, True)],
    ]


def test_plan_refuses_uneven_shards_and_too_few_passages() -> None:
    files = _files(["a", "b"])
    with pytest.raises(ValueError, match="equal shards"):
        plan_ranges(files, {"a": 40, "b": 40}, 3, 80)
    with pytest.raises(ValueError, match="under 100"):
        plan_ranges(files, {"a": 40, "b": 40}, 4, 100)
    with pytest.raises(ValueError, match="under 80"):
        plan_ranges(files, {"a": 40}, 2, 80)  # b is not counted


def _build(tmp_path: Path, counts: dict[str, int], shards: int, total: int, part: int):
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    table = members(tar)
    plan = plan_ranges(table, counts, shards, total)
    work = tmp_path / "work"
    return [
        build_shard(j, plan[j], str(tar), str(tmp_path / "data"), str(work), part)
        for j in range(shards)
    ]


def test_parallel_ranges_merge_to_the_serial_build_byte_for_byte(tmp_path: Path) -> None:
    counts = {f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)}
    total = FILES * PER_FILE
    workers = _build(tmp_path, counts, 4, total, 10)
    tar = tmp_path / "v2.tar"
    assert [w["docs"] for w in workers] == [total // 4] * 4
    assert [len(w["parts"]) for w in workers] == [3] * 4
    whole = tmp_path / "whole.idx"
    InvertedIndex.merge_files([p for w in workers for p in w["parts"]], str(whole))
    one = InvertedIndex()
    paths = [fetch_member(tar, m, tmp_path / "serial" / m["name"]) for m in members(tar)]
    for doc_id, text in iter_passages(iter(paths), 0, {}):
        one.add(doc_id, text)
    one.build()
    serial = tmp_path / "serial.idx"
    one.save(str(serial), packed=True)
    assert whole.read_bytes() == serial.read_bytes()
    # shard 1 holds passages 30..59: the end of file 0 and the start of file 1
    s1 = tmp_path / "s1.idx"
    InvertedIndex.merge_files(workers[1]["parts"], str(s1))
    ix = InvertedIndex.load(str(s1))
    assert ix.contains(pid(0, 30)) and ix.contains(pid(1, 19))
    assert not ix.contains(pid(0, 29)) and not ix.contains(pid(1, 20))
    assert workers[1]["members"] == [
        {"name": "msmarco_passage_00.gz", "skip": 30, "take": 10, "lines": 40},
        {"name": "msmarco_passage_01.gz", "skip": 0, "take": 20, "lines": 20},
    ]
    # every member was deleted once read
    assert not any((tmp_path / "data").rglob("*.gz"))


def test_a_member_with_another_count_stops_the_build(tmp_path: Path) -> None:
    counts = {f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)}
    counts["msmarco_passage_00.gz"] = PER_FILE - 1  # the file holds one more
    with pytest.raises(ValueError, match=r"msmarco_passage_00\.gz"):
        _build(tmp_path, counts, 2, 2 * (PER_FILE - 1) + 2, 10)


def test_pass_order_mirrors_and_rotates() -> None:
    assert pass_order(0) == ["W", "S1", "S2", "S2", "S1", "W"]
    assert pass_order(1) == ["S1", "S2", "W", "W", "S2", "S1"]
    assert pass_order(2) == ["S2", "W", "S1", "S1", "W", "S2"]
    assert pass_order(3) == pass_order(0)
    for i in range(6):
        o = pass_order(i)
        assert sorted(o) == sorted(shard50m.ARMS * 2) and o == o[::-1]


def test_pct_is_nearest_rank() -> None:
    xs = [float(x) for x in range(1, 201)]
    assert pct(xs, 99) == 198.0 and pct(xs, 50) == 100.0 and pct(xs, 99.9) == 200.0
    assert pct([5.0], 99) == 5.0


def _run(s1_p99: float = 40.0) -> dict:
    """A synthetic run: 200 queries; W takes 2x, S2 1.25x S1; S1's slowest
    two queries set its p99."""
    n = 200
    s1 = [10.0] * (n - 3) + [s1_p99 - 1, s1_p99, s1_p99 + 5]
    ms = {
        "W": [[2 * x, 2 * x] for x in s1],
        "S1": [[x, x] for x in s1],
        "S2": [[1.25 * x, 1.25 * x] for x in s1],
    }
    oc = summarize_pass(ms)
    zero = {"S1": 0, "S2": 0}
    oc["check"] = {
        "identical_to_w": {"S1": n, "S2": n},
        "not_equal_to_w": dict(zero),
        "w_identical_to_in_process": n,
        "w_not_equal_to_in_process": 0,
        "not_200": 0,
    }
    oc["major_faults"] = 0
    return {
        "limit": 50_000_000,
        "shards": 4,
        "shard_docs": [12_500_000] * 4,
        "queries": {"dev": 3903, "dev2": 4281},
        "one_client": oc,
        "phases": {"build": {"wall_s": 500.0}},
    }


def test_summary_and_values_of_a_synthetic_run() -> None:
    r = _run()
    oc = r["one_client"]
    assert oc["arms"]["S1"]["p99_ms"] == 39.0  # rank 198 of 200
    assert oc["paired"]["S1"]["median_ratio_to_w"] == 0.5
    v = values(r)
    assert v["s1_p99_ms"] == 39.0 and v["w_p99_ms"] == 78.0
    assert v["s1_over_w_p99"] == 0.5 and v["s2_over_s1_p99"] == 1.25
    assert v["p99_repeat"] == 0 and v["exact"] == 0 and v["shard_docs"] == 0
    assert all(c["held"] for c in score(r))


@pytest.mark.parametrize("claim", [c[0] for c in CLAIMS])
def test_each_claim_fails_past_its_bound(claim: str) -> None:
    r = _run()
    oc = r["one_client"]
    if claim == "exact":
        oc["check"]["not_equal_to_w"]["S2"] = 1
    elif claim == "queries":
        r["queries"]["dev"] -= 1
    elif claim == "shard_docs":
        r["shard_docs"][3] += 1
    elif claim == "s1_p99_ms":
        r = _run(s1_p99=51.0)
        r["one_client"]["arms"]["W"]["p99_ms"] = 130.0
        r["one_client"]["paired"]["S1"]["p99_ratio_to_w"] = 0.25
    elif claim == "s1_over_w_p99":
        oc["paired"]["S1"]["p99_ratio_to_w"] = 0.66
    elif claim == "s1_over_w_median_paired":
        oc["paired"]["S1"]["median_ratio_to_w"] = 0.71
    elif claim == "w_p99_ms":
        oc["arms"]["W"]["p99_ms"] = 140.5
    elif claim == "s2_over_s1_p99":
        oc["arms"]["S2"]["p99_ms"] = 38.0
    elif claim == "p99_repeat":
        oc["arms"]["S1"]["p99_first_ms"] = 1.11 * oc["arms"]["S1"]["p99_second_ms"]
    elif claim == "major_faults":
        oc["major_faults"] = 101
    elif claim == "build_wall_s":
        r["phases"]["build"]["wall_s"] = 700.5
    failed = [c["id"] for c in score(r) if not c["held"]]
    assert failed == [claim]


@pytest.mark.parametrize(
    ("claim", "change"),
    [
        # every term of exact counts on its own
        ("exact", lambda r: r["one_client"]["check"].update(not_200=1)),
        ("exact", lambda r: r["one_client"]["check"].update(w_not_equal_to_in_process=1)),
        # one shard a passage over and one under do not cancel
        (
            "shard_docs",
            lambda r: r.update(shard_docs=[12_500_001, 12_499_999, 12_500_000, 12_500_000]),
        ),
        # a first-timing p99 below the second's counts as much as one above it
        (
            "p99_repeat",
            lambda r: r["one_client"]["arms"]["S1"].update(
                p99_first_ms=0.85 * r["one_client"]["arms"]["S1"]["p99_second_ms"]
            ),
        ),
    ],
)
def test_each_part_of_a_claim_counts_on_its_own(claim: str, change) -> None:
    r = _run()
    change(r)
    assert [c["id"] for c in score(r) if not c["held"]] == [claim]


def test_the_runs_one_client_summary_is_summarize_pass_of_its_raw_times() -> None:
    r = json.loads((util.RESULTS_DIR / "shard50m.json").read_text())
    with gzip.open(util.RESULTS_DIR / "shard50m_raw.json.gz", "rt") as f:
        raw = json.load(f)
    again = summarize_pass(raw["ms"])
    assert again["arms"] == r["one_client"]["arms"]
    assert again["paired"] == r["one_client"]["paired"]
    assert {a: len(v) for a, v in raw["ms"].items()} == {a: 5777 for a in shard50m.ARMS}


def test_unknown_faults_fail_their_claim() -> None:
    r = _run()
    r["one_client"]["major_faults"] = None
    assert [c["id"] for c in score(r) if not c["held"]] == ["major_faults"]


def test_outcome_refuses_a_prediction_with_other_claims(tmp_path: Path) -> None:
    claims = [{"id": c, "what": w, "op": op, "bound": b} for c, w, op, b in CLAIMS]
    claims[3]["bound"] = 60.0
    (tmp_path / "shard50m_prediction.json").write_text(json.dumps({"claims": claims}))
    (tmp_path / "shard50m.json").write_text(json.dumps(_run()))
    with pytest.raises(ValueError, match="CLAIMS"):
        shard50m.outcome(tmp_path)
    claims[3]["bound"] = 50.0
    (tmp_path / "shard50m_prediction.json").write_text(json.dumps({"claims": claims}))
    (tmp_path / "shard50m_outcome.json").write_text(json.dumps({"reading": "kept"}))
    o = shard50m.outcome(tmp_path)
    assert (o["held"], o["of"], o["reading"]) == (len(CLAIMS), len(CLAIMS), "kept")


def _built() -> bool:
    try:
        shard50m.shard_binary(), shard50m.coordinator_binary()
        from search_engine.bench.loadgen import binary as loadgen_binary

        loadgen_binary()
    except (FileNotFoundError, OSError):
        return False
    return True


@pytest.mark.skipif(not _built(), reason="se-shard, se-coordinator and se-loadgen not built")
def test_a_small_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evaluator_ab, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    write_queries(tmp_path / "q")
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps({f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)}))
    args = argparse.Namespace(
        limit=FILES * PER_FILE,
        shards=4,
        part_docs=10,
        tar=tar,
        counts=counts,
        data_root=tmp_path / "data",
        queries_root=tmp_path / "q",
        queries_dir=tmp_path / "q",
        work_dir=tmp_path / "work",
        k=10,
        max_queries=None,
        shard_threads=1,
        warm_threads=2,
        save_every=2,
        clients=[2],
        rounds=1,
        seconds=0.5,
        warmup=0.1,
        gen_threads=1,
        keep=False,
        out="shard50m_e2e",
    )
    r = shard50m.run(args)
    assert r["phase"] == "done" and r["shard_docs"] == [30] * 4
    assert r["queries"] == {"dev": 3, "dev2": 2}
    oc = r["one_client"]
    assert oc["done"] == 5 and oc["check"]["not_200"] == 0
    assert oc["check"]["w_not_equal_to_in_process"] == 0
    assert oc["check"]["not_equal_to_w"] == {"S1": 0, "S2": 0}
    assert r["servers_started"]["lead"] == {"W": False, "S1": False, "S2": True}
    assert {x["arm"] for x in r["loaded"]} == set(shard50m.ARMS)
    assert all(x["errors"] == 0 for x in r["loaded"])
    v = values(copy.deepcopy({**r, "limit": 120}))
    assert v["exact"] == 0 and v["shard_docs"] == 0
    assert (tmp_path / "results" / "shard50m_e2e.json").exists()
    assert not (tmp_path / "work").exists()


def test_the_prediction_is_the_scorers_claims_and_its_basis_the_committed_runs() -> None:
    def j(name: str) -> dict:
        return json.loads((util.RESULTS_DIR / f"{name}.json").read_text())

    pred = j("shard50m_prediction")
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in CLAIMS
    ]
    b = pred["basis"]
    base = "maxscore+nt+pf8"
    assert sorted(b["in_process_one_client_p99_ms"].values()) == sorted(
        j(n)["values"]["arms"][base]["one_client_p99_ms"]
        for n in ("marco_v2_ranges_outcome", "marco_v2_ranges2_outcome")
    )
    r2 = j("marco_v2_ranges2_outcome")["ranges_over_base"]
    assert b["two_ranges_over_base_one_client_p99"] == r2["one_client_p99_ms"]
    assert b["two_ranges_one_client_cpu_ratio"] == r2["one_client_cpu_ms_per_query"]
    place = {c["id"]: c["value"] for c in j("shard_place_nq_outcome")["claims"]}
    assert b["four_shards_cpu_over_one_no_overlap"] == place["split_one_1"]
    scale = j("marco_v2_scale")
    assert b["serial_parts_build_s"] == scale["phases"]["parts"]["wall_s"]
    assert b["whole_file_bytes"] == scale["index"]["file_bytes"]
    m = pred["model"]
    assert m["per_shard_work_of_whole"] == b["four_shards_cpu_over_one_no_overlap"] / 4
    assert m["s1_over_w_p99_estimate"] == m["per_shard_work_of_whole"] / 0.6
    # the plan's counts table is the committed run's: 25 members of 2,000,000
    counts = shard50m.file_counts(util.RESULTS_DIR / "marco_v2_scale.json")
    assert len(counts) == 25 and set(counts.values()) == {2_000_000}


def test_the_outcome_is_the_score_of_the_committed_run() -> None:
    r = json.loads((util.RESULTS_DIR / "shard50m.json").read_text())
    o = json.loads((util.RESULTS_DIR / "shard50m_outcome.json").read_text())
    claims = score(r)
    assert o["claims"] == claims
    assert (o["held"], o["of"]) == (sum(c["held"] for c in claims), len(claims))
    assert r["phase"] == "done" and r["machine"]["extension_build"] == "release"
    assert o["run"]["cpu"] == r["machine"]["cpu"]


def outcome_fragments() -> list[str]:
    """Every number in the outcome's reading, disclosure and decision, rebuilt
    from the run and the prediction."""
    r = json.loads((util.RESULTS_DIR / "shard50m.json").read_text())
    p = json.loads((util.RESULTS_DIR / "shard50m_prediction.json").read_text())
    oc = r["one_client"]
    a, pr, ld = oc["arms"], oc["paired"], r["loaded_summary"]
    n = sum(r["queries"].values())
    lo, hi = p["model"]["s1_p99_ms_estimate_range"]
    base = [
        json.loads((util.RESULTS_DIR / f"{b}.json").read_text())["queries"]
        for b in ("marco_v2_cost", "marco_v2_ranges", "marco_v2_ranges2")
    ]
    assert base[0] == base[1] == base[2]
    every = sum(base[0].values())
    return [
        f"a p99 of {a['S1']['p99_ms']:.1f} ms against {a['W']['p99_ms']:.1f} ms",
        f"{pr['S1']['p99_ratio_to_w']:.3f} of it, over {n:,} queries",
        f"misses the 50 ms target by {a['S1']['p99_ms'] - 50:.1f} ms",
        f"({lo:.0f} to {hi:.0f} ms, {p['model']['s1_over_w_p99_estimate']:.2f} of W's)",
        f"took {pr['S1']['median_ratio_to_w']:.3f} of its whole-index time",
        f"(p50 {a['S1']['p50_ms']:.2f} against {a['W']['p50_ms']:.2f} ms)",
        f"p99 {a['S2']['p99_ms']:.1f} ms, {a['S2']['p99_ms'] / a['S1']['p99_ms']:.2f} times S1's",
        f"S2 served {ld['S2']['4']['qps']:.0f} q/s with a p99 of {ld['S2']['4']['p99_ms']:.0f} ms",
        f"W {ld['W']['4']['qps']:.0f} q/s and {ld['W']['4']['p99_ms']:.0f} ms",
        f"S1 {ld['S1']['4']['qps']:.0f} q/s and {ld['S1']['4']['p99_ms']:.0f} ms",
        f"took {r['phases']['build']['wall_s']:.0f} s against the serial build's "
        f"{p['basis']['serial_parts_build_s']:,.0f} s",
        f"the servers took {oc['major_faults']} major faults",
        f"the harness keeps those with a judged passage in the prefix, {n:,} "
        f"({r['queries']['dev']:,} dev and {r['queries']['dev2']:,} dev2",
        f"S1's one-client p99 is {a['S1']['p99_ms']:.1f} ms on the kept {n:,} queries",
        f"time every dev and dev2 query, {every:,}, while the harness",
        f"The full {every:,} were not timed",
    ]


def test_the_outcome_reading_matches_the_run() -> None:
    o = json.loads((util.RESULTS_DIR / "shard50m_outcome.json").read_text())
    text = " ".join([o["reading"], *o["disclosures"], o["decision"]])
    missing = [x for x in outcome_fragments() if x not in text]
    assert missing == [], missing
    # the kept set is marco_v2_scale's, so the index holds the same judged passages
    r = json.loads((util.RESULTS_DIR / "shard50m.json").read_text())
    scale = json.loads((util.RESULTS_DIR / "marco_v2_scale.json").read_text())
    assert r["queries"] == {s: scale["retrieval"][s]["kept"] for s in ("dev", "dev2")}
    assert r["whole"]["file_bytes"] == scale["index"]["file_bytes"]
