"""Index format version 3 from Python (save, load, pack, unpack), and
bench/packed_ab.py: its summaries on times written by hand, the claim
scorer, the offline converter, and one whole run on a small corpus."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
from test_index_scale import corpus, write_beir

from search_engine import InvertedIndex
from search_engine.bench import packed_ab
from search_engine.bench.packed_ab import (
    claim_held,
    claim_values,
    compare,
    convert,
    default_format,
    outcome,
    paired_summary,
    raw_path,
    round_leaders,
    rounds_summary,
    score_claims,
    sizes,
)
from search_engine.upgrade_index import file_version, upgrade

PREDICTION = json.loads(
    (Path(__file__).parent.parent / "results" / "packed_postings_prediction.json").read_text()
)
PLAN = json.loads((Path(__file__).parent.parent / "results" / "packed_v3_plan.json").read_text())


def _index(n: int = 4000, seed: int = 3) -> tuple[InvertedIndex, list[str]]:
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(250)]
    weights = [1 / (i + 1) for i in range(250)]
    ix = InvertedIndex()
    for d in range(n):
        ix.add(f"d{d}", " ".join(rng.choices(words, weights=weights, k=rng.randint(5, 60))))
    ix.build()
    queries = [" ".join(rng.choices(words, k=rng.randint(1, 5))) for _ in range(150)]
    return ix, queries


# ------------------------------------------------------- the format, from Python


def test_a_version_3_file_is_smaller_mapped_and_answers_the_same(tmp_path: Path) -> None:
    ix, queries = _index()
    v2, v3 = tmp_path / "raw.idx", tmp_path / "packed.idx"
    ix.save(str(v2))
    ix.save(str(v3), packed=True)
    assert (file_version(v2), file_version(v3)) == (2, 3)
    assert not ix.is_packed, "saving packed does not change the index"
    assert v3.stat().st_size < 0.6 * v2.stat().st_size
    a, b = InvertedIndex.load(str(v2)), InvertedIndex.load(str(v3))
    assert (a.is_packed, b.is_packed) == (False, True)
    assert b.is_mapped and b.heap_bytes == 0
    assert (b.num_docs, b.num_terms, b.num_postings) == (a.num_docs, a.num_terms, a.num_postings)
    for evaluator in ("maxscore", "block_max", "exhaustive"):
        for x in (a, b):
            x.maxscore, x.block_max = evaluator == "maxscore", evaluator == "block_max"
        pa, pb = a.profile_batch(queries, k=10), b.profile_batch(queries, k=10)
        # internal doc ids and score bits, then the work counters
        assert [p[0] for p in pa] == [p[0] for p in pb], evaluator
        assert [p[2] for p in pa] == [p[2] for p in pb], evaluator
    assert a.search(queries[0], 5) == b.search(queries[0], 5) == ix.search(queries[0], 5)
    assert a.search_batch(queries, k=7) == b.search_batch(queries, k=7)
    # the packed postings are exactly what the estimate counted
    est, s3 = ix.packed_estimate(128), dict(b.section_bytes())
    assert s3["packed_bytes"] == est["doc_bytes"] + est["tf_bytes"]
    assert s3["packed_widths"] == 2 * est["blocks"]
    assert "docs" not in s3 and "tfs" not in s3


def test_save_writes_the_format_the_index_is_held_in_unless_told(tmp_path: Path) -> None:
    ix, queries = _index(1500)
    raw_bytes, packed_bytes = ix.to_bytes(), ix.to_bytes(packed=True)
    assert raw_bytes[4:8] == (2).to_bytes(4, "little")
    assert packed_bytes[4:8] == (3).to_bytes(4, "little")
    want = ix.search_batch(queries, k=10)
    ix.pack()
    assert ix.is_packed
    ix.pack()  # nothing to do
    assert ix.search_batch(queries, k=10) == want
    assert ix.to_bytes() == packed_bytes
    assert ix.to_bytes(packed=False) == raw_bytes
    path = tmp_path / "held.idx"
    ix.save(str(path))
    assert path.read_bytes() == packed_bytes
    ix.save(str(path), packed=False)
    assert path.read_bytes() == raw_bytes
    back = InvertedIndex.from_bytes(packed_bytes)
    assert back.is_packed and back.search_batch(queries, k=10) == want
    ix.unpack()
    assert not ix.is_packed and ix.to_bytes() == raw_bytes
    assert ix.search_batch(queries, k=10) == want


def test_a_packed_index_keeps_its_answers_at_another_block_size_and_with_deletes() -> None:
    ix, queries = _index(2000)
    want = ix.search_batch(queries, k=10)
    ix.pack()
    ix.block_size = 16
    assert ix.is_packed and ix.block_size == 16
    assert ix.search_batch(queries, k=10) == want
    raw, _ = _index(2000)
    for x in (ix, raw):
        for d in range(0, 2000, 3):
            x.delete(f"d{d}")
    assert ix.search_batch(queries, k=10) == raw.search_batch(queries, k=10) != want


def test_pack_needs_a_built_index() -> None:
    ix = InvertedIndex()
    ix.add("a", "b")
    for call in (ix.pack, ix.unpack, lambda: ix.is_packed):
        with pytest.raises(ValueError, match="build"):
            call()


def test_a_damaged_version_3_file_does_not_load(tmp_path: Path) -> None:
    ix, _ = _index(800)
    good = ix.to_bytes(packed=True)
    path = tmp_path / "bad.idx"
    for cut in (7, 15, 16, len(good) // 2, len(good) - 8):
        path.write_bytes(good[:cut])
        with pytest.raises((ValueError, OSError)):
            InvertedIndex.load(str(path))
    with pytest.raises(ValueError):
        InvertedIndex.from_bytes(good + b"\0" * 8)
    assert InvertedIndex.from_bytes(good).num_docs == 800


def test_upgrade_leaves_a_version_3_file_alone(tmp_path: Path) -> None:
    ix, _ = _index(300)
    path = tmp_path / "bm25.idx"
    ix.save(str(path), packed=True)
    before = path.read_bytes()
    assert not upgrade(path)
    assert path.read_bytes() == before and not (tmp_path / "bm25.idx.v1").exists()


# ------------------------------------------------------------- the summaries


def test_rounds_alternate_who_leads() -> None:
    assert round_leaders(5) == ["v2", "v3", "v2", "v3", "v2"]
    assert round_leaders(0) == []


def test_rounds_summary_gives_the_ratio_by_who_led() -> None:
    # two queries, four rounds; version 3 is 1.5 times slower when version 2
    # leads and 1.1 times when it leads itself
    raw = {
        "leaders": ["v2", "v3", "v2", "v3"],
        "ns": {
            "v2": [[1_000_000, 3_000_000], [2_000_000, 2_000_000]] * 2,
            "v3": [[2_000_000, 4_000_000], [2_400_000, 2_000_000]] * 2,
        },
    }
    s = rounds_summary(raw)
    assert s["rounds"] == 4 and s["queries"] == 2
    assert s["ms_per_query_by_round"]["v2"] == [2.0, 2.0, 2.0, 2.0]
    assert s["ms_per_query_by_round"]["v3"] == pytest.approx([3.0, 2.2, 3.0, 2.2])
    assert s["ratio_by_round"] == pytest.approx([1.5, 1.1, 1.5, 1.1])
    assert s["ratio_by_first"] == pytest.approx({"v2": 1.5, "v3": 1.1})
    assert s["ratio_median"] == pytest.approx(1.3)
    assert s["v2_ms_median"] == 2.0 and s["v2_round_spread"] == 1.0
    assert s["v3_round_spread"] == pytest.approx(3.0 / 2.2)
    # each query's fastest round: v2 1 + 2 ms, v3 2 + 2 ms
    assert s["ratio_of_per_query_minimums"] == pytest.approx(4 / 3)


def test_rounds_summary_with_one_round_has_only_that_leader() -> None:
    s = rounds_summary({"leaders": ["v2"], "ns": {"v2": [[10, 10]], "v3": [[30, 10]]}})
    assert s["ratio_by_first"] == {"v2": 2.0}
    assert rounds_summary({"leaders": [], "ns": {"v2": [], "v3": []}})["ratio_median"] is None


def test_paired_summary_reads_the_four_runs_in_the_order_they_ran() -> None:
    # query 0 ran v2, v3, v3, v2 and query 1 ran v3, v2, v2, v3
    raw = {"ns": [[[10, 30, 20, 10], [40, 10, 10, 20]]], "v2_first": [[True, False]]}
    s = paired_summary(raw)
    assert s["passes"] == 1 and s["query_runs"] == 2
    assert s["ratio"] == pytest.approx((30 + 20 + 40 + 20) / (10 + 10 + 10 + 10))
    assert s["ratio_first_touch"] == pytest.approx((30 + 40) / (10 + 10))
    assert s["ratio_repeats"] == pytest.approx((20 + 20) / (10 + 10))
    assert s["ratio_v2_led"] == pytest.approx(50 / 20)
    assert s["ratio_v3_led"] == pytest.approx(60 / 20)
    assert s["median_per_query_ratio"] == pytest.approx((2.5 + 3.0) / 2)
    assert s["v2_ms_per_query"] == pytest.approx(40 / 1e6 / 4)
    assert s["v3_ms_per_query"] == pytest.approx(110 / 1e6 / 4)


def test_compare_counts_top_k_and_work_differences_apart() -> None:
    a = [([(1, 5)], 100, {"steps": 3}), ([(2, 6)], 100, {"steps": 4}), ([(3, 7)], 1, {"steps": 5})]
    b = [([(1, 5)], 900, {"steps": 3}), ([(2, 9)], 100, {"steps": 4}), ([(3, 7)], 1, {"steps": 6})]
    c = compare(a, b)
    assert c["queries"] == 3
    assert (c["top_k_mismatches"], c["first_top_k_mismatches"]) == (1, [1])
    assert (c["work_mismatches"], c["first_work_mismatches"]) == (1, [2])
    # times are not compared
    assert compare(a, a)["top_k_mismatches"] == compare(a, a)["work_mismatches"] == 0


# ------------------------------------------------------------------ scoring


def fake_run(mismatches: int = 0, extra: int = 0, by_first: dict | None = None) -> dict:
    run = {
        "identity": {"queries": 10, "top_k_mismatches": mismatches, "work_mismatches": 0},
        "size": {"packed_minus_estimate": extra},
    }
    if by_first is not None:
        run["rounds"] = {"ratio_by_first": by_first}
    return run


def by_id(claims: list[dict]) -> dict[str, dict]:
    return {c["id"]: c for c in claims}


def test_the_scorer_reads_each_claim_from_its_own_field() -> None:
    nq = fake_run(by_first={"v2": 1.12, "v3": 1.21})
    demo = {"v3_over_v2": 0.33, "round_trip": {"identical": True}}
    got = by_id(score_claims(PREDICTION, nq, fake_run(), demo))
    assert set(got) == {c["id"] for c in PREDICTION["claims_for_version_3"]["claims"]}
    assert got["v3_identical"]["value"] == 0 and got["v3_identical"]["held"] is True
    assert got["v3_size_is_the_estimate"]["value"] == [0, 0]
    assert got["v3_size_is_the_estimate"]["held"] is True
    assert got["v3_query_time"]["value"] == [1.12, 1.21] and got["v3_query_time"]["held"] is True
    assert got["v3_not_much_slower"]["value"] == 1.21
    assert got["v3_not_much_slower"]["held"] is True
    assert got["demo_file"]["value"] == 0.33 and got["demo_file"]["held"] is True
    # every claim keeps the prediction's own text and probability
    for c in PREDICTION["claims_for_version_3"]["claims"]:
        assert got[c["id"]]["claim"] == c["claim"] and got[c["id"]]["p"] == c["p"]


def test_each_claim_misses_on_its_own_value() -> None:
    ok = {"v2": 1.1, "v3": 1.1}

    def held(nq: dict, ms: dict, demo: dict | None = None) -> dict[str, bool | None]:
        return {c["id"]: c["held"] for c in score_claims(PREDICTION, nq, ms, demo)}

    # one differing query on either corpus
    assert held(fake_run(1, by_first=ok), fake_run())["v3_identical"] is False
    assert held(fake_run(by_first=ok), fake_run(2))["v3_identical"] is False
    # one byte more or fewer than the estimate, on either corpus
    assert held(fake_run(extra=1, by_first=ok), fake_run())["v3_size_is_the_estimate"] is False
    assert held(fake_run(by_first=ok), fake_run(extra=-1))["v3_size_is_the_estimate"] is False
    # the time claim needs both orders inside 1.00 to 1.30
    faster = held(fake_run(by_first={"v2": 0.97, "v3": 1.1}), fake_run())
    assert faster["v3_query_time"] is False and faster["v3_not_much_slower"] is True
    slower = held(fake_run(by_first={"v2": 1.1, "v3": 1.31}), fake_run())
    assert slower["v3_query_time"] is False and slower["v3_not_much_slower"] is False
    edge = held(fake_run(by_first={"v2": 1.0, "v3": 1.3}), fake_run())
    assert edge["v3_query_time"] is True and edge["v3_not_much_slower"] is True
    # the demo file: at most 0.40 of the original
    same = {"round_trip": {"identical": True}}
    over, at = {"v3_over_v2": 0.41, **same}, {"v3_over_v2": 0.40, **same}
    assert held(fake_run(by_first=ok), fake_run(), over)["demo_file"] is False
    assert held(fake_run(by_first=ok), fake_run(), at)["demo_file"] is True


def test_a_claim_without_its_run_is_not_scored() -> None:
    values = claim_values({}, {}, None)
    assert all(v is None for v in values.values())
    for c in score_claims(PREDICTION, {}, {}, None):
        assert c["held"] is None and c["value"] is None
    # the identity claim is about both corpora: one run alone does not score it
    one = by_id(score_claims(PREDICTION, fake_run(by_first={"v2": 1.1, "v3": 1.1}), {}, None))
    assert one["v3_identical"]["held"] is None
    assert one["v3_size_is_the_estimate"]["held"] is None
    assert one["v3_query_time"]["held"] is True
    # a run that timed only one order does not score the time claims
    half = by_id(score_claims(PREDICTION, fake_run(by_first={"v2": 1.1}), fake_run(), None))
    assert half["v3_query_time"]["held"] is None and half["v3_not_much_slower"]["held"] is None
    assert claim_held({"id": "demo_file", "high": 0.4}, None) is None


def test_default_format_follows_the_written_rule() -> None:
    assert default_format(1.0)["decision"] == "version 3 by default"
    assert default_format(1.15)["decision"] == "version 3 by default"
    assert default_format(1.1500001)["decision"] == "version 3 opt-in"
    assert default_format(1.30)["decision"] == "version 3 opt-in"
    assert default_format(1.3000001)["decision"] == "speed up the block decode first"
    assert default_format(None) == {"ratio": None, "decision": None}
    # the rule's two lines are the ones the prediction wrote
    rule = PREDICTION["decision_rules"][1]
    assert "at most 1.15" in rule and "Between 1.15 and 1.30" in rule and "Above 1.30" in rule


def check(median: float, same: bool = True) -> dict:
    return {
        "ratio_median": median,
        "ratio_by_first": {"base": median, "new": median},
        "same_top_k": same,
    }


def test_the_plan_reads_the_claims_the_prediction_made_and_adds_one() -> None:
    made = {c["id"] for c in PREDICTION["claims_for_version_3"]["claims"]}
    assert set(PLAN["how_each_claim_is_read"]) == made
    assert [c["id"] for c in PLAN["claims"]] == ["raw_path_unchanged"]
    assert not made & {c["id"] for c in PLAN["claims"]}
    # the plan's commands are the tools this file tests
    assert "search_engine.bench.packed_ab nq --out packed_ab_nq" in PLAN["commands"]["nq"]
    assert (
        "scripts/raw-path-check.sh b4f611c68b719c7e6613bd147403190fc87f72c1"
        in (PLAN["commands"]["nq"])
    )
    assert "packed_ab msmarco --out packed_ab_msmarco" in PLAN["commands"]["msmarco"]
    assert "packed_ab convert" in PLAN["commands"]["demo"]


def test_the_raw_path_claim_needs_the_ratio_in_bounds_and_the_same_top_k() -> None:
    claim = PLAN["claims"][0]
    assert (claim["low"], claim["high"]) == (0.97, 1.03)
    assert raw_path(PLAN, None)["held"] is None
    for median, held in [(0.97, True), (1.0, True), (1.03, True), (0.9699, False), (1.0301, False)]:
        got = raw_path(PLAN, check(median))
        assert got["held"] is held and got["value"] == median, median
        assert got["claim"] == claim["claim"] and got["p"] == claim["p"]
    assert raw_path(PLAN, check(1.0, same=False))["held"] is False


def test_the_outcome_scores_six_claims_and_reads_the_rule_against_main() -> None:
    nq = {**fake_run(by_first={"v2": 1.10, "v3": 1.12})}
    nq["identity"]["work_mismatches"] = 0
    ms = fake_run()
    demo = {"v3_over_v2": 0.33, "round_trip": {"identical": True}}
    out = outcome(PREDICTION, PLAN, nq, ms, demo, check(1.01))
    assert out["of"] == 6 and out["held"] == 6 and out["missed"] == [] and out["not_scored"] == []
    assert [c["id"] for c in out["claims"]][-1] == "raw_path_unchanged"
    assert out["work_mismatches"] == 0
    d = out["default_format"]
    # the raw path held: the rule reads the measured ratio, the larger of the two
    assert d["measured_ratio"] == 1.12 and d["ratio"] == 1.12
    assert d["raw_path_slower_than_the_bound"] is False
    assert d["decision"] == "version 3 by default"

    # the raw path 5% slower at HEAD: 1.12 measured is 1.176 against main, so opt-in
    slow = outcome(PREDICTION, PLAN, nq, ms, demo, check(1.05))
    assert slow["missed"] == ["raw_path_unchanged"]
    d = slow["default_format"]
    assert d["raw_path_slower_than_the_bound"] is True
    assert d["measured_ratio"] == 1.12 and d["ratio"] == pytest.approx(1.12 * 1.05)
    assert d["decision"] == "version 3 opt-in"

    # the raw path faster than the bound misses the claim but does not help version 3
    fast = outcome(PREDICTION, PLAN, nq, ms, demo, check(0.90))
    assert fast["missed"] == ["raw_path_unchanged"]
    assert fast["default_format"]["ratio"] == 1.12

    # nothing run yet
    empty = outcome(PREDICTION, PLAN, {}, {}, None, None)
    assert empty["held"] == 0 and len(empty["not_scored"]) == 6
    assert empty["work_mismatches"] is None
    assert empty["default_format"]["decision"] is None


def test_a_demo_conversion_that_did_not_round_trip_is_not_held() -> None:
    nq, ms = fake_run(by_first={"v2": 1.1, "v3": 1.1}), fake_run()
    for demo, held in [
        ({"v3_over_v2": 0.33, "round_trip": {"identical": True}}, True),
        ({"v3_over_v2": 0.33, "round_trip": {"identical": False}}, False),
        ({"v3_over_v2": 0.33}, False),
        ({"v3_over_v2": 0.45, "round_trip": {"identical": True}}, False),
    ]:
        got = by_id(score_claims(PREDICTION, nq, ms, demo))["demo_file"]
        assert got["held"] is held, demo


# ----------------------------------------------------- the converter and a run


def test_sizes_compare_the_packed_sections_with_the_estimate(tmp_path: Path) -> None:
    ix, _ = _index(1000)
    ix.save(str(tmp_path / "a.idx"))
    ix.save(str(tmp_path / "b.idx"), packed=True)
    a, b = InvertedIndex.load(str(tmp_path / "a.idx")), InvertedIndex.load(str(tmp_path / "b.idx"))
    est = ix.packed_estimate(128)
    s = sizes(a, b, est, {"v2": 1000, "v3": 250})
    assert s["v3_over_v2"] == 0.25
    assert s["packed_minus_estimate"] == 0
    assert s["estimated_packed_bytes"] == est["doc_bytes"] + est["tf_bytes"] + 2 * est["blocks"]
    assert s["packed_starts_bytes"] == 8 * (est["blocks"] + 1)
    assert s["raw_postings_bytes"] == 8 * ix.num_postings
    assert s["v3_other_bytes"] == sum(
        v for k, v in s["v3_sections"].items() if not k.startswith("packed_")
    )
    # an estimate that is one byte off shows as a difference of one
    off = sizes(a, b, {**est, "doc_bytes": est["doc_bytes"] - 1}, {"v2": 1, "v3": 1})
    assert off["packed_minus_estimate"] == 1


def test_convert_writes_version_3_beside_the_source_and_checks_the_round_trip(
    tmp_path: Path,
) -> None:
    ix, queries = _index(1500)
    src, dst = tmp_path / "bm25.idx", tmp_path / "out" / "bm25.v3.idx"
    dst.parent.mkdir()
    ix.save(str(src))
    before = src.read_bytes()
    out = convert(src, dst)
    assert src.read_bytes() == before, "the source file is only read"
    assert (file_version(src), file_version(dst)) == (2, 3)
    assert out["source"] == "bm25.idx" and out["docs"] == 1500
    assert out["v2_file_bytes"] == len(before) and out["v3_file_bytes"] == dst.stat().st_size
    assert out["v3_over_v2"] == pytest.approx(dst.stat().st_size / len(before))
    assert out["packed_minus_estimate"] == 0
    assert out["round_trip"]["identical"] is True
    assert out["round_trip"]["source_sha256"] == out["round_trip"]["back_to_v2_sha256"]
    assert sorted(p.name for p in dst.parent.iterdir()) == ["bm25.v3.idx"]
    assert InvertedIndex.load(str(dst)).search_batch(queries, k=5) == ix.search_batch(queries, k=5)
    assert "round_trip" not in convert(src, dst, check=False)
    with pytest.raises(SystemExit, match="already version 3"):
        convert(dst, tmp_path / "again.idx")


def test_a_whole_run_on_a_small_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, results, kept = tmp_path / "beir", tmp_path / "results", tmp_path / "kept"
    write_beir(root, "toy", corpus(700))
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.setenv("OUT", str(kept))
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(packed_ab, "machine", lambda: {"cpu": "test"})
    argv = ["packed_ab", "toy", "--out", "toy_ab", "--data-root", str(root)]
    argv += ["--index-dir", str(tmp_path / "idx"), "--rounds", "4", "--paired-passes", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as done:
        packed_ab.main()
    assert done.value.code == 0
    out = json.loads((results / "toy_ab.json").read_text())
    assert json.loads((kept / "toy_ab.json").read_text()) == out
    assert (kept / "toy_ab_raw.json.gz").exists()
    assert out["phase"] == "done" and out["build"]["docs"] == 700
    assert out["phases"]["load_v2"]["is_packed"] is False
    assert out["phases"]["load_v3"] == {
        **out["phases"]["load_v3"],
        "is_packed": True,
        "is_mapped": True,
        "heap_bytes": 0,
    }
    s = out["size"]
    assert s["packed_minus_estimate"] == 0
    assert s["v3_file_bytes"] == (tmp_path / "idx" / "toy.v3.idx").stat().st_size
    assert s["v3_file_bytes"] < s["v2_file_bytes"]
    assert out["identity"] == {
        "split": "test",
        "k": 10,
        "queries": 2,
        "top_k_mismatches": 0,
        "work_mismatches": 0,
        "first_top_k_mismatches": [],
        "first_work_mismatches": [],
    }
    r = out["rounds"]
    assert r["leaders"] == ["v2", "v3", "v2", "v3"] and r["queries"] == 2
    assert set(r["ratio_by_first"]) == {"v2", "v3"} and len(r["ratio_by_round"]) == 4
    assert out["paired"]["passes"] == 2 and out["paired"]["query_runs"] == 4
    assert out["default_format"]["ratio"] == max(r["ratio_by_first"].values())
    assert set(out["disk"]) == {"at_start", "after_save", "at_end"}
    # the run scores, with the other corpus and the demo file still missing
    scored = by_id(score_claims(PREDICTION, out, {}, None))
    assert scored["v3_query_time"]["value"] == [
        r["ratio_by_first"]["v2"],
        r["ratio_by_first"]["v3"],
    ]
    assert scored["v3_identical"]["held"] is None
    assert "toy: v3 file" in capsys.readouterr().out


def test_convert_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ix, _ = _index(500)
    src, dst, results = tmp_path / "bm25.idx", tmp_path / "bm25.v3.idx", tmp_path / "results"
    ix.save(str(src))
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(packed_ab, "machine", lambda: {"cpu": "test"})
    argv = ["packed_ab", "convert", str(src), "--dst", str(dst), "--out", "demo_file"]
    monkeypatch.setattr(sys, "argv", argv)
    packed_ab.main()
    out = json.loads((results / "demo_file.json").read_text())
    assert out["bench"] == "packed_ab convert" and out["round_trip"]["identical"] is True
    assert out["v3_over_v2"] == pytest.approx(dst.stat().st_size / src.stat().st_size)
    assert "bm25.idx:" in capsys.readouterr().out


# ---- the repeat after the raw-path fix ----

RESULTS = Path(__file__).resolve().parent.parent / "results"
REPEAT_PLAN = json.loads((RESULTS / "packed_v3_repeat_plan.json").read_text())


def _run(v2: float, v3: float, top: int = 0, work: int = 0) -> dict:
    return {
        "rounds": {"ratio_by_first": {"v2": v2, "v3": v3}},
        "identity": {"top_k_mismatches": top, "work_mismatches": work},
    }


def _check(ratio: float, same: bool = True) -> dict:
    return {"ratio_median": ratio, "same_top_k": same}


def _held(nq: dict | None, ms: dict | None, check: dict | None) -> dict:
    return {c["id"]: c["held"] for c in packed_ab.score_repeat(REPEAT_PLAN, nq, ms, check)}


def test_the_repeat_plan_names_the_claims_the_scorer_reads() -> None:
    ids = [c["id"] for c in REPEAT_PLAN["claims"]]
    assert ids == list(packed_ab.repeat_values(None, None, None))
    assert set(_held(None, None, None).values()) == {None}
    bounds = {c["id"]: (c.get("low"), c.get("high")) for c in REPEAT_PLAN["claims"]}
    assert bounds == {
        "raw_path_after_fix": (0.97, 1.03),
        "nq_v3_after_fix": (None, 1.15),
        "nq_v3_after_fix_range": (0.98, 1.10),
        "msmarco_v3_after_fix": (1.05, 1.25),
        "repeat_identical": (None, None),
    }


def test_each_repeat_claim_is_scored_at_its_bounds() -> None:
    good = _held(_run(1.0, 1.05), _run(1.10, 1.20), _check(1.0))
    assert set(good.values()) == {True}
    # the raw path: the median inside the band and the same top-k
    assert _held(_run(1.0, 1.05), _run(1.1, 1.2), _check(1.031))["raw_path_after_fix"] is False
    assert _held(_run(1.0, 1.05), _run(1.1, 1.2), _check(0.969))["raw_path_after_fix"] is False
    assert _held(_run(1.0, 1.05), _run(1.1, 1.2), _check(1.0, False))["raw_path_after_fix"] is False
    # NQ: the larger median decides the first claim, both decide the range
    h = _held(_run(1.16, 1.0), _run(1.1, 1.2), _check(1.0))
    assert (h["nq_v3_after_fix"], h["nq_v3_after_fix_range"]) == (False, False)
    h = _held(_run(1.12, 1.0), _run(1.1, 1.2), _check(1.0))
    assert (h["nq_v3_after_fix"], h["nq_v3_after_fix_range"]) == (True, False)
    h = _held(_run(1.0, 0.97), _run(1.1, 1.2), _check(1.0))
    assert (h["nq_v3_after_fix"], h["nq_v3_after_fix_range"]) == (True, False)
    # MS MARCO: the larger median, inside the band on both sides
    assert _held(_run(1.0, 1.05), _run(1.0, 1.04), _check(1.0))["msmarco_v3_after_fix"] is False
    assert _held(_run(1.0, 1.05), _run(1.26, 1.1), _check(1.0))["msmarco_v3_after_fix"] is False
    assert _held(_run(1.0, 1.05), _run(1.0, 1.06), _check(1.0))["msmarco_v3_after_fix"] is True
    # identity: a different top 10 or different work on either corpus
    for nq, ms in (
        (_run(1.0, 1.05, top=1), _run(1.1, 1.2)),
        (_run(1.0, 1.05), _run(1.1, 1.2, work=1)),
    ):
        assert _held(nq, ms, _check(1.0))["repeat_identical"] is False
    # a missing run leaves its claims unscored and scores the rest
    h = _held(_run(1.0, 1.05), None, _check(1.0))
    assert h["msmarco_v3_after_fix"] is None and h["repeat_identical"] is None
    assert h["nq_v3_after_fix"] is True and h["raw_path_after_fix"] is True


def test_the_repeat_plan_quotes_the_development_run_from_its_files() -> None:
    dev = REPEAT_PLAN["known_when_written"]["development_run"]["checks"]
    assert set(dev) == {"vs_b8325f4", "vs_033bdc8", "patched_vs_b4f611c"}
    for name, quoted in dev.items():
        got = json.loads((RESULTS / f"raw_path_dev_{name}.json").read_text())
        assert quoted["ratio_median"] == got["ratio_median"]
        assert quoted["pair_ratios"] == [p["ratio"] for p in got["pairs"]]
        assert quoted["base_sha"] == got["sha"]["base"][0]
        assert got["same_top_k"] is True
    scored = REPEAT_PLAN["known_when_written"]["scored_runs"]
    nq = json.loads((RESULTS / "packed_ab_nq.json").read_text())
    ms = json.loads((RESULTS / "packed_ab_msmarco.json").read_text())
    check = json.loads((RESULTS / "raw_path_check.json").read_text())
    assert scored["nq_ratio_by_first"] == nq["rounds"]["ratio_by_first"]
    assert scored["msmarco_ratio_by_first"] == ms["rounds"]["ratio_by_first"]
    assert scored["raw_path_ratio_median"] == check["ratio_median"]


# ---- the same-runner check of the fix on each path ----

FIX_PLAN = json.loads((RESULTS / "packed_v3_fix_check_plan.json").read_text())


def _pairs(ratio: float, base: tuple[float, ...] = (2.0, 2.2, 2.4, 2.6), same: bool = True) -> dict:
    return {
        "ratio_median": ratio,
        "ratio_by_first": {"base": ratio, "new": ratio},
        "same_top_k": same,
        "pairs": [{"base_ms": b, "new_ms": b * ratio} for b in base],
        "machine": {"cpu": "a cpu"},
    }


def test_the_fix_check_scores_each_path_at_its_bounds() -> None:
    bounds = {c["id"]: (c.get("low"), c.get("high")) for c in FIX_PLAN["claims"]}
    assert bounds == {"fix_on_packed_path": (None, 1.03), "fix_on_raw_path": (0.90, 0.97)}

    def held(v3: dict | None, v2: dict | None) -> dict:
        return {c["id"]: c["held"] for c in packed_ab.score_fix_check(FIX_PLAN, v3, v2)["claims"]}

    assert held(_pairs(1.03), _pairs(0.93)) == {
        "fix_on_packed_path": True,
        "fix_on_raw_path": True,
    }
    assert held(_pairs(1.031), _pairs(0.93))["fix_on_packed_path"] is False
    assert held(_pairs(1.0, same=False), _pairs(0.93))["fix_on_packed_path"] is False
    assert held(_pairs(1.0), _pairs(0.971))["fix_on_raw_path"] is False
    assert held(_pairs(1.0), _pairs(0.899))["fix_on_raw_path"] is False
    assert held(_pairs(1.0), _pairs(0.93, same=False))["fix_on_raw_path"] is False
    assert held(None, _pairs(0.93)) == {"fix_on_packed_path": None, "fix_on_raw_path": True}


def test_the_fix_check_reads_version_3_over_version_2_per_build() -> None:
    # version-3 file: base 3.0 (middle two of four), new 3.3; version-2 file: base 2.0, new 1.8
    on_v3 = _pairs(1.1, base=(2.0, 2.9, 3.1, 9.0))
    on_v2 = _pairs(0.9, base=(1.0, 1.9, 2.1, 9.0))
    got = packed_ab.score_fix_check(FIX_PLAN, on_v3, on_v2)
    assert got["v3_over_v2_by_build"]["base"] == pytest.approx(3.0 / 2.0)
    assert got["v3_over_v2_by_build"]["new"] == pytest.approx(3.3 / 1.8)
    assert got["cpu"] == "a cpu" and got["of"] == 2
    assert packed_ab.score_fix_check(FIX_PLAN, on_v3, None)["v3_over_v2_by_build"] is None


def test_the_fix_check_plan_quotes_the_repeat_from_its_files() -> None:
    known = FIX_PLAN["known_when_written"]
    rep = json.loads((RESULTS / "packed_ab_nq_repeat.json").read_text())
    nq = json.loads((RESULTS / "packed_ab_nq.json").read_text())
    assert known["nq_repeat_ratio_by_first"] == rep["rounds"]["ratio_by_first"]
    assert known["nq_repeat_cpu"] == rep["machine"]["cpu"]
    assert known["nq_repeat_ms"] == {
        "v2": rep["rounds"]["v2_ms_median"],
        "v3": rep["rounds"]["v3_ms_median"],
    }
    assert known["scored_nq_ratio_by_first"] == nq["rounds"]["ratio_by_first"]
    assert known["scored_nq_cpu"] == nq["machine"]["cpu"]
    for key, name in (
        ("raw_path_repeat_ratio_median", "raw_path_check_repeat"),
        ("scored_raw_path_ratio_median", "raw_path_check"),
    ):
        assert known[key] == json.loads((RESULTS / f"{name}.json").read_text())["ratio_median"]


# ---- the committed outcome ----


def committed(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_the_committed_outcome_is_recomputed_from_the_runs() -> None:
    out = committed("packed_v3_outcome")
    again = packed_ab.outcome(
        committed("packed_postings_prediction"),
        committed("packed_v3_plan"),
        committed("packed_ab_nq"),
        committed("packed_ab_msmarco"),
        committed("packed_demo_file"),
        committed("raw_path_check"),
    )
    again["repeat"] = packed_ab.repeat_outcome(
        REPEAT_PLAN,
        committed("packed_ab_nq_repeat"),
        committed("packed_ab_msmarco_repeat"),
        committed("raw_path_check_repeat"),
    )
    again["fix_check"] = packed_ab.score_fix_check(
        FIX_PLAN, committed("fix_check_v3"), committed("fix_check_v2")
    )
    for key, value in again.items():
        assert out[key] == value, key
    assert (out["held"], out["of"], out["missed"]) == (
        4,
        6,
        ["v3_query_time", "raw_path_unchanged"],
    )
    assert (out["repeat"]["held"], out["repeat"]["of"]) == (3, 5)
    assert out["repeat"]["missed"] == ["nq_v3_after_fix", "nq_v3_after_fix_range"]
    assert (out["fix_check"]["held"], out["fix_check"]["of"]) == (2, 2)
    # each run file is the commit's it says: the checks name their builds
    assert committed("raw_path_check")["sha"]["new"] == ["9f11e52dabf5b99b3251161207c66b6f65810096"]
    assert committed("raw_path_check_repeat")["sha"]["new"] == [
        "fcaea40b48668ea61a89e1a28782804c334b4f05"
    ]
    for name in ("fix_check_v3", "fix_check_v2"):
        assert committed(name)["sha"] == {
            "base": ["9f11e52dabf5b99b3251161207c66b6f65810096"],
            "new": ["814a80dc04b468dd687e503debc73df0f6dd577b"],
        }
    for name in ("raw_path_check", "raw_path_check_repeat"):
        assert committed(name)["sha"]["base"] == ["b4f611c68b719c7e6613bd147403190fc87f72c1"]


def test_the_figures_in_the_outcomes_prose_come_from_the_runs() -> None:
    import re

    out = committed("packed_v3_outcome")
    nq, ms = committed("packed_ab_nq"), committed("packed_ab_msmarco")
    nqr, msr = committed("packed_ab_nq_repeat"), committed("packed_ab_msmarco_repeat")
    chk, chkr = committed("raw_path_check"), committed("raw_path_check_repeat")
    f3, f2 = committed("fix_check_v3"), committed("fix_check_v2")
    demo, rule = committed("packed_demo_file"), out["default_format"]
    k = nq["params"]["k"]

    def led(r: dict) -> tuple[str, str]:
        b = r["rounds"]["ratio_by_first"]
        return f"{b['v2']:.3f}", f"{b['v3']:.3f}"

    def per_query(r: dict) -> str:
        return f"{r['rounds']['v2_ms_median']:.2f} against {r['rounds']['v3_ms_median']:.2f} ms"

    def inside(r: dict) -> str:
        return f"interleaved, {r['paired']['ratio']:.3f}"

    def size(r: dict) -> str:
        s = r["size"]
        return f"{s['v3_file_bytes'] / 1e6:,.1f} MB against {s['v2_file_bytes'] / 1e6:,.1f} MB"

    def load(r: dict) -> str:
        p = r["phases"]
        return f"{p['load_v3']['wall_s']:.2f} s against {p['load_v2']['wall_s']:.2f} s"

    def by(c: dict) -> tuple[str, str]:
        return f"{c['ratio_by_first']['base']:.3f}", f"{c['ratio_by_first']['new']:.3f}"

    builds = out["fix_check"]["v3_over_v2_by_build"]
    largest = {
        n: max(r["rounds"]["ratio_by_first"].values()) for n, r in (("ms", ms), ("nqr", nqr))
    }
    lowest = min(min(r["rounds"]["ratio_by_first"].values()) for r in (nq, ms, nqr, msr))
    expected = {
        "reading": [
            f"On NQ's {nq['build']['docs']:,} passages the packed file is {size(nq)}, "
            f"{nq['size']['v3_over_v2']:.3f} of it; on MS MARCO's {ms['build']['docs']:,} "
            f"it is {size(ms)}, {ms['size']['v3_over_v2']:.3f}.",
            f"Every one of the {nq['identity']['queries']:,} NQ test queries and the "
            f"{ms['identity']['queries']:,} MS MARCO dev queries returned the same top {k}",
            f"on NQ the packed file took {led(nq)[0]} of the raw file's time per query in the "
            f"rounds the raw file led and {led(nq)[1]} in the rounds the packed file led "
            f"({per_query(nq)} a query; interleaved inside each query, "
            f"{nq['paired']['ratio']:.3f}). "
            f"On MS MARCO it took {led(ms)[0]} and {led(ms)[1]} ({per_query(ms)}; {inside(ms)}).",
            f"this branch's build took {chk['ratio_median']:.3f} times main's build on the same "
            f"raw file ({by(chk)[0]} in the pairs main's build led, {by(chk)[1]} in the pairs "
            f"this build led), with the same top {k}.",
            f"the same check read {chkr['ratio_median']:.3f} ({by(chkr)[0]} and {by(chkr)[1]} "
            "by leading build), on another runner.",
            f"the packed file took {led(nqr)[0]} and {led(nqr)[1]} of the raw file's time on NQ "
            f"({per_query(nqr)}; {inside(nqr)}) and {led(msr)[0]} and {led(msr)[1]} on MS MARCO "
            f"({per_query(msr)}; {inside(msr)}).",
            f"(NQ on {nq['machine']['cpu']} and then {nqr['machine']['cpu']}, MS MARCO on "
            f"{ms['machine']['cpu']} and then {msr['machine']['cpu']})",
            f"on one runner ({f3['machine']['cpu']}): on NQ's packed file the build with the "
            f"change took {f3['ratio_median']:.3f} times the build before it, and on the raw "
            f"file {f2['ratio_median']:.3f}. On that runner the packed file's time over the raw "
            f"file's was {builds['base']:.2f} before the change and {builds['new']:.2f} after it",
            f"{load(nq)} on NQ and {load(ms)} on MS MARCO in the scored runs.",
            f"({demo['docs']:,} documents, {demo['postings']:,} postings) converts from "
            f"{demo['v2_file_bytes']:,} to {demo['v3_file_bytes']:,} bytes, "
            f"{demo['v3_over_v2']:.3f} of it, in {demo['seconds']:.1f} s on the Mac",
        ],
        "decisions": [
            f"({rule['measured_ratio']:.3f} times the raw path's {rule['raw_path_ratio']:.3f} is "
            f"{rule['ratio']:.3f}, under the rule's {packed_ab.DEFAULT_AT_MOST:.2f}). MS MARCO's "
            f"scored run reads {largest['ms']:.3f} and NQ's repeat {largest['nqr']:.3f}, "
            "both over it.",
            "results/packed_v3_repeat_plan.json",
            f"the raw path is at {chkr['ratio_median']:.3f} of main's build where it was at "
            f"{chk['ratio_median']:.3f}.",
            f"went from {lowest:.3f} to {largest['nqr']:.3f} of the raw format's "
            "across the four runs",
        ],
        "against_my_expectations": [],
    }
    for key, fragments in expected.items():
        value = out[key]
        text = " ".join(value.values() if isinstance(value, dict) else value)
        spans = []
        for fragment in fragments:
            assert text.count(fragment) == 1, fragment
            at = text.index(fragment)
            spans.append((at, at + len(fragment)))
        loose = [
            text[max(0, m.start() - 30) : m.end() + 10]
            for m in re.finditer(r"(?<![A-Za-z@])\d[\d,]*(?:\.\d+)?", text)
            if not any(a <= m.start() and m.end() <= b for a, b in spans)
        ]
        assert loose == [], key
    # what the sentences say beyond their numbers
    runs = (nq, ms, nqr, msr)
    assert all(r["size"]["packed_minus_estimate"] == 0 for r in runs)
    assert all(r["identity"]["top_k_mismatches"] == 0 for r in runs)
    assert all(r["identity"]["work_mismatches"] == 0 for r in runs)
    assert nq["size"]["v3_file_bytes"] == nqr["size"]["v3_file_bytes"]
    assert ms["size"]["v3_file_bytes"] == msr["size"]["v3_file_bytes"]
    assert nq["identity"]["queries"] == nqr["identity"]["queries"]
    assert ms["identity"]["queries"] == msr["identity"]["queries"]
    assert len({r["machine"]["cpu"] for r in runs}) == 4
    assert all(c["same_top_k"] for c in (chk, chkr, f3, f2))
    assert chk["machine"]["cpu"] != chkr["machine"]["cpu"]
    assert f2["ratio_median"] < 1 <= f3["ratio_median"] and builds["base"] < builds["new"]
    assert demo["round_trip"]["identical"] is True
    assert demo["round_trip"]["source_sha256"] == demo["round_trip"]["back_to_v2_sha256"]
    # the decision is the one the code makes: a built index saves raw unless asked
    assert rule["decision"] == "version 3 by default" and rule["ratio"] <= packed_ab.DEFAULT_AT_MOST
    assert largest["ms"] > packed_ab.DEFAULT_AT_MOST and largest["nqr"] > packed_ab.DEFAULT_AT_MOST
    assert all(r["machine"]["extension_build"] == "release" for r in runs)


def test_the_readme_says_four_cpus_and_the_four_runs_have_four() -> None:
    """The count is a word in the README, so the number check does not see it."""
    from search_engine.readme import PACKED_RUNS

    cpus = [
        json.loads((RESULTS / f"{name}.json").read_text())["machine"]["cpu"]
        for name, _ in PACKED_RUNS
    ]
    assert len(cpus) == len(set(cpus)) == 4
    readme = (RESULTS.parent / "README.md").read_text()
    assert "Each row is one run on one runner, and the four rows are four CPUs." in readme
