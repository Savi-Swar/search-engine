"""bench/qps10k_explore.py: the pruning rules, the query cut, and both modes
end to end on a made-up tar."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from test_marco_v2_scale import FILES, PER_FILE, make_tar, write_queries

from search_engine import analyze
from search_engine.bench import qps10k_explore as qx


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


TERMS = [("what", 900), ("is", 0), ("quokka", 3), ("festival", 40), ("zebra", 3)]


def test_df_rules_drop_common_terms_and_never_every_term() -> None:
    assert qx.kept_terms("df10", TERMS, 1000) == {"is", "quokka", "festival", "zebra"}
    assert qx.kept_terms("df03", TERMS, 1000) == {"is", "quokka", "zebra"}
    # every term over the cut: the rarest stays
    assert qx.kept_terms("df03", [("what", 900), ("how", 800)], 1000) == {"how"}
    assert qx.kept_terms("base", TERMS, 1000) == {t for t, _ in TERMS}
    assert qx.kept_terms("df10", [], 1000) == set()


def test_top_rule_keeps_the_rarest_with_ties_by_term() -> None:
    assert qx.kept_terms("top3", TERMS, 1000) == {"is", "quokka", "zebra"}
    assert qx.kept_terms("top1", [("b", 5), ("a", 5)], 10) == {"a"}
    with pytest.raises(ValueError):
        qx.kept_terms("bogus", TERMS, 10)


def test_a_cut_query_analyzes_to_exactly_the_kept_terms() -> None:
    text = "What is the Zebra's festival, festival?"
    kept = {"zebra", "festiv"}
    q = qx.reduce_query(text, kept)
    assert q is not None
    assert sorted(analyze(q)) == sorted(t for t in analyze(text) if t in kept)
    assert qx.reduce_query(text, set(analyze(text))) == "What Zebra's festival, festival?"


def test_a_query_that_cannot_be_cut_by_words_is_refused() -> None:
    # a word mixing a kept and a dropped term
    def two(w: str) -> list[str]:
        return {"ab": ["a", "b"], "c": ["c"]}.get(w, ["a", "b", "c"] if w == "ab c" else [])

    assert qx.reduce_query("ab c", {"a", "c"}, tokens=two) is None
    # the words' terms differ from the whole text's
    assert qx.reduce_query("x y", {"x"}, tokens=lambda w: ["x"] if w == "x" else []) is None


def test_overlap_rank_and_floor() -> None:
    assert qx.overlap([1, 2, 3], [3, 2, 9]) == pytest.approx(2 / 3)
    assert qx.overlap([], []) == 1.0
    assert qx.rr_at(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert qx.rr_at(["a"] * 10 + ["c"], {"c"}) == 0.0
    assert qx.kth_floor([(4, bits(2.5)), (1, bits(1.25))], 2) == 1.25
    assert qx.kth_floor([(4, bits(2.5))], 2) == float("-inf")
    assert qx.slowest([1.0, 9.0, 3.0], share=0.5) == [1, 2]
    assert qx.slowest([1.0, 9.0, 3.0]) == [1]


def test_repeats_count_distinct_forms() -> None:
    r = qx.repeats(["What is X", "what  is x", "X what", "other"])
    assert r["queries"] == 4
    assert r["exact"]["distinct"] == 4
    assert r["normalized"]["distinct"] == 3
    assert r["terms"]["distinct"] == 2
    assert r["terms"]["hit_rate_upper_bound"] == 0.5


def _args(tmp_path: Path, mode: str) -> list[str]:
    tar = tmp_path / "v2.tar"
    if not tar.exists():
        make_tar(tar)
        write_queries(tmp_path / "q")
        (tmp_path / "counts.json").write_text(
            json.dumps({f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)})
        )
    return [
        mode,
        "--limit",
        str(FILES * PER_FILE),
        "--part-docs",
        "10",
        "--workers",
        "2",
        "--prefixes",
        "12",
        "6",
        "3",
        "--tar",
        str(tar),
        "--counts",
        str(tmp_path / "counts.json"),
        "--data-root",
        str(tmp_path / "data"),
        "--queries-root",
        str(tmp_path / "q"),
        "--queries-dir",
        str(tmp_path / "q"),
        "--work-dir",
        str(tmp_path / "work"),
        "--warm",
        "2",
        "--results-dir",
        str(tmp_path / "results"),
    ]


def test_sizes_mode_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    r = qx.main(_args(tmp_path, "sizes"))
    assert r["phase"] == "done" and r["kind"] == "exploration, not scored"
    assert [r["indexes"][n]["parts"] for n in ("12", "6", "3")] == [12, 6, 3]
    # the file's size, not the merge's resident file pages (a key both had)
    sizes = [r["indexes"][n]["file_bytes"] for n in ("12", "6", "3")]
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == 3
    assert "rss_file_bytes" in r["indexes"]["12"]
    big = r["sizes"]["12"]
    assert big["docs"] == FILES * PER_FILE
    assert r["sizes"]["3"]["docs"] == 30
    assert big["oracle1"]["same_scores_as_base"] == len(r["qids"])
    assert big["batch1"]["qps"] > 0 and "oracle1" not in r["sizes"]["6"]
    assert r["repeats"]["queries"] == len(r["qids"]) == 6
    saved = json.loads((tmp_path / "results" / "qps10k_sizes_explore.json").read_text())
    assert saved["phase"] == "done"
    assert not (tmp_path / "work").exists()


def test_prune_mode_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    r = qx.main(_args(tmp_path, "prune"))
    assert r["phase"] == "done"
    assert [p["arm"] for p in r["passes"]] == ["base", *qx.RULES, *reversed(qx.RULES), "base"]
    s = r["summary"]
    assert s["base"]["overlap_at_10_mean"] == 1.0
    assert s["base"]["identical_top10"] == len(r["qids"])
    assert set(s) == {"base", *qx.RULES}
    # dev q4 is judged 0 only; the other five have a judged passage in the 120
    assert r["judged_in_shard"] == 5
    assert all(len(v["ms"]) == len(r["qids"]) for v in r["raw"].values())


ROOT = Path(__file__).resolve().parents[1]


def _fragments() -> list[str]:
    """The exploration numbers DESIGN.md's 10k QPS plan quotes, rebuilt from
    the two committed raw files."""

    def j(name: str) -> dict:
        return json.loads((ROOT / "results" / f"{name}.json").read_text())

    sz, pr = j("qps10k_sizes_explore"), j("qps10k_prune_explore")
    z = sz["sizes"]

    def mean(n: str) -> float:
        return (z[n]["base1"]["total_ms"] + z[n]["base2"]["total_ms"]) / 2 / len(sz["qids"])

    big = z["25"]
    oracle = (big["oracle1"]["total_ms"] + big["oracle2"]["total_ms"]) / (
        big["base1"]["total_ms"] + big["base2"]["total_ms"]
    )
    s = pr["summary"]
    rep = sz["repeats"]
    return [
        f"{rep['exact']['distinct']:,} distinct texts",
        f"{rep['terms']['distinct']:,} distinct sets of analyzed terms",
        f"took {oracle:.3f} of a 12.5M shard's time",
        f"{big['oracle1']['steps_mean'] / big['base1']['steps_mean']:.3f} of the steps",
        f"p99 {big['base1']['p99_ms']:.1f} to {big['oracle1']['p99_ms']:.1f} ms",
        f"({mean('25'):.2f}, {mean('12'):.2f} and {mean('6'):.2f} ms a query",
        f"p99 {big['base1']['p99_ms']:.1f}, {z['12']['base1']['p99_ms']:.1f} and "
        f"{z['6']['base1']['p99_ms']:.1f} ms",
        f"{s['df03']['time_over_base']:.3f} of the base's time, "
        f"{s['df03']['slowest_1pct_time_over_base']:.3f} on its slowest 1%",
        f"p99 {s['base']['p99_ms']:.1f} to {s['df03']['p99_ms']:.1f} ms",
        f"MRR@10 {s['df03']['mrr_at_10']:.4f} against {s['base']['mrr_at_10']:.4f} "
        f"({s['df03']['mrr_at_10'] / s['base']['mrr_at_10']:.3f} of it)",
        f"on the {pr['judged_in_shard']:,} judged queries",
        f"mean top-10 overlap {s['df03']['overlap_at_10_mean']:.3f}",
        f"{s['df10']['time_over_base']:.3f} of the time, MRR@10 {s['df10']['mrr_at_10']:.4f}",
        f"`top3` (three rarest terms): {s['top3']['time_over_base']:.3f}, MRR@10 "
        f"{s['top3']['mrr_at_10']:.4f} ({s['top3']['mrr_at_10'] / s['base']['mrr_at_10']:.3f})",
    ]


def test_the_design_note_numbers_follow_from_the_explorations() -> None:
    note = (ROOT / "DESIGN.md").read_text()
    missing = [f for f in _fragments() if f not in note]
    assert not missing, missing


def test_the_draft_prediction_is_marked_not_frozen_and_its_basis_is_the_exploration() -> None:
    d = json.loads((ROOT / "results" / "qps10k_prune50m_prediction_draft.json").read_text())
    assert d["status"] == "draft, not yet frozen"
    s = json.loads((ROOT / "results" / "qps10k_prune_explore.json").read_text())["summary"]
    b = d["basis"]
    assert b["df03_time_over_base_12_5m"] == round(s["df03"]["time_over_base"], 4)
    assert b["df03_mrr10_over_base_12_5m"] == round(
        s["df03"]["mrr_at_10"] / s["base"]["mrr_at_10"], 4
    )
    assert b["df03_p99_over_base_p99_12_5m"] == round(s["df03"]["p99_ms"] / s["base"]["p99_ms"], 4)
    assert b["df10_mrr10_over_base_12_5m"] == round(
        s["df10"]["mrr_at_10"] / s["base"]["mrr_at_10"], 4
    )
    assert b["estimate_df03_p99_one_ms"] == round(
        b["base_one_thread_p99_ms_50m"] * b["df03_p99_over_base_p99_12_5m"], 1
    )


def test_a_term_at_exactly_the_cut_is_kept() -> None:
    # "more than NN%": df equal to the cut stays, one more is dropped
    terms = [("at", 30), ("over", 31), ("rare", 1)]
    assert qx.kept_terms("df03", terms, 1000) == {"at", "rare"}
    assert qx.kept_terms("df10", [("at", 100), ("over", 101)], 1000) == {"at"}


def test_the_slowest_share_is_one_percent_of_a_long_list() -> None:
    ms = [float(i) for i in range(300)]
    assert qx.slowest(ms) == [299, 298, 297]
    assert len(qx.slowest([1.0] * 250)) == 2


def test_overlap_divides_by_the_longer_list() -> None:
    assert qx.overlap([1, 2], [1, 2, 3, 4]) == 0.5
    assert qx.overlap([1, 2, 3, 4], [1]) == 0.25
    assert qx.overlap([], [7]) == 0.0


def _note_figures() -> list[str]:
    """The cost model's and the lever table's cross-file and derived figures
    in DESIGN.md's 10k QPS plan, rebuilt from the committed results."""
    import math

    def j(name: str) -> dict:
        return json.loads((ROOT / "results" / f"{name}.json").read_text())

    budget = 15 * 4 * 1000 / 10_000  # runners x vCPUs, ms over q/s
    s50 = j("shard50m")

    def vcpu_ms(arm: str) -> float:
        rows = [r for r in s50["loaded"] if r["arm"] == arm and r["clients"] == 4]
        assert len(rows) == 2
        return sum(r["server_cpu_cores"] / r["qps"] for r in rows) / 2 * 1000

    def qps(d: dict, arm: str, clients: str = "4") -> float:
        return d["loaded_summary"][arm][clients]["qps"]

    w, s1, s2 = vcpu_ms("W"), vcpu_ms("S1"), vcpu_ms("S2")
    w_qps = qps(s50, "W")
    h = j("shard_hosts")
    hub_rows = [r for r in h["loaded"] if r["arm"] == "W" and r["clients"] == 4]
    hub_w = sum(r["server_cpu_cores"] / r["qps"] for r in hub_rows) / 2 * 1000
    s1r_rows = [r for r in h["loaded"] if r["arm"] == "S1R"]
    loaded = sum(p["one_trip"] for r in s1r_rows for p in r["paths_each"])
    timed = sum(r["requests"] for r in s1r_rows)
    warm, one = h["warm"]["S1R"]["queries"], 2 * h["one_client"]["done"]
    cpu = sum(x["cpu_s"] for x in h["remote_end"])
    s1r = cpu / (warm + one + loaded) * 1000
    coord = [r["coordinator_cpu_s"] / r["seconds"] / r["qps"] * 1000 for r in s1r_rows]
    s1r_all = s1r + sum(coord) / len(coord)
    gap = s1r_all / budget
    q4, q8 = qps(h, "S1R"), qps(h, "S1R", "8")
    groups = math.ceil(10_000 / q4)
    three = (15 - 1) // 4 * q4
    remote_cal = sum(r["calibration"]["total_ms"] for r in h["remotes"]) / 8184
    hub_cal = sum(c["total_ms"] for c in h["calibration_local"]) / 8184
    largest = [
        max(a["usable_by_region"].values())
        for a in j("shard_hosts_runs")["attempts"]
        if a["records_kept"] == 16
    ]
    sz = j("qps10k_sizes_explore")
    z = sz["sizes"]

    def mean(n: str) -> float:
        return z[n]["base1"]["total_ms"] + z[n]["base2"]["total_ms"]

    oracle = (z["25"]["oracle1"]["total_ms"] + z["25"]["oracle2"]["total_ms"]) / mean("25")
    rep = sz["repeats"]
    exps = [
        math.log(mean(a) / mean(b)) / math.log(z[a]["docs"] / z[b]["docs"])
        for a, b in (("25", "12"), ("12", "6"))
    ]
    cover3 = z["25"]["docs"] / z["6"]["docs"] * mean("6") / mean("25")
    lead = [
        s["two_over_one"]["shard_cpu_ms_per_query"] for s in j("lead_served_nq_outcome")["summary"]
    ]
    one_client = s50["one_client"]["arms"]
    r2 = j("marco_v2_ranges2_outcome")["ranges_over_base"]
    split = {c["id"]: c["value"] for c in j("shard_rs_nq_outcome")["claims"]}["split_cost_4"]
    fp = {c["id"]: c["value"] for c in j("marco_v2_fp_outcome")["claims"]}["fp_alone_faster"]
    pr = j("qps10k_prune_explore")["summary"]
    df03 = pr["df03"]["time_over_base"]
    per_runner = w_qps / df03
    p99_ratio = pr["df03"]["p99_ms"] / pr["base"]["p99_ms"]
    fleet = 15 * per_runner
    ratio = h["summary"]["remote_over_hub_cpu_time"]
    words = dict(enumerate(["no", "one", "two", "three", "four", "five", "six"]))
    return [
        f"that is {budget:.1f} vCPU-ms per query",
        f"{w:.1f} at {w_qps:.0f} q/s (`shard50m.json`",
        f"{hub_w:.1f} at {qps(h, 'W'):.0f} q/s (`shard_hosts.json`",
        f"(`S1`) {s1:.1f} at {qps(s50, 'S1'):.0f} q/s",
        f"(`S2`) {s2:.1f} at {qps(s50, 'S2'):.0f} q/s",
        f"used {cpu:,.0f} CPU seconds over the {warm + one + loaded:,} searches",
        f"{s1r:.1f} vCPU-ms per query summed over the shards",
        f"the coordinator {min(coord):.2f} to {max(coord):.2f} more",
        f"warm pass ({warm:,}), two one-client timings ({one:,}) and {loaded:,} in the loaded rows",
        f"the load generator's own count, {timed:,}, leaves the warmups out,",
        f"took {remote_cal:.1f} ms a query summed on the shard runners and "
        f"{hub_cal:.1f} on the hub",
        f"S1R served {q4:.0f} q/s at a {h['loaded_summary']['S1R']['4']['p99_ms']:.1f} ms p99",
        f"and {q8:.0f} q/s at {h['loaded_summary']['S1R']['8']['p99_ms']:.1f} ms (8 clients), "
        f"about {q4 / 4:.0f} and {q8 / 4:.0f} q/s per shard runner",
        f"S1R needs {s1r_all:.1f} vCPU-ms a query ({s1r:.1f} plus the coordinator's mean, "
        f"{sum(coord) / len(coord):.2f}) against {budget:.1f}: {gap:.1f} times too much",
        f"about {groups} groups of four shard runners ({4 * groups} runners",
        f"about {round(three, -1):,.0f} q/s, {10_000 / three:.1f} times short",
        f"({w:.1f} vCPU-ms, {w / budget:.1f} times the budget, "
        f"{math.ceil(10_000 / w_qps)} runners at {w_qps:.0f} q/s)",
        f"one client's p99 is {one_client['W']['p99_ms']:.1f} ms",
        f"No exact layout measured so far comes within {w / budget:.1f} times",
        f"was {', '.join(str(x) for x in largest[:-1])} and {largest[-1]}",
        f"a group of five or more in {words[sum(x >= 5 for x in largest)]} of the "
        f"{words[len(largest)]}",
        f"a hit rate of at most {(rep['queries'] - rep['terms']['distinct']) / rep['queries']:.2%}",
        f"Closing a {gap:.1f}x gap needs about {1 - 1 / gap:.0%} of queries",
        f"{s2 / s1:.2f} of S1's vCPU per query at 50M",
        f"{min(lead):.2f} to {max(lead):.2f} of the shard CPU per query served on NQ",
        f"at {one_client['S2']['p99_ms'] / one_client['S1']['p99_ms']:.2f} times one client's p99 "
        f"({one_client['S2']['p99_ms']:.1f} against {one_client['S1']['p99_ms']:.1f} ms). "
        f"At most {1 / oracle:.2f}x.",
        f"to the power {min(exps):.2f} to {max(exps):.2f}",
        f"{cover3:.2f}x for 3M",
        f"four NQ shards cost {split:.2f} times one index in process",
        f"four 12.5M shards {s1 / w:.2f} times the whole index's vCPU per query",
        f"{s1:.1f} against {w:.1f})",
        f"one client's p99 {r2['one_client_p99_ms']:.2f} of the base's at "
        f"{r2['one_client_cpu_ms_per_query']:.2f} times the CPU",
        f"fused pivot {fp:.2f}",
        f"took {min(ratio):.2f} to {max(ratio):.2f} times the hub's time",
        f"at least {w * oracle / budget:.1f} times over the budget ({w:.1f} x {oracle:.3f} = "
        f"{w * oracle:.1f} vCPU-ms against {budget:.1f})",
        f"about {w_qps:.0f} / {df03:.3f} = {per_runner:.0f} q/s a runner",
        f"near {one_client['W']['p99_ms']:.1f} x {p99_ratio:.2f} = "
        f"{one_client['W']['p99_ms'] * p99_ratio:.0f} ms",
        f"at most about {round(fleet, -2):,.0f} q/s",
        f"about {math.ceil(10_000 / per_runner)} runners",
        f"a further {10_000 / fleet:.1f}x cut",
    ]


def test_the_design_note_s_cross_file_figures_follow_from_the_results() -> None:
    note = (ROOT / "DESIGN.md").read_text()
    missing = [f for f in _note_figures() if f not in note]
    assert not missing, missing
