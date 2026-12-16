"""bench/marco_v2_cost: per-query cost, warm and cold, one thread and every core."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from search_engine import InvertedIndex
from search_engine.bench import marco_v2_cost
from search_engine.bench.marco_v2_cost import all_cores, go_cold, ms_summary, one_thread, tail

WORDS = [
    "zebra",
    "quokka",
    "festival",
    "parade",
    "wombat",
    "otter",
    "heron",
    "lynx",
    "marmot",
    "ibis",
]


def small_index(tmp_path: Path, packed: bool = True) -> Path:
    ix = InvertedIndex()
    for d in range(400):
        text = " ".join(WORDS[(d * j + d // 7) % len(WORDS)] for j in range(1, 2 + d % 9))
        ix.add(f"msmarco_passage_00_{d}", text)
    ix.build()
    path = tmp_path / "small.idx"
    ix.save(str(path), packed=packed)
    return path


TEXTS = [
    "zebra quokka",
    "festival",
    "wombat otter heron",
    "nothing matches",
    "lynx",
    "ibis marmot zebra",
]


def test_ms_summary_takes_nearest_rank_percentiles() -> None:
    ns = [i * 1_000_000 for i in range(1, 101)]  # 1 .. 100 ms
    s = ms_summary(ns)
    assert s["queries"] == 100 and s["mean_ms"] == pytest.approx(50.5)
    assert (s["p50_ms"], s["p90_ms"], s["p99_ms"], s["p99.9_ms"], s["max_ms"]) == (
        50,
        90,
        99,
        100,
        100,
    )
    assert ms_summary([7_000_000])["p99_ms"] == 7


def test_all_cores_puts_every_query_back_in_its_place(tmp_path: Path) -> None:
    ix = InvertedIndex.load(str(small_index(tmp_path)), k1=0.9, b=0.4, lucene_norms=False)
    one = one_thread(ix, TEXTS * 5, 10)
    many = all_cores(ix, TEXTS * 5, 10, 3)
    assert many["top"] == one["top"] and many["work"] == one["work"]
    assert len(many["ns"]) == 30 and many["qps"] > 0
    assert one["work"][3]["terms"] == 0  # no query term is in the index


def test_go_cold_releases_a_mapped_index_and_says_whether_the_drop_worked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ix = InvertedIndex.load(str(small_index(tmp_path)), k1=0.9, b=0.4, lucene_norms=False)
    before = one_thread(ix, TEXTS, 10)["top"]
    monkeypatch.setattr(marco_v2_cost, "drop_caches", lambda: {"rc": 1, "stderr": "no sudo"})
    c = go_cold(ix)
    assert c["released"] is True and c["cold"] is False
    assert one_thread(ix, TEXTS, 10)["top"] == before
    monkeypatch.setattr(marco_v2_cost, "drop_caches", lambda: {"rc": 0, "stderr": ""})
    assert go_cold(ix)["cold"] is True
    heap = InvertedIndex()
    heap.add("a", "zebra")
    heap.build()
    assert heap.release_pages() is False
    assert go_cold(heap)["cold"] is False


def test_tail_finds_the_share_of_time_in_the_slowest_queries() -> None:
    ns = [1] * 99 + [101]
    work = [{c: (10 if i == 99 else 1) for c in marco_v2_cost.COUNTERS} for i in range(100)]
    t = tail(ns, work)
    assert t["slowest_1pct"]["queries"] == 1
    assert t["slowest_1pct"]["share_of_time"] == pytest.approx(101 / 200)
    assert t["slowest_1pct"]["postings_total"] == 10
    assert t["all"]["postings_total"] == pytest.approx(1.09)
    assert t["slowest_10pct"]["queries"] == 10
    assert t["pearson_ns_postings_total"] == pytest.approx(1.0)


def test_run_saves_every_phase_with_per_query_times_and_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.setattr(marco_v2_cost, "machine", lambda: {"cpu": "test"})
    monkeypatch.setattr(sys, "argv", ["marco_v2_cost"])
    q = tmp_path / "q"
    q.mkdir()
    (q / "passv2_dev_queries.tsv").write_text(
        "".join(f"{i}\t{t}\n" for i, t in enumerate(TEXTS[:4]))
    )
    (q / "passv2_dev2_queries.tsv").write_text(
        "".join(f"{i + 10}\t{t}\n" for i, t in enumerate(TEXTS[2:]))
    )
    args = argparse.Namespace(
        index=small_index(tmp_path),
        queries_dir=q,
        out="cost_test",
        k=10,
        k1=0.9,
        b=0.4,
        threads=2,
        rounds=2,
        max_queries=0,
        drop_caches=False,
    )
    out = marco_v2_cost.run(args)
    assert out["phase"] == "done" and out["queries"] == {"dev": 4, "dev2": 4}
    assert out["index"]["evaluator"] == "maxscore" and out["index"]["is_mapped"]
    assert out["same_top_k_every_phase"] is True
    for name in ("one_thread_warm", "all_cores_warm", "one_thread_cold", "all_cores_cold"):
        p = out["phases"][name]
        assert p["cold"] is False  # no drop was asked for
        assert p["work_same_every_round"] is True
        assert p["per_query_median"]["queries"] == 8
    assert len(out["phases"]["one_thread_warm"]["rounds"]) == 2
    assert out["phases"]["all_cores_warm"]["qps_median"] > 0
    saved = json.loads((results / "cost_test.json").read_text())
    assert saved["phase"] == "done"
    import gzip

    with gzip.open(results / "cost_test_raw.json.gz") as f:
        raw = json.loads(f.read())
    assert raw["qid"][:4] == ["0", "1", "2", "3"] and raw["set"][4] == "dev2"
    assert len(raw["one_thread_warm"]) == 2 and len(raw["one_thread_warm"][0]) == 8
    assert raw["path"][3] == "none" and raw["path"][0] == "maxscore"
    assert raw["work"]["terms"][3] == 0


RESULTS = Path(__file__).resolve().parents[1] / "results"


def committed_run() -> tuple[dict, dict]:
    import gzip

    run = json.loads((RESULTS / "marco_v2_cost.json").read_text())
    with gzip.open(RESULTS / "marco_v2_cost_raw.json.gz") as f:
        raw = json.loads(f.read())
    return run, raw


def test_the_committed_summary_is_recomputed_from_the_run() -> None:
    run, raw = committed_run()
    summary = json.loads((RESULTS / "marco_v2_cost_summary.json").read_text())
    assert marco_v2_cost.summarize(run, raw) == summary
    # the run: the 50M index on a runner, a release build, every query, done
    assert run["phase"] == "done" and run["where"] == "GitHub Actions ubuntu-latest"
    assert run["machine"]["extension_build"] == "release"
    assert run["index"]["docs"] == 50_000_000 and run["index"]["evaluator"] == "maxscore"
    assert run["queries"] == {"dev": 3903, "dev2": 4281} and run["k"] == 10
    assert run["same_top_k_every_phase"] is True
    # "rebuilt ... with the same recorded sizes as the 50M run's index": the
    # whole index record, sections included, on another CPU; no hash was kept
    build = json.loads((RESULTS / "marco_v2_cost_build.json").read_text())
    first = json.loads((RESULTS / "marco_v2_scale.json").read_text())
    assert build["index"]["file_bytes"] == run["file_bytes"]
    assert build["index"] == first["index"]
    assert build["machine"]["cpu"] != first["machine"]["cpu"]
    for name in ("one_thread_warm", "all_cores_warm", "one_thread_cold", "all_cores_cold"):
        assert run["phases"][name]["work_same_every_round"] is True
        assert len(raw[name][0]) == summary["queries"]


def test_what_the_readme_says_about_the_50m_cost_is_what_the_run_shows() -> None:
    run, raw = committed_run()
    s = json.loads((RESULTS / "marco_v2_cost_summary.json").read_text())
    readme = (RESULTS.parent / "README.md").read_text()
    ph = run["phases"]
    # "the 50M run's index again": the same file size as the 50M run's
    # "a cold pass follows release_pages and a drop of the page cache"
    for name in ("one_thread_cold", "all_cores_cold"):
        go = ph[name]["go_cold"]
        assert ph[name]["cold"] and go["released"] and go["rc"] == 0
    assert ph["load"]["cold"] is True
    # "4 vCPUs: 2 cores, 2 threads each", "on 2 physical cores"
    cpu = run["machine"]["lscpu"]
    assert (cpu["CPU(s)"], cpu["Core(s) per socket"], cpu["Thread(s) per core"]) == ("4", "2", "2")
    assert cpu["Socket(s)"] == "1"
    # "barely matters": the cold pass is just outside the warm passes' spread,
    # and its first 100 queries beyond theirs; "under 1%" after the first 1,000
    passes = s["cold"]["warm_passes"]
    assert max(p["time_over_median"] for p in passes) < s["cold"]["time_over_warm"] < 1.05
    first100 = s["cold"]["time_over_warm_by_position"]["0-100"]
    assert max(p["first_100_over_median"] for p in passes) < first100
    # "the first warm pass still read ... from disk, since load left part of the file uncached"
    assert passes[0]["read_gb"] > 0 and passes[1]["read_gb"] == passes[2]["read_gb"] == 0
    assert run["phases"]["load"]["read_bytes"] < run["file_bytes"]
    # "even one query at a time, the p99 is" over the target
    assert s["projection"]["p99_one_thread_ms"] > s["projection"]["target_p99_ms"]
    assert s["cold"]["time_over_warm_by_position"]["1000-8184"] < 1.01
    # "nearly all of them candidates dropped at a block bound"
    assert s["tail"]["slowest_1pct_block_skips"] / s["tail"]["slowest_1pct_steps"] > 0.99
    # "follows the total length of its lists ..., not the documents it scores"
    t = ph["one_thread_warm"]["tail"]
    assert t["pearson_ns_postings_total"] > 0.5 > 0.1 > t["pearson_ns_postings_scored"]
    # "No number of replicas brings the loaded p99 ... under 50 ms"
    assert s["projection"]["p99_loaded_ms"] > s["projection"]["target_p99_ms"]
    # every query ran MaxScore (none had no term in the index)
    assert set(raw["path"]) == {"maxscore"}
    assert "6975P-C" in run["machine"]["cpu"] and run["threads"] == 4
    for phrase in (
        "A cold page cache barely matters on this runner",
        "after its first 1,000 the difference was under 1%",
        "nearly all of them candidates dropped at a block bound",
        "Projection, not measured",
        "No number of replicas brings the loaded p99",
        "even one query at a time, the p99 is",
        "These cuts by query position were chosen after the run",
        "no hash of either file was kept",
        "4 vCPUs: 2 cores, 2 threads each",
        "assuming each query goes to one replica and throughput adds across replicas",
    ):
        assert readme.count(phrase) == 1, phrase
