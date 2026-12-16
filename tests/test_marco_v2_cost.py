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


def small_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    """A run of the harness on the small index, results under tmp_path/results."""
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
        arms=[],
    )
    return args


def test_run_saves_every_phase_with_per_query_times_and_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "results"
    out = marco_v2_cost.run(small_run(tmp_path, monkeypatch))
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


def changing(fn, calls: set[int], change):  # type: ignore[no-untyped-def]
    """Wrap one_thread or all_cores: on the given call numbers (from 1), change the result."""
    n = 0

    def wrapped(*a, **kw):  # type: ignore[no-untyped-def]
        nonlocal n
        n += 1
        r = fn(*a, **kw)
        if n in calls:
            change(r)
        return r

    return wrapped


def other_top(r: dict) -> None:
    r["top"] = [list(reversed(t)) for t in r["top"]]
    assert any(len(t) > 1 for t in r["top"])


def more_work(r: dict) -> None:
    r["work"] = [dict(w, steps=w["steps"] + 1) for w in r["work"]]


# one_thread is called for rounds 1-2 (warm) and 3 (cold); all_cores for 1-2 and 3
@pytest.mark.parametrize(
    ("which", "call"), [("one_thread", 2), ("one_thread", 3), ("all_cores", 1), ("all_cores", 3)]
)
def test_a_changed_top_k_in_any_pass_clears_same_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str, call: int
) -> None:
    args = small_run(tmp_path, monkeypatch)
    fn = getattr(marco_v2_cost, which)
    monkeypatch.setattr(marco_v2_cost, which, changing(fn, {call}, other_top))
    out = marco_v2_cost.run(args)
    assert out["same_top_k_every_phase"] is False
    for p in out["phases"].values():
        assert p.get("work_same_every_round", True) is True


@pytest.mark.parametrize("which", ["one_thread", "all_cores"])
def test_changed_work_in_a_later_round_clears_that_phases_flag_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    args = small_run(tmp_path, monkeypatch)
    fn = getattr(marco_v2_cost, which)
    monkeypatch.setattr(marco_v2_cost, which, changing(fn, {2}, more_work))
    out = marco_v2_cost.run(args)
    warm = "one_thread_warm" if which == "one_thread" else "all_cores_warm"
    flags = {n: p["work_same_every_round"] for n, p in out["phases"].items() if n != "load"}
    assert flags == {n: n != warm for n in flags}
    assert out["same_top_k_every_phase"] is True


def test_arms_run_every_rotation_and_pair_with_the_same_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "results"
    args = small_run(tmp_path, monkeypatch)
    args.arms = ["maxscore", "maxscore+nt+pf8", "block_maxscore"]
    out = marco_v2_cost.run(args)
    a = out["arms"]
    assert a["order"] == args.arms and out["phase"] == "done"
    for kind in ("one_thread", "all_cores"):
        for arm in args.arms:
            passes = a[kind][arm]["passes"]
            # three rounds, the arm in each position once
            assert [p["round"] for p in passes] == [0, 1, 2]
            assert sorted(p["position"] for p in passes) == [0, 1, 2]
            assert all(p["mismatches"] == 0 and p["qps"] > 0 for p in passes)
    assert a["paired"] == {
        "maxscore+nt+pf8": {"mismatches": 0},
        "block_maxscore": {"mismatches": 0},
    }
    import gzip

    with gzip.open(results / "cost_test_raw.json.gz") as f:
        raw = json.loads(f.read())
    ra = raw["arms"]
    assert len(ra["one_thread"]["block_maxscore"]) == 3
    assert len(ra["one_thread"]["block_maxscore"][0]) == 8
    assert len(ra["paired"]["block_maxscore"]["ns"]) == 8
    assert all(len(four) == 4 for four in ra["paired"]["block_maxscore"]["ns"])
    # the norm table and prefetch change no work; block-max MaxScore skips by block
    assert ra["work"]["maxscore+nt+pf8"] == ra["work"]["maxscore"]
    assert sum(ra["work"]["block_maxscore"]["block_checks"]) > 0
    assert sum(ra["work"]["maxscore"]["block_checks"]) == 0
    assert sum(ra["work"]["maxscore"]["pivot_scan"]) >= sum(ra["work"]["maxscore"]["steps"])


def test_each_arm_pass_runs_its_own_arm_in_rotation_and_counts_a_changed_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from search_engine.bench.evaluator_ab import parse_arm

    args = small_run(tmp_path, monkeypatch)
    arms = ["maxscore", "maxscore+nt+pf8", "block_maxscore"]
    args.arms = arms
    keys = ("maxscore", "block_maxscore", "prefetch", "norm_table", "fused_pivot")

    def arm_of(ix) -> str:  # type: ignore[no-untyped-def]
        now = tuple(getattr(ix, key) for key in keys)
        (name,) = [
            a
            for a in arms
            if now
            == (
                True,
                parse_arm(a)["base"] == "block_maxscore",
                parse_arm(a)["prefetch"],
                parse_arm(a)["norm_table"],
                parse_arm(a)["fused_pivot"],
            )
        ]
        return name

    seen: dict[str, list[str]] = {"one_thread": [], "all_cores": []}
    # calls 1-3 are the plain phases (two warm rounds, one cold); then three
    # rounds of three arm passes. Call 8 is round 1's second pass: block_maxscore.
    for kind in seen:
        real = getattr(marco_v2_cost, kind)

        def record(ix, *a, _real=real, _kind=kind, **kw):  # type: ignore[no-untyped-def]
            seen[_kind].append(arm_of(ix))
            return _real(ix, *a, **kw)

        monkeypatch.setattr(marco_v2_cost, kind, changing(record, {8}, other_top))
    out = marco_v2_cost.run(args)
    rotation = arms + arms[1:] + arms[:1] + arms[2:] + arms[:2]
    for kind in seen:
        assert seen[kind] == ["maxscore"] * 3 + rotation, kind
        passes = out["arms"][kind]
        changed = passes["block_maxscore"]["passes"][1]
        assert (changed["round"], changed["position"]) == (1, 1)
        assert changed["mismatches"] > 0, kind
        others = [p["mismatches"] for a in arms for p in passes[a]["passes"] if p is not changed]
        assert others == [0] * 8, kind


def test_a_tier_arm_is_built_before_the_passes_and_its_cost_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.arms = ["maxscore", "maxscore+nt+pf8+fp", "maxscore+nt+pf8+fp+t16"]
    events: list[str] = []
    real_pass, real_cost = marco_v2_cost.one_thread, marco_v2_cost.tier_cost

    def a_pass(ix, *a, **kw):  # type: ignore[no-untyped-def]
        events.append(f"pass t{ix.tiers}")
        return real_pass(ix, *a, **kw)

    def a_cost(*a, **kw):  # type: ignore[no-untyped-def]
        events.append("cost")
        return real_cost(*a, **kw)

    monkeypatch.setattr(marco_v2_cost, "one_thread", a_pass)
    monkeypatch.setattr(marco_v2_cost, "tier_cost", a_cost)
    out = marco_v2_cost.run(args)
    t = out["arms"]["tiers"]
    assert t["arm"] == "maxscore+nt+pf8+fp+t16" and t["bytes_before_first_use"] == 0
    assert t["bytes_over_index_file"] == t["bytes"] / out["file_bytes"]
    # built once, after the plain phases and before the first arm pass
    assert events[:4] == ["pass t0"] * 3 + ["cost"] and events.count("cost") == 1
    assert events[4:].count("pass t16") == 3
    for kind in ("one_thread", "all_cores"):
        assert all(p["mismatches"] == 0 for p in out["arms"][kind][args.arms[2]]["passes"])
    args.arms = ["maxscore", "maxscore+t8", "maxscore+t16"]
    with pytest.raises(SystemExit, match="one tier size at a time"):
        marco_v2_cost.run(args)


def test_range_arms_run_at_a_mid_load_and_report_cpu_per_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip
    import json

    args = small_run(tmp_path, monkeypatch)
    args.threads = 3
    args.mid_threads = [2, 3, 1]  # only 2 lies between one thread and --threads
    args.arms = ["maxscore", "maxscore+nt+pf8", "maxscore+nt+pf8+r2+l0"]
    out = marco_v2_cost.run(args)
    arms = out["arms"]
    assert arms["mid_threads"] == [2]
    for kind in ("one_thread", "threads_2", "all_cores"):
        for arm in args.arms:
            passes = arms[kind][arm]["passes"]
            assert len(passes) == 3 and all(p["mismatches"] == 0 for p in passes)
            assert all(p["cpu_ms_per_query"] > 0 for p in passes)
            assert all(p["process_cpu_ms_per_query"] > 0 for p in passes)
    with gzip.open(tmp_path / "results" / "cost_test_raw.json.gz", "rt") as f:
        raw = json.load(f)
    cpu = raw["arms"]["cpu"]["threads_2"][args.arms[2]]
    assert len(cpu) == 3 and len(cpu[0]) == out["queries"]["dev"] + out["queries"]["dev2"]
    # every query of the range arm with a posting list ran as two ranges
    work = raw["arms"]["work"][args.arms[2]]
    split = {r for r, t in zip(work["ranges"], work["terms"], strict=True) if t}
    assert split == {2} and any(t == 0 for t in work["terms"]) is (0 in work["ranges"])


def test_arms_must_start_with_plain_maxscore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.arms = ["block_maxscore", "maxscore"]
    with pytest.raises(SystemExit, match="must start with maxscore"):
        marco_v2_cost.run(args)


def test_the_command_line_runs_and_summarizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through main(), as a runner calls it: the measurement, then the summary
    (a local named ``run`` in main once shadowed the function and broke this)."""
    results = tmp_path / "results"
    args = small_run(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "marco_v2_cost",
            "--index",
            str(args.index),
            "--queries-dir",
            str(args.queries_dir),
            "--out",
            "cli_test",
            "--threads",
            "2",
            "--rounds",
            "3",
            "--no-drop-caches",
        ],
    )
    marco_v2_cost.main()
    assert json.loads((results / "cli_test.json").read_text())["phase"] == "done"
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.setattr(sys, "argv", ["marco_v2_cost", "summary", "cli_test"])
    marco_v2_cost.main()
    assert json.loads((results / "cli_test_summary.json").read_text())["queries"] == 8
