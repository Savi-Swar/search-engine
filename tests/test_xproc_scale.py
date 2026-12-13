"""The cross-process benchmark: real serve and coordinator processes over a tiny
split corpus must agree with one process over the whole corpus."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from search_engine.bench.xproc_scale import (
    Procs,
    build_indexes,
    check,
    faults,
    generator_limited,
    outage_summary,
    persist,
    proc_cpu_s,
    python_fields,
    same_results,
    same_up_to_ties,
    saturation,
    shard_of,
    wait_healthy,
    wait_ready_files,
    with_server_cpu,
)

DOCS = [
    (f"d{i}", f"{w} search engine {'shard ' * (i % 3)}{'replica ' * (i % 5)}number {i}")
    for i, w in enumerate(["alpha", "beta", "gamma", "delta", "epsilon"] * 12)
]


def test_round_robin_split_covers_every_document_once() -> None:
    for s in (2, 3, 4):
        assert sorted(i for j in range(s) for i in range(10) if shard_of(i, s) == j) == list(
            range(10)
        )


def test_same_results_needs_same_order_and_close_scores() -> None:
    a = [{"doc_id": "x", "score": 1.0}, {"doc_id": "y", "score": 0.5}]
    assert same_results(a, [{"doc_id": "x", "score": 1.00001}, {"doc_id": "y", "score": 0.5}])
    assert not same_results(a, list(reversed(a)))
    assert not same_results(a, [{"doc_id": "x", "score": 1.1}, {"doc_id": "y", "score": 0.5}])


def test_ties_may_come_in_any_order_but_nothing_else_may_differ() -> None:
    a = [{"doc_id": d, "score": s} for d, s in [("x", 2.0), ("y", 1.0), ("z", 1.0), ("p", 0.5)]]
    swapped = [a[0], a[2], a[1], a[3]]
    assert not same_results(a, swapped) and same_up_to_ties(a, swapped)
    # a tie group cut by k may leave another member in the other list
    assert same_up_to_ties(a, [*a[:3], {"doc_id": "q", "score": 0.5}])
    # a different document above the cut, a different score, a shorter list
    assert not same_up_to_ties(a, [a[0], a[1], {"doc_id": "w", "score": 1.0}, a[3]])
    assert not same_up_to_ties(a, [a[0], a[1], {"doc_id": "z", "score": 0.9}, a[3]])
    assert not same_up_to_ties(a, a[:3])
    assert same_up_to_ties([], [])


def test_coordinator_processes_match_one_process(tmp_path: Path) -> None:
    info = build_indexes(DOCS, [2], tmp_path)
    assert info["whole"]["docs"] == len(DOCS)
    assert info["s2_0"]["docs"] + info["s2_1"]["docs"] == len(DOCS)
    queries = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]
    with Procs() as procs:
        ref = procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / "whole.idx")}
        )
        shards = [
            procs.start(
                "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / f"s2_{j}.idx")}
            )
            for j in range(2)
        ]
        for u in [ref, *shards]:
            wait_healthy(u, timeout=120)
        coord = procs.start("search_engine.coordinator:app", {"SE_SHARDS": ";".join(shards)})
        wait_healthy(coord, timeout=120)
        # DOCS is full of equal scores, which one index orders by row and the
        # coordinator by document id: the lists agree up to that order.
        agree = check(ref, coord, queries, k=5)
        assert agree["queries"] == agree["same_up_to_ties"] == 5


def row(offered: float, share: float, failed: dict | None = None, lag99: float = 1.0) -> dict:
    return {
        "offered_qps": offered,
        "achieved_qps": offered * share,
        "sustained_share": share,
        "failed": failed or {},
        "latency_ms": {"p50": 1.0, "p99": offered / 10},
        "send_lag_ms": {"p50": 0.5, "p99": lag99},
    }


def test_saturation_is_the_highest_rate_answered_inside_its_window() -> None:
    s = saturation([row(100, 0.999), row(200, 0.99), row(300, 0.80), row(400, 0.5)])
    assert s["highest_sustained_qps"] == 200 and s["latency_ms_there"]["p99"] == 20
    assert s["first_unsustained_qps"] == 300
    assert s["reached_saturation"] and s["monotone"]
    # A failed request makes a rate unsustained even when almost all were answered.
    s = saturation([row(100, 0.999), row(200, 0.999, {"503": 1})])
    assert (s["highest_sustained_qps"], s["first_unsustained_qps"]) == (100, 200)
    # A sweep that never falls behind says so; one that starts behind has no sustained rate.
    s = saturation([row(100, 0.999), row(200, 0.999)])
    assert s["highest_sustained_qps"] == 200 and not s["reached_saturation"]
    s = saturation([row(100, 0.5)])
    assert s["highest_sustained_qps"] is None and s["first_unsustained_qps"] == 100
    # A sustained rate above an unsustained one: the boundary is noisy, and it is flagged.
    assert not saturation([row(100, 0.999), row(200, 0.9), row(300, 0.97)])["monotone"]


def bucket(second: int, ok: int, failed: int = 0, p99: float | None = 1.0) -> dict:
    return {
        "second": second,
        "offered": ok + failed,
        "ok": ok,
        "failed": failed,
        "statuses": {"503": failed} if failed else {},
        "p99_ms": p99,
    }


def test_outage_summary_cuts_the_timeline_at_the_kill_and_the_restart() -> None:
    buckets = [
        bucket(0, 10),
        bucket(1, 10, p99=3.0),
        bucket(2, 0, 10, p99=None),  # killed at 2
        bucket(3, 0, 10, p99=None),
        bucket(4, 2, 8, p99=40.0),  # restart command at 4, back during this second
        bucket(5, 10, p99=2.0),
    ]
    o = outage_summary(buckets, kill_s=2, restart_s=4)
    before = o["before"]
    assert (before["ok"], before["failed"], before["worst_second_p99_ms"]) == (20, 0, 3.0)
    assert (o["down"]["ok"], o["down"]["failed"], o["down"]["statuses"]) == (0, 20, {"503": 20})
    assert o["down"]["worst_second_p99_ms"] is None
    assert (o["after"]["ok"], o["after"]["failed"]) == (12, 8)
    assert (o["first_failed_second"], o["last_failed_second"]) == (2, 4)
    assert o["clean_after_restart_s"] == 1
    clean = outage_summary([bucket(i, 10) for i in range(6)], kill_s=2, restart_s=4)
    assert clean["last_failed_second"] is None and clean["clean_after_restart_s"] is None


def test_killing_a_shard_process_fails_over_with_a_replica_and_503s_without(
    tmp_path: Path,
) -> None:
    build_indexes(DOCS, [2], tmp_path)
    queries = ["search engine", "alpha shard", "replica number", "gamma delta", "epsilon 7"]
    args = argparse.Namespace(
        k=5,
        check=5,
        warmup=0.5,
        fault_shards=2,
        fault_load=0.5,
        fault_seconds=6.0,
        server_cpus=None,
    )
    with Procs() as procs:
        ref = procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / "whole.idx")}
        )
        wait_healthy(ref, timeout=120)
        out = faults(ref, tmp_path, queries, args, peak=40.0)

    assert out["offered_qps"] == 20.0
    rep = out["replicated"]
    assert [e["planned_s"] for e in rep["events"]] == [2.0, 4.0]
    # With a second replica the coordinator retries inside the request: no query fails.
    assert rep["failed"] == {} and rep["ok"] == rep["offered"] > 0
    assert rep["outage"]["down"]["offered"] > 0 and rep["outage"]["down"]["failed"] == 0
    assert rep["check_with_replica_down"]["same_up_to_ties"] == 5

    one = out["unreplicated"]
    down = one["outage"]["down"]
    # Without one, every query offered while the shard is down is refused, not half-answered.
    assert down["offered"] > 0 and down["ok"] == 0 and set(down["statuses"]) == {"503"}
    assert one["outage"]["first_failed_second"] in (1, 2)  # 1: in flight at the kill
    assert set(one["failed"]) == {"503"}
    assert one["check_after_recovery"]["same_up_to_ties"] == 5


def test_exactly_the_threshold_is_sustained() -> None:
    s = saturation([row(100, 0.95), row(200, 0.9499)])
    assert (s["highest_sustained_qps"], s["first_unsustained_qps"]) == (100, 200)


def test_a_generator_that_falls_behind_makes_the_rate_a_lower_bound() -> None:
    # latency p99 is offered / 10: 30 ms at 300, so a 15 ms lag is half of it.
    assert generator_limited(row(300, 0.5, lag99=15.0))
    assert not generator_limited(row(300, 0.5, lag99=14.9))
    assert not generator_limited(None)
    assert not generator_limited({"send_lag_ms": None, "latency_ms": {"p99": 1.0}})
    s = saturation([row(100, 0.999), row(200, 0.999), row(300, 0.5, lag99=29.0)])
    assert s["first_unsustained_generator_limited"] and not s["generator_limited_there"]
    assert s["highest_sustained_is"].startswith("a lower bound")
    assert s["send_lag_ms_there"]["p99"] == 1.0
    s = saturation([row(100, 0.999), row(200, 0.999, lag99=19.0), row(300, 0.5, lag99=3.0)])
    assert s["generator_limited_there"] and not s["first_unsustained_generator_limited"]
    assert s["highest_sustained_is"] == "the server's"


def test_workers_each_build_the_engine_before_they_are_counted_ready(tmp_path: Path) -> None:
    build_indexes(DOCS, [], tmp_path)
    ready = tmp_path / "ready"
    ready.mkdir()
    env = {
        "SE_LEXICAL_INDEX": str(tmp_path / "whole.idx"),
        "SE_EAGER_ENGINE": "1",
        "SE_READY_DIR": str(ready),
    }
    with Procs() as procs:
        url = procs.start("search_engine.serve:app", env, workers=2)
        wait_healthy(url, timeout=120)
        wait_ready_files(ready, 2, timeout=120)
        assert len(list(ready.glob("ready.*"))) == 2
        assert httpx.get(f"{url}/search", params={"q": "alpha"}).status_code == 200
        if sys.platform == "linux":
            # The two workers are children of the supervisor; their CPU counts.
            row = with_server_cpu(
                procs,
                lambda: {
                    "n": [httpx.get(f"{url}/search", params={"q": "alpha"}) for _ in range(50)]
                },
            )
            assert row["server_cpu_s"] > 0 and row["server_cpu_cores"] > 0


def test_proc_cpu_s_counts_a_process_and_its_children() -> None:
    if not Path("/proc/self/stat").exists():
        assert proc_cpu_s([os.getpid()]) is None
        return
    before = proc_cpu_s([os.getpid()])
    t0 = time.process_time()
    while time.process_time() - t0 < 0.3:
        pass
    assert proc_cpu_s([os.getpid()]) - before >= 0.2
    child = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: pass"])
    try:
        time.sleep(0.5)
        # The child alone is not this process, but its descendant.
        assert proc_cpu_s([os.getpid()]) - before >= 0.2 + 0.3
    finally:
        child.kill()
        child.wait()


def test_python_rows_get_the_same_generator_fields() -> None:
    row = python_fields({"client_cpu_pct": 150.0}, "2-3")
    assert row["generator"] == "python" and row["generator_cpus"] == "2-3"
    assert row["generator_core_share"] == 0.75
    assert python_fields({"client_cpu_pct": 50.0}, None)["generator_core_share"] is None


def test_every_save_keeps_the_rows_and_counts_the_generators_errors(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    from search_engine.bench import xproc_scale

    def fake_save(name: str, payload: dict) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        return path

    monkeypatch.setattr(xproc_scale, "save", fake_save)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.setenv("SE_KEEP_DIR", str(tmp_path / "keep"))
    payload = {
        "parity": [{"errors": 1}, {"errors": 0}],
        "generator_check": {"null_server": [{"failed": {"shed": 2}}], "health": []},
        "layouts": [
            {
                "layout": "single",
                "order": 0,
                "load": [{"errors": 0}, {"errors": 3, "generator_retries": 2}],
                "sweep": {"rows": [{"failed": {"transport_error": 2}}, {"failed": {}}]},
            },
            # An aborted layout: no rows yet.
            {"layout": "single, 3 workers", "order": 1},
        ],
    }
    path = persist("xproc_test", payload)
    kept = json.loads((tmp_path / "keep" / "xproc_test.json").read_text())
    assert kept == json.loads(path.read_text())
    counts = kept["generator_errors"]
    assert counts["parity"] == {"rows": 2, "closed_errors": 1, "open_failed": {}, "retries": 0}
    assert counts["generator_check null_server"]["open_failed"] == {"shed": 2}
    assert counts["single (order 0)"] == {
        "rows": 4,
        "closed_errors": 3,
        "open_failed": {"transport_error": 2},
        "retries": 2,
    }
    assert counts["single, 3 workers (order 1)"]["rows"] == 0
    # The runner's own upload folder is the fallback.
    monkeypatch.delenv("SE_KEEP_DIR")
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    persist("xproc_test", payload)
    assert (tmp_path / "out" / "xproc_test.json").is_file()
