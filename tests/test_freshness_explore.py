"""bench/freshness_explore.py: its pieces, one small run end to end over HTTP,
and the numbers DESIGN.md's freshness plan quotes, rebuilt from the committed
exploration files."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from search_engine import analyze
from search_engine.bench import freshness_explore as fx

ROOT = Path(__file__).resolve().parents[1]


def test_a_token_is_one_term_and_unique() -> None:
    toks = [fx.token(a, s) for a in range(3) for s in (0, 7, 123456)]
    assert len(set(toks)) == len(toks)
    for t in toks:
        assert analyze(t) == [t]
    assert analyze(f"Some abstract text. {fx.token(1, 42)}")[-1] == fx.token(1, 42)


def test_arms_parse_and_refuse_unknown_policies() -> None:
    arms = fx.parse_arms("a:each:none:0,b:interval:merge8", 50.0)
    assert [(a.name, a.policy, a.merge, a.search_rate) for a in arms] == [
        ("a", "each", "none", 0.0),
        ("b", "interval", "merge8", 50.0),
    ]
    with pytest.raises(ValueError):
        fx.parse_arms("c:sometimes:none", 1.0)
    with pytest.raises(ValueError):
        fx.parse_arms("c:each:always", 1.0)
    # the scored arms: the server refreshes and merges by itself for tiered
    cur, tie = fx.parse_arms("current:interval:merge8,tiered:server:tiered", 50.0)
    assert (cur.server_refresh, cur.server_merge) == (False, False)
    assert (tie.server_refresh, tie.server_merge) == (True, True)
    with pytest.raises(ValueError):  # the crawler's rule needs a client refresh
        fx.parse_arms("x:server:merge8", 1.0)


def test_only_server_arms_tell_the_server_to_refresh_or_merge() -> None:
    import argparse

    args = argparse.Namespace(refresh_interval=1)
    cur, tie, timer = fx.parse_arms(
        "current:interval:merge8,tiered:server:tiered,timer:server:none", 50.0
    )
    assert fx.server_env(args, cur) == {} and fx.server_env(args, None) == {}
    assert fx.server_env(args, tie) == {"SE_REFRESH_INTERVAL": "1.0", "SE_MERGE_POLICY": "tiered"}
    assert fx.server_env(args, timer) == {"SE_REFRESH_INTERVAL": "1.0"}
    assert fx.server_env(argparse.Namespace(refresh_interval=0.25), tie)["SE_REFRESH_INTERVAL"] == (
        "0.25"
    )


def test_blocks_follow_the_order_and_run_keeps_each_arm_once() -> None:
    b = fx.parser().parse_args(["blocks"])
    assert [a.name for a in fx.block_plan(b)] == ["current", "tiered", "tiered", "current"]
    assert [(a.policy, a.merge) for a in fx.block_plan(b)[:2]] == [
        ("interval", "merge8"),
        ("server", "tiered"),
    ]
    assert (b.base, b.preload, b.seconds, b.out) == (1_000_000, 200_000, 120.0, "freshness60")
    r = fx.parser().parse_args(["run"])
    assert [a.name for a in fx.block_plan(r)] == ["idle_each", "each", "interval"]
    assert (r.preload, r.seconds) == (50_000, 90.0)  # the explorations' defaults
    with pytest.raises(SystemExit):
        fx.block_plan(fx.parser().parse_args(["blocks", "--order", "current,nope"]))
    with pytest.raises(SystemExit):
        fx.block_plan(fx.parser().parse_args(["blocks", "--arms", "a:each:none,a:each:none"]))
    with pytest.raises(SystemExit):  # blocks write a results name, not an exploration
        fx.main(["blocks", "--out", "x_explore"])


def test_upkeep_reads_the_server_for_server_work_and_the_harness_otherwise() -> None:
    run = fx.Run(port=0, t0=0.0)
    run.events = [
        {"kind": "refresh", "start": 1.0, "end": 1.1, "server_s": 0.1},
        {"kind": "refresh", "start": 2.0, "end": 2.1, "server_s": 0.1},
        {"kind": "merge", "start": 2.1, "end": 5.0, "server_s": 2.9},
        {"kind": "refresh", "start": 3.0, "end": 3.1, "server_s": 0.1, "source": "server"},
    ]
    run.errors = {"refresh_500": 1, "merge_500": 2, "search": 3}
    side = {
        "live": {"refreshes": 40, "refresh_errors": 0, "merges": 7, "merge_errors": 1},
        "segments": 4,
    }
    cur, tie, mixed = fx.parse_arms("c:interval:merge8,t:server:tiered,m:interval:tiered", 1.0)
    u = fx.upkeep(cur, run, side)
    assert (u["refresh_source"], u["merge_source"]) == ("client", "client")
    assert (u["refreshes"], u["refresh_errors"], u["merges"], u["merge_errors"]) == (2, 1, 1, 2)
    u = fx.upkeep(tie, run, side)
    assert (u["refresh_source"], u["merge_source"]) == ("server", "server")
    assert (u["refreshes"], u["refresh_errors"], u["merges"], u["merge_errors"]) == (40, 0, 7, 1)
    assert u["segments_end"] == 4 and u["health_live"] == side["live"]
    u = fx.upkeep(mixed, run, side)
    assert (u["refreshes"], u["merges"]) == (2, 7)
    # a server that did not answer: no numbers, not zeros
    u = fx.upkeep(tie, run, None)
    assert u["refreshes"] is None and u["merges"] is None and u["health_live"] is None
    assert fx.mean_offset(None, None) is None and fx.mean_offset(0.25, None) == 0.25
    assert fx.mean_offset(0.1, 0.3) == pytest.approx(0.2)


def test_windows_and_bins() -> None:
    assert fx.overlaps(1.0, 2.0, [(1.5, 3.0)])
    assert not fx.overlaps(1.0, 2.0, [(2.0, 3.0)])
    done = [[0.0, 1.0, 1.01, 200], [0.0, 12.0, 12.1, 200], [0.0, 13.0, 13.2, 200]]
    states = [{"t": 1.0, "segments": 2}, {"t": 11.0, "segments": 5}, {"t": 15.0, "segments": 4}]
    bins = fx.by_bins(done, states, 20.0)
    assert [b["segments_max"] for b in bins] == [2, 5]
    assert bins[0]["ms"]["n"] == 1 and bins[1]["ms"]["n"] == 2
    assert bins[1]["ms"]["max"] == pytest.approx(200.0)


def merge_rule_followed(events: list[dict]) -> int:
    """The client's merge8 rule, event by event: right after a refresh that
    left more than 8 crawled segments (``segments`` counts the base too) the
    next client event is its merge, and after any other refresh it is not.
    Returns how many refreshes crossed the rule."""
    ev = [e for e in events if e.get("source") != "server"]
    crossed = 0
    for e, nxt in zip(ev, [*ev[1:], None], strict=True):
        if e["kind"] != "refresh":
            continue
        if e["segments"] - 1 > fx.MAX_SEGMENTS:
            crossed += 1
            assert nxt is not None and nxt["kind"] == "merge", (e, nxt)
        else:
            assert nxt is None or nxt["kind"] == "refresh", (e, nxt)
    return crossed


def write_docs(path: Path, n: int) -> None:
    rng = random.Random(3)
    words = [f"w{i}" for i in range(400)] + ["graph", "neural", "search", "index", "query"]
    with path.open("w") as f:
        for i in range(n):
            text = " ".join(rng.choice(words) for _ in range(30))
            f.write(
                json.dumps({"_id": f"d{i}", "title": f"title {i} {words[i % 5]}", "text": text})
            )
            f.write("\n")


def test_a_small_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 500)
    r = fx.main(
        [
            "run",
            "--docs",
            str(docs),
            "--base",
            "300",
            "--preload",
            "50",
            "--seconds",
            "3",
            "--write-rate",
            "10",
            "--search-rate",
            "10",
            "--refresh-interval",
            "0.1",
            "--drain",
            "15",
            "--queries",
            "50",
            "--warm",
            "5",
            "--arms",
            "idle:each:none:0,interval:interval:merge8",
            "--work-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--out",
            "fresh_test_explore",
        ]
    )
    assert r is not None and r["phase"] == "done" and r["kind"] == "exploration, not scored"
    idle, interval = r["arms"]
    for a in (idle, interval):
        assert a["docs"] == 30 and a["docs_seen"] == 30, a["errors"]
        assert a["errors"] == {}
        assert a["visible_s"]["over_60s"] == 0
        assert len(a["raw"]["docs"]) == 30
    # each write refreshed in its own request: one refresh (and segment) per write
    assert idle["events"]["refreshes"] == 30 and idle["events"]["merges"] == 0
    assert idle["search_ms"]["n_scheduled"] == 0
    # the crawler's rule: a merge once more than 8 segments sit on the base, run
    # right after the refresh that made them, so a run without a merge never
    # had more than 8 (how many refreshes a 3 s run gets depends on the load)
    u = interval["upkeep"]
    assert u["merges"] >= 1 or u["segments_end"] <= fx.MAX_SEGMENTS, u
    assert merge_rule_followed(interval["raw"]["events"]) == u["merges"]
    assert all(m["segments_before"] > fx.MAX_SEGMENTS for m in interval["events"]["merge_list"])
    assert interval["search_ms"]["n_ok"] > 0
    # seen is the probe's response time, after the probe was sent
    for a in (idle, interval):
        for _seq, _sched, _sent, _acc, seen, probe_sent in a["raw"]["docs"]:
            assert seen > probe_sent
    # fixed-delay (the default): the refresh after a merge starts a whole
    # interval after the merge returned, not on the old grid
    ev = interval["raw"]["events"]
    for i, e in enumerate(ev):
        if e["kind"] == "merge":
            nxt = [x for x in ev[i + 1 :] if x["kind"] == "refresh"]
            assert not nxt or nxt[0]["start"] >= e["end"] + 0.1 - 0.002, (e, nxt[0])
    text = (tmp_path / "results" / "fresh_test_explore.json").read_text()
    saved = json.loads(text)
    assert saved["phase"] == "done"
    assert saved["config"]["refresher"] == "fixed-delay"
    # no local paths in a file meant to be committed
    assert not {"work_dir", "results_dir"} & set(saved["config"])
    # (the input file's own path is recorded as given; nothing else local)
    assert str(tmp_path) not in text.replace(str(docs), "")
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())


def test_a_small_blocks_run_end_to_end_is_read_by_the_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both scored arms at tiny scale, local, a few seconds; no timing is
    asserted. The scorer reads the file it writes."""
    import gzip

    from search_engine.bench import freshness60

    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    # set outside: the current arm's server must not inherit them, and the
    # tiered arm's must get the run's own interval
    monkeypatch.setenv("SE_REFRESH_INTERVAL", "0.5")
    monkeypatch.setenv("SE_MERGE_POLICY", "tiered")
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 700)
    results = tmp_path / "results"
    r = fx.main(
        [
            "blocks",
            "--docs",
            str(docs),
            "--base",
            "300",
            "--preload",
            "120",
            "--seconds",
            "3",
            "--write-rate",
            "20",
            "--search-rate",
            "10",
            "--refresh-interval",
            "0.1",
            "--drain",
            "15",
            "--queries",
            "50",
            "--warm",
            "5",
            "--work-dir",
            str(tmp_path),
            "--results-dir",
            str(results),
            "--out",
            "fresh_blocks_test",
        ]
    )
    assert r is not None and r["client_timeout_s"] == fx.CLIENT_TIMEOUT_S == 120.0
    assert r["commit"] == fx.run_commit()["commit"]
    assert r["phase"] == "done" and r["order"] == fx.parser().parse_args(["blocks"]).order.split(
        ","
    )
    blocks = r["blocks"]
    assert [(b["block"], b["arm"]) for b in blocks] == list(enumerate(r["order"]))
    for b in blocks:
        assert b["docs"] == b["docs_seen"] == 60 and b["errors"] == {}, b["errors"]
        assert "raw" not in b and b["search_ms"]["n_ok"] > 0
        assert b["search_ms"]["n_failed"] == 0 and b["search_ms"]["client_timeout_s"] == 120.0
        # every scheduled search is inside the write window
        assert b["search_ms"]["n_scheduled"] == b["search_ms"]["n_ok"] > 0
        u = b["upkeep"]
        if b["arm"] == "tiered":
            assert (u["refresh_source"], u["merge_source"]) == ("server", "server")
            live = u["health_live"]
            assert live["refresh_interval_s"] == 0.1 and live["merge_policy"] == "tiered"
            assert u["refreshes"] > 0 and u["merge_errors"] == 0 and u["refresh_errors"] == 0
            # the server refreshed; the client neither refreshed nor merged
            assert b["events"]["refreshes"] > 0
        else:
            assert (u["refresh_source"], u["merge_source"]) == ("client", "client")
            live = u["health_live"]
            assert live["refresh_interval_s"] is None and live["merge_policy"] is None
            assert u["refreshes"] > 0 and u["refresh_errors"] == 0
            # the crawler's rule ran, through the client, more than 8 segments each time
            # (the server counts merge rounds: one LiveIndex.merge runs one or more);
            # it runs right after each refresh, so a block without a merge never
            # had more than 8 segments on the base (refreshes in 3 s vary with load)
            assert u["merges"] >= 1 or u["segments_end"] <= fx.MAX_SEGMENTS, u
            assert live["merges"] >= u["merges"]
            assert all(m["segments_before"] > fx.MAX_SEGMENTS for m in b["events"]["merge_list"])
    raw = json.loads(gzip.decompress((results / "fresh_blocks_test_raw.json.gz").read_bytes()))
    assert [(x["block"], x["arm"]) for x in raw["blocks"]] == list(enumerate(r["order"]))
    for x, b in zip(raw["blocks"], blocks, strict=True):
        assert len(x["docs"]) == b["docs"]
        assert len(x["searches"]) == b["search_ms"]["n_scheduled"]
        assert all(0 < q[0] < 3 and q[3] == 200 for q in x["searches"])  # scheduled in the window
        server = [e for e in x["events"] if e.get("source") == "server"]
        client = [e for e in x["events"] if e.get("source") != "server"]
        if b["arm"] == "tiered":
            # every recorded event is the server's own; none came from the client
            assert server and not client
            assert len(x["server_merge_log"]) == b["upkeep"]["merges"]
            # the policy merges a tier of 10: without a merge the block never had
            # 10 refreshed segments (each under 100 documents, tier 0) beside the
            # preloaded one (120 documents, tier 1)
            u = b["upkeep"]
            assert u["merges"] >= 1 or u["segments_end"] <= 1 + 9, u
            # each of the server's merges is in the block's events and summary
            assert sum(e["kind"] == "merge" for e in server) == b["upkeep"]["merges"]
            assert b["events"]["merges"] == b["upkeep"]["merges"]
            # moved onto the block's clock: inside the server's life, and the
            # timer refreshed during the writes
            assert all(-60 < e["start"] <= e["end"] < b["block_s"] for e in server)
            assert any(0 < e["start"] < 3 and e["kind"] == "refresh" for e in server)
        else:
            assert client and not server
            # each merge followed the refresh that crossed the rule, and only those
            assert merge_rule_followed(x["events"]) == b["upkeep"]["merges"]
    # both files also went to $OUT, and hold no document text
    for name in ("fresh_blocks_test.json", "fresh_blocks_test_raw.json.gz"):
        assert (tmp_path / "out" / name).read_bytes() == (results / name).read_bytes()
    text = (results / "fresh_blocks_test.json").read_text()
    text += gzip.decompress((results / "fresh_blocks_test_raw.json.gz").read_bytes()).decode()
    first = json.loads(docs.read_text().splitlines()[420])  # the stream's first document
    assert first["title"] not in text and first["text"][:40] not in text
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())
    # the scorer reads it: against the draft every value exists, and the setup
    # differences from the prediction's command are listed
    run = json.loads((results / "fresh_blocks_test.json").read_text())
    draft = json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())
    sc = freshness60.score(run, draft)
    assert all(c["value"] is not None for c in sc["claims"].values()), sc["claims"]
    assert sc["claims"]["seen_all"]["value"] == 0 and sc["claims"]["seen_all"]["held"]
    assert [x["arm"] for x in sc["blocks"]] == r["order"]
    assert any(x.startswith("base:") for x in sc["config_check"])
    assert sc["commit"] == r["commit"] and not sc["validity"]["valid"]


def test_a_killed_block_leaves_the_blocks_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runner killed in block 1: the file on disk (and in $OUT) already
    holds block 0, the raw series of block 0, and says block 1 was running."""
    import gzip

    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    real = fx.run_arm

    def dies_in_block_1(args, n, *rest):
        if n == 1:
            raise KeyboardInterrupt("killed")
        return real(args, n, *rest)

    monkeypatch.setattr(fx, "run_arm", dies_in_block_1)
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 500)
    argv = ["blocks", "--docs", str(docs), "--base", "300", "--preload", "50", "--seconds", "2"]
    argv += ["--search-rate", "5", "--refresh-interval", "0.25", "--drain", "15", "--queries"]
    argv += ["20", "--warm", "2", "--work-dir", str(tmp_path), "--results-dir"]
    argv += [str(tmp_path / "results"), "--out", "fresh_killed"]
    with pytest.raises(KeyboardInterrupt):
        fx.main(argv)
    for d in (tmp_path / "results", tmp_path / "out"):
        saved = json.loads((d / "fresh_killed.json").read_text())
        assert saved["phase"] == "block 1 (tiered) running"
        assert [(b["block"], b["arm"]) for b in saved["blocks"]] == [(0, "current")]
        raw = json.loads(gzip.decompress((d / "fresh_killed_raw.json.gz").read_bytes()))
        assert [x["block"] for x in raw["blocks"]] == [0] and len(raw["blocks"][0]["docs"]) == 20
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())


def test_searches_scheduled_after_the_last_write_are_still_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writers end at their last write (due at 2 s here), the window at
    3 s. With a refresh in every write the prober sees the last document at
    once, so the run used to stop the searches soon after the last write and
    the ones due later were never sent. Now every scheduled search goes out
    and is answered, and every scheduled write was sent. The searches due
    after the writers ended are read from the run's own writes_done_s, not a
    fixed time: under load the last write finishes late (2.97 s was seen with
    the last write due at 2.5 s), so the last write is due a second before
    the late searches."""
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    late = [0.4, 1.3, 2.9, 2.95, 2.99]
    monkeypatch.setattr(fx, "search_schedule", lambda rng, rate, seconds: list(late))
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 400)
    argv = ["run", "--docs", str(docs), "--base", "300", "--preload", "20", "--seconds", "3"]
    argv += ["--write-rate", "1", "--search-rate", "1", "--drain", "15", "--queries", "20"]
    argv += ["--warm", "2", "--arms", "late:each:none", "--work-dir", str(tmp_path)]
    argv += ["--results-dir", str(tmp_path / "results"), "--out", "fresh_late_explore"]
    r = fx.main(argv)
    (a,) = r["arms"]
    assert a["docs"] == a["docs_seen"] == 3 and a["docs_not_sent"] == 0, a["errors"]
    # the searches due after the writers ended: there must be some, or the
    # test checks nothing, and each of them was sent and answered
    after = [t for t in late if t > a["writes_done_s"]]
    assert after, a["writes_done_s"]
    s = a["search_ms"]
    assert (s["n_scheduled"], s["n_ok"], s["n_failed"]) == (5, 5, 0), s["failed"]
    rows = a["raw"]["searches"]
    assert [q[0] for q in rows] == late
    assert all(q[3] == 200 and q[1] >= q[0] - 1e-3 and q[2] >= q[1] for q in rows)
    sent_after = [q for q in rows if q[0] in after]
    assert len(sent_after) == len(after) and all(q[1] > a["writes_done_s"] for q in sent_after)
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())


def test_search_schedule_is_poisson_inside_the_window() -> None:
    t = fx.search_schedule(random.Random(1), 50.0, 4.0)
    assert t == sorted(t) and t[0] > 0 and t[-1] < 4.0 and 150 < len(t) < 250
    assert fx.search_schedule(random.Random(1), 0.0, 4.0) == []
    # the same stream gives the same schedule
    assert fx.search_schedule(random.Random(1), 50.0, 4.0) == t


def test_finish_searches_waits_for_the_last_schedule_and_every_answer() -> None:
    """A search due at 0.3 s whose answer takes 0.4 s: finishing at 0.1 s into
    a 0.35 s window still waits for it to be sent and answered."""
    import threading
    import time

    run = fx.Run(port=1, t0=time.perf_counter())
    done: list[float] = []
    stop = threading.Event()

    def slow(c, i):
        time.sleep(0.4)
        done.append(run.now())

    ts = fx.open_loop(run, [0.05, 0.3], slow, 2, stop)
    time.sleep(0.1)
    fx.finish_searches(run, ts, 0.35)
    assert len(done) == 2 and min(done) >= 0.4 and max(done) >= 0.7
    assert not any(t.is_alive() for t in ts)
    assert not stop.is_set()  # finishing never stops the dispatcher early


def test_a_search_to_a_silent_server_is_a_timeout_in_the_summary() -> None:
    import argparse
    import socket
    import threading
    import time

    with socket.socket() as silent:  # accepts the connection, never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen(4)
        run = fx.Run(port=silent.getsockname()[1], t0=time.perf_counter())
        searches: list[list] = [[], []]
        search = fx.background_search(run, [0.0, 0.1], ["graph", "index"], searches)
        assert fx.Client(run.port).timeout == fx.CLIENT_TIMEOUT_S == 120.0
        c = fx.Client(run.port, timeout=0.6)
        th = threading.Thread(target=search, args=(c, 0))
        th.start()
        time.sleep(0.2)
        # sent and waiting: in flight, not "never sent"
        assert searches[0][3] == "in_flight" and searches[0][2] is None
        th.join(10)
    assert searches[0][3] == "timeout" and searches[0][2] >= searches[0][1]
    assert run.errors == {"search": 1}
    args = argparse.Namespace(write_rate=10.0, batch=1, seconds=1.0, probe_ms=50.0)
    sm = fx.summarize(fx.Arm("a", "each", "none", 1.0), args, [], searches, [], run, [], 0.0)
    s = sm["search_ms"]
    assert (s["n_scheduled"], s["n_ok"], s["n_failed"]) == (2, 0, 2)
    assert s["failed"] == {"non_200": 0, "timeout": 1, "error": 0, "in_flight": 0, "not_sent": 1}
    # a search still waiting when the block is summarized counts as failed, in flight
    searches[1] = [0.1, 0.1, None, "in_flight"]
    s = fx.summarize(fx.Arm("a", "each", "none", 1.0), args, [], searches, [], run, [], 0.0)
    assert s["search_ms"]["failed"]["in_flight"] == 1 and s["search_ms"]["n_failed"] == 2


def test_unsent_and_unseen_documents_have_no_visibility_time() -> None:
    import argparse

    args = argparse.Namespace(write_rate=10.0, batch=1, seconds=100.0, probe_ms=50.0)
    docs = [
        fx.Doc(0, "t0", 0.0, sent=0.5, accepted=0.6, seen=3.0, probe_sent=2.9),
        fx.Doc(1, "t1", 1.0, sent=1.0, accepted=1.2, seen=2.0, probe_sent=1.9),
        fx.Doc(2, "t2", 2.0),  # never sent (the run ended first), so never seen
        fx.Doc(3, "t3", 3.0, sent=3.0, accepted=4.5),  # accepted, never seen
    ]
    run = fx.Run(port=0, t0=0.0)
    r = fx.summarize(fx.Arm("a", "each", "none", 0.0), args, docs, [], [], run, [], 99.0)
    assert (r["docs"], r["docs_seen"], r["docs_not_sent"]) == (4, 2, 1)
    v = r["visible_s"]
    # due-to-seen over the seen documents only: 3.0 and 1.0
    assert v["scheduled_to_seen"]["max"] == pytest.approx(3.0)
    assert v["scheduled_to_seen"]["p50"] in (pytest.approx(1.0), pytest.approx(2.0), 3.0)
    assert v["sent_to_seen"]["max"] == pytest.approx(2.5)
    # due-to-accepted over every accepted document, seen or not
    assert v["scheduled_to_accepted"]["max"] == pytest.approx(1.5)
    assert v["over_60s"] == 2  # the unsent and the unseen ones count against the row


def test_the_run_file_records_its_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    got = fx.run_commit()
    if head:
        assert got["commit"] == head and got["commit_source"] == "git rev-parse HEAD"
        assert isinstance(got["commit_dirty"], bool)

    # the checkout's state is passed through as it is
    monkeypatch.setattr(fx, "git_state", lambda root: ("cd" * 20, True))
    assert fx.run_commit() == {
        "commit": "cd" * 20,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": True,
    }
    monkeypatch.setattr(fx, "git_state", lambda root: ("cd" * 20, False))
    assert fx.run_commit()["commit_dirty"] is False
    monkeypatch.undo()

    def no_git(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(fx.subprocess, "run", no_git)
    sha = "ab" * 20
    monkeypatch.setenv("GITHUB_SHA", sha)
    # an offload run's GITHUB_SHA is the offload repository's commit: not used
    monkeypatch.setenv("GITHUB_REPOSITORY", "Savi-Swar/offload")
    assert fx.run_commit() == {"commit": None, "commit_source": None, "commit_dirty": None}
    monkeypatch.setenv("GITHUB_REPOSITORY", "Savi-Swar/search-engine")
    assert fx.run_commit()["commit"] == sha
    monkeypatch.setenv("GITHUB_SHA", "not-a-sha")
    assert fx.run_commit()["commit"] is None


def test_a_document_answered_only_after_the_drain_is_never_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writes are due by 2.5 s and the drain ends 0.5 s after they finish;
    the client refreshes only at 6 s, so no probe can hold a document within
    the drain. The searches are made to finish late (as a server that stalls
    and recovers would make them), so the run goes on to 7 s: the prober must
    stop at the drain deadline, and the documents stay unseen. The deadline
    is read from the run (writes_done_s + drain), not assumed: under load the
    writers have finished over 1.5 s late, which with a 1 s drain and a 5 s
    refresh let the refresh land inside the drain. Whatever the timing, no
    document is marked seen after the deadline; that none is seen at all is
    asserted when the first refresh began after the deadline, as it does
    unless the writers finish over 3 s late."""
    import time

    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    real = fx.finish_searches

    def late(run, s_threads, seconds):
        while run.now() < 7.0:
            time.sleep(0.05)
        real(run, s_threads, seconds)

    monkeypatch.setattr(fx, "finish_searches", late)
    docs = tmp_path / "docs.jsonl"
    write_docs(docs, 400)
    argv = ["run", "--docs", str(docs), "--base", "300", "--preload", "20", "--seconds", "3"]
    argv += ["--write-rate", "2", "--refresh-interval", "6", "--drain", "0.5", "--queries", "20"]
    argv += ["--warm", "2", "--arms", "stall:interval:none:0", "--work-dir", str(tmp_path)]
    argv += ["--results-dir", str(tmp_path / "results"), "--out", "fresh_stall_explore"]
    r = fx.main(argv)
    (a,) = r["arms"]
    assert a["docs"] == 6 and a["docs_not_sent"] == 0 and a["errors"] == {}, a["errors"]
    pr = a["probe"]
    assert pr["until_s"] == pytest.approx(a["writes_done_s"] + 0.5, abs=1e-3)
    # nothing is marked seen after the drain deadline, whatever the timing
    assert all(d[4] is None or d[4] <= pr["until_s"] for d in a["raw"]["docs"])
    refreshes = [e for e in a["raw"]["events"] if e["kind"] == "refresh"]
    assert a["events"]["refreshes"] == len(refreshes) >= 1
    if min(e["start"] for e in refreshes) > pr["until_s"]:
        # the refresh at 6 s made them visible, after the drain: never seen within it
        assert a["docs_seen"] == 0 and a["visible_s"]["over_60s"] == 6
        assert all(d[4] is None for d in a["raw"]["docs"])
    # the prober ran through the writes (nothing was seen, so it kept probing)
    assert pr["requests"] > 0 and pr["last_sent_s"] >= a["writes_done_s"], pr
    # The real check is above: nothing was marked seen after the deadline. In
    # general a round in progress at the deadline still sends its remaining
    # chunks, so there is no bound on the last send; here all 6 tokens fit one
    # chunk, so each send is a round's start, and no round starts once
    # stop_probe is set, one 50 ms sleep step after the deadline (1 s allows
    # for scheduling; a prober that kept going would probe until 7 s).
    assert a["docs"] < fx.PROBE_TOKENS
    assert pr["last_sent_s"] <= pr["until_s"] + 1.0, pr


def test_the_last_probe_sent_is_the_latest_send_time() -> None:
    import argparse

    args = argparse.Namespace(write_rate=10.0, batch=1, seconds=10.0, probe_ms=50.0)
    run = fx.Run(port=0, t0=0.0)
    run.probe_until = 6.0
    probes = [[1.0, 1.1, 1], [5.9, 6.4, 1], [3.0, 3.05, 1]]  # [sent, answered, tokens]
    r = fx.summarize(fx.Arm("a", "each", "none", 0.0), args, [], [], probes, run, [], 5.0)
    assert r["probe"]["last_sent_s"] == 5.9 and r["probe"]["until_s"] == 6.0
    assert r["probe"]["requests"] == 3
    r = fx.summarize(fx.Arm("a", "each", "none", 0.0), args, [], [], [], fx.Run(0, 0.0), [], 5.0)
    assert r["probe"]["last_sent_s"] is None and r["probe"]["until_s"] is None


def test_a_probe_answered_after_the_deadline_marks_nothing_seen() -> None:
    run = fx.Run(port=0, t0=0.0)
    docs = [fx.Doc(i, f"zq0x{i}", 0.0, sent=0.0) for i in range(3)]
    run.sent = {d.tok: d for d in docs}
    hits = {"fx0-0", "fx0-1", "fx0-2"}
    run.probe_until = 10.0
    assert run.mark_seen(["zq0x0"], hits, 0, 9.0, 10.5) == 0  # answered after it
    assert docs[0].seen is None and "zq0x0" in run.sent
    assert run.mark_seen(["zq0x0", "zq0x1"], hits, 0, 9.5, 10.0) == 2  # at the deadline
    assert (docs[0].seen, docs[0].probe_sent) == (10.0, 9.5) and docs[1].seen == 10.0
    assert list(run.sent) == ["zq0x2"]
    assert run.mark_seen(["zq0x2"], {"fx1-2"}, 0, 9.0, 9.1) == 0  # another arm's id
    # before the drain deadline is known every answer counts
    assert fx.Run(port=0, t0=0.0).probe_until == float("inf")
    assert run.probing()
    run.stop_probe.set()
    assert not run.probing()


def test_finish_searches_waits_at_most_270_s_for_the_workers() -> None:
    import time

    class Fake:
        def __init__(self) -> None:
            self.timeouts: list[float] = []

        def join(self, timeout: float) -> None:
            self.timeouts.append(timeout)

    assert fx.finish_bound_s() == 2 * fx.CLIENT_TIMEOUT_S + 30 == 270.0
    run = fx.Run(port=0, t0=time.perf_counter())
    ts = [Fake() for _ in range(4)]
    fx.finish_searches(run, ts, 10.0)
    (d,) = ts[0].timeouts
    assert 39.0 < d <= 40.0  # to the window's end plus 30 s
    for t in ts[1:]:
        (w,) = t.timeouts
        assert 269.0 < w <= 270.0


def test_dirty_means_a_tracked_file_differs_from_the_commit(tmp_path: Path) -> None:
    def git(*a: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    assert fx.git_state(tmp_path) == ("", None)  # not a checkout
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a\n")
    git("add", "a.txt")
    git("commit", "-q", "-m", "a")
    sha, dirty = fx.git_state(tmp_path)
    assert len(sha) == 40 and dirty is False
    (tmp_path / "new.json").write_text("{}")  # untracked: results, data
    assert fx.git_state(tmp_path) == (sha, False)
    (tmp_path / "a.txt").write_text("b\n")  # a tracked file changed
    assert fx.git_state(tmp_path) == (sha, True)
    git("add", "a.txt")  # staged counts too
    assert fx.git_state(tmp_path) == (sha, True)
    git("commit", "-q", "-m", "b")
    sha2, dirty = fx.git_state(tmp_path)
    assert sha2 != sha and dirty is False
    # a corrupt index: rev-parse still answers, status fails, so the state is
    # unknown (and run_commit records no commit), never "clean"
    (tmp_path / ".git" / "index").write_bytes(b"not an index")
    r = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True)
    assert r.returncode == 0
    assert fx.git_state(tmp_path) == ("", None)


def test_a_repo_without_commits_has_no_state(tmp_path: Path) -> None:
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True, capture_output=True)
    # rev-parse HEAD fails (and prints "HEAD"); status alone would say clean
    assert fx.git_state(tmp_path) == ("", None)


def test_a_search_without_an_answer_is_recorded_not_dropped() -> None:
    import socket

    with socket.socket() as silent:  # accepts the connection, never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen(4)
        c = fx.Client(silent.getsockname()[1], timeout=0.2)
        assert fx.search_status(c, "/search?q=x") == "timeout"
    closed = fx.free_port()  # nothing listens there
    assert fx.search_status(fx.Client(closed, timeout=0.2), "/search?q=x") == "error"


def test_out_must_name_an_exploration() -> None:
    with pytest.raises(SystemExit):
        fx.main(["run", "--out", "freshness"])


def _j(name: str) -> dict:
    return json.loads((ROOT / "results" / f"freshness_{name}_explore.json").read_text())


def _arm(name: str, arm: str) -> dict:
    return next(a for a in _j(name)["arms"] if a["arm"] == arm)


def _fragments() -> list[str]:
    """The exploration numbers DESIGN.md's freshness plan quotes, rebuilt from
    the committed raw files."""
    idle, each, grid50 = (_arm("rate10", a) for a in ("idle_each", "each", "interval"))
    nomerge, grid200 = _arm("preload200k", "interval_none"), _arm("preload200k", "interval")
    d50, d200 = _arm("rate10_delay", "interval"), _arm("preload200k_delay", "interval")

    def vis(a: dict) -> str:
        v = a["visible_s"]["scheduled_to_seen"]
        return f"{v['p50']:.3f} / {v['p99']:.3f} / {v['max']:.3f}"

    def srch(a: dict) -> str:
        s = a["search_ms"]["service"]
        return f"{s['p50']:.1f} / {s['p99']:.1f} ms"

    def merges(a: dict) -> str:
        e = a["events"]
        return f"{e['merges']}, median {e['merge_server_s']['p50']:.2f} s"

    bins = each["search_ms"]["service_by_10s"]
    m50, m200 = d50["search_ms"], d200["search_ms"]
    idle_v, each_v = (a["visible_s"]["scheduled_to_seen"] for a in (idle, each))
    demo_base = json.loads((ROOT / "results" / "freshness.json").read_text())["base_docs"]
    return [
        f"| 50k crawled | refresh in every write, idle | {vis(idle)} | - | none |",
        f"| 50k crawled | refresh in every write | {vis(each)} | {srch(each)} | none "
        f"({each['events']['segments_max']} segments at the end) |",
        f"| 50k crawled | refresh every 1 s, crawler's merge rule | {vis(d50)} | {srch(d50)} | "
        f"{merges(d50)} |",
        f"| 200k crawled | refresh every 1 s, no merge | {vis(nomerge)} | {srch(nomerge)} | none "
        f"({nomerge['events']['segments_max']} segments) |",
        f"| 200k crawled | refresh every 1 s, crawler's merge rule | {vis(d200)} | {srch(d200)} | "
        f"{merges(d200)} |",
        f"its p99 was {d200['visible_s']['accepted_to_seen']['p99']:.3f} s while the honest one "
        f"was {d200['visible_s']['scheduled_to_seen']['p99']:.3f} s",
        f"within {each_v['max']:.3f} s loaded and {idle_v['max']:.3f} s idle",
        f"{nomerge['visible_s']['scheduled_to_seen']['p99']:.3f} s at the p99 with no merge",
        f"held {each['events']['segments_max']} segments after 90 s",
        f"rose from {bins[0]['ms']['p99']:.1f} ms (at most {bins[0]['segments_max']} segments) to "
        f"{bins[-1]['ms']['p99']:.1f} ms (at most {bins[-1]['segments_max']}), the p50 from "
        f"{bins[0]['ms']['p50']:.2f} to {bins[-1]['ms']['p50']:.2f} ms",
        f"({d50['visible_s']['scheduled_to_seen']['max']:.3f} s with merges of "
        f"{d50['events']['merge_server_s']['p50']:.2f} s, "
        f"{d200['visible_s']['scheduled_to_seen']['max']:.3f} s with merges of "
        f"{d200['events']['merge_server_s']['p50']:.2f} s)",
        f"took {m50['service_during_merge']['p50']:.1f} ms at the median against "
        f"{m50['service_otherwise']['p50']:.2f} ms otherwise (50k), and "
        f"{m200['service_during_merge']['p50']:.1f} against "
        f"{m200['service_otherwise']['p50']:.2f} ms (200k), where "
        f"{m200['service_during_merge']['n']:,} of {m200['n_ok']:,} searches overlapped one",
        f"that ran {grid200['events']['merges']} merges back to back",
        f"{grid200['visible_s']['over_60s']} of {grid200['docs']} documents took over 60 s",
        f"at 50k: {grid50['visible_s']['scheduled_to_seen']['p99']:.3f} s at the p99",
        f"(the slowest refresh took {nomerge['events']['refresh_server_s']['max']:.3f} s)",
        f"the demo's base has {demo_base:,})",
        f"the first {_j('preload200k')['config']['base']:,} records",
    ]


def test_the_design_note_numbers_follow_from_the_explorations() -> None:
    note = (ROOT / "DESIGN.md").read_text()
    missing = [f for f in _fragments() if f not in note]
    assert not missing, missing


def test_the_explorations_ran_the_setup_the_note_states() -> None:
    for name, preload, refresher, cpu in (
        ("rate10", 50_000, None, "EPYC 9V74"),
        ("preload200k", 200_000, None, "Xeon(R) 6975P-C"),
        ("rate10_delay", 50_000, "fixed-delay", "EPYC 9V74"),
        ("preload200k_delay", 200_000, "fixed-delay", "EPYC 9V45"),
    ):
        r = _j(name)
        c = r["config"]
        assert r["phase"] == "done" and r["kind"] == "exploration, not scored"
        assert r["machine"]["extension_build"] == "release" and cpu in r["machine"]["cpu"]
        assert (c["base"], c["preload"], c["write_rate"], c["batch"]) == (1_000_000, preload, 10, 1)
        assert (c["search_rate"], c["seconds"], c["refresh_interval"], c["probe_ms"]) == (
            50,
            90,
            1,
            50,
        )
        assert c.get("refresher") == refresher  # absent before the option: fixed grid
        assert c["server_cpus"] == "0-2" and c["client_cpus"] == "3" and not c["cs_only"]
        assert r["setup"]["base_docs"] == 1_000_000
        for a in r["arms"]:
            assert a["docs_seen"] == a["docs"] == 900 and a["errors"] in ({}, {"search": 1}), a
    # the demo's base, as the note quotes it
    assert json.loads((ROOT / "results" / "freshness.json").read_text())["base_docs"] == 1_999_486
    # "near a million crawled documents if it stays linear"
    merge = _arm("preload200k_delay", "interval")["events"]["merge_server_s"]["p50"]
    assert round(60 / merge * 200_000, -5) == 1_000_000


def test_the_prediction_is_frozen_and_its_basis_is_the_exploration() -> None:
    from search_engine.bench import freshness60

    d = json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())
    assert d["status"] == "frozen 2026-12-23, before any scored run"
    assert "why_not_frozen" not in d and "51263433356 at 057a4c0" in d["frozen"]
    assert not (ROOT / "results" / "freshness60_prediction_draft.json").exists()
    # its command parses with the harness's own parser into the blocks run
    a = freshness60.command_args(d)
    assert (a["cmd"], a["out"], a["order"]) == (
        "blocks",
        "freshness60",
        "current,tiered,tiered,current",
    )
    assert freshness60.PREDICTION == "freshness60_prediction"
    cur, nm = _arm("preload200k_delay", "interval"), _arm("preload200k", "interval_none")
    b = d["basis"]
    assert b["current_p99_due_to_seen_s_200k"] == round(
        cur["visible_s"]["scheduled_to_seen"]["p99"], 3
    )
    assert b["current_max_due_to_seen_s_200k"] == round(
        cur["visible_s"]["scheduled_to_seen"]["max"], 3
    )
    assert b["current_merge_s_median_200k"] == round(cur["events"]["merge_server_s"]["p50"], 3)
    assert b["current_search_p99_ms_200k"] == round(cur["search_ms"]["service"]["p99"], 1)
    assert b["no_merge_p99_due_to_seen_s_200k"] == round(
        nm["visible_s"]["scheduled_to_seen"]["p99"], 3
    )
    assert b["no_merge_search_p99_ms_200k"] == round(nm["search_ms"]["service"]["p99"], 1)
    # the control's bound sits under what the current code showed
    control = next(c for c in d["claims"] if c["id"] == "current_control")
    assert control["bound"] < b["current_p99_due_to_seen_s_200k"]
    # every basis number is one of the six above, and nothing else
    assert set(b) == {
        "current_p99_due_to_seen_s_200k",
        "current_max_due_to_seen_s_200k",
        "current_merge_s_median_200k",
        "current_search_p99_ms_200k",
        "no_merge_p99_due_to_seen_s_200k",
        "no_merge_search_p99_ms_200k",
    }
    # the basis files ran the scored setup's base, crawled volume, load and CPUs
    for name in ("preload200k_delay", "preload200k"):
        c = _j(name)["config"]
        assert (c["base"], c["preload"]) == (1_000_000, d["run"]["crawled"])


def test_the_draft_command_runs_the_setup_it_states() -> None:
    """run.command, parsed by the harness's own parser, is the setup the
    draft's prose and the explorations state."""
    from search_engine.bench import freshness60

    d = json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())
    run = d["run"]
    a = freshness60.command_args(d)
    assert a["cmd"] == "blocks" and a["out"] == "freshness60"
    assert run["command"].split("&&")[-1].strip().startswith("uv run --no-sync python -B -m ")
    # the explorations' fetch and install steps, unchanged
    explored = _j("preload200k_delay")["config"]
    assert a["base"] == explored["base"] == 1_000_000 and "1,000,000" in run["base"]
    assert a["preload"] == run["crawled"] == 200_000 and not a["cs_only"]
    assert a["docs"] == explored["docs"] == "data/arxiv"
    assert a["write_rate"] == float(run["writes"].split()[0]) and a["batch"] == 1
    assert a["search_rate"] == float(run["searches"].split()[0])
    assert a["refresh_interval"] == 1.0 and run["refresh"] == "every 1 s, fixed delay"
    assert (
        a["refresher"] == "fixed-delay"
        and a["probe_ms"] == 50.0
        and "50 ms probe" in run["measure"]
    )
    assert (a["server_cpus"], a["client_cpus"]) == (
        explored["server_cpus"],
        explored["client_cpus"],
    )
    order, each = run["blocks"].split("; ")
    assert a["order"].split(",") == [x.strip() for x in order.split(",")]
    assert a["seconds"] == float(each.split(" s of writes each")[0]) == 120.0
    arms = {x.name: x for x in fx.parse_arms(a["arms"], a["search_rate"])}
    assert set(arms) == set(run["arms"]) == {"current", "tiered"}
    assert (arms["current"].policy, arms["current"].merge) == ("interval", "merge8")
    assert (arms["tiered"].policy, arms["tiered"].merge) == ("server", "tiered")
    for name, x in arms.items():
        assert f"arm spec {name}:{x.policy}:{x.merge} " in run["arms"][name]
        assert x.search_rate == 50.0
    assert a == {
        **vars(fx.parser().parse_args(["blocks"])),
        "docs": "data/arxiv",
        "server_cpus": "0-2",
        "client_cpus": "3",
    }
    # the scorer is the draft's claims and row decision (it refuses otherwise)
    freshness60.check_claims(d)
    # the job estimate's setup range, from the four explorations' setup timings
    setups = [
        sum(_j(n)["setup"][k] for k in ("load_docs_s", "base_build_s", "preload_build_s"))
        for n in ("rate10", "preload200k", "rate10_delay", "preload200k_delay")
    ]
    job = run["expected_job"]
    assert f"took {min(setups):.0f} to {max(setups):.0f} s" in job["how"]
    assert job["minutes"] < job["timeout_minutes"] <= 40
    assert "no split" in job["how"]
    # every change from the draft says why, and no claim or bound is among them
    assert all(c["what"] and c["why"] for c in d["changes_from_draft"])


def test_the_rows_added_bound_and_scale_follow_from_the_runs() -> None:
    """'What the row is scored on': its figures, and the draft's row decision."""
    note = (ROOT / "DESIGN.md").read_text()
    i = note.index("**What the row is scored on")
    para = note[i : note.index("**Next scored step", i)]
    each, d50, d200 = (
        _arm("rate10", "each"),
        _arm("rate10_delay", "interval"),
        _arm("preload200k_delay", "interval"),
    )
    bins = each["search_ms"]["service_by_10s"]
    for f in (
        f"{d200['visible_s']['scheduled_to_seen']['max']:.3f} s at the worst",
        f"({each['events']['segments_max']} after 90 s, the search p99 climbing to "
        f"{bins[-1]['ms']['p99']:.1f} ms)",
        f"{d50['search_ms']['service']['p99']:.1f} ms at 50,000 crawled and "
        f"{d200['search_ms']['service']['p99']:.1f} ms at 200,000",
        f"on a {_j('preload200k_delay')['config']['base']:,}-document base with "
        f"{_j('preload200k_delay')['config']['preload']:,} crawled",
        "end-to-end p99 under 100 ms of goal 5 (section 1)",
    ):
        assert f in para, f
    assert (
        "5. Serve a 2M-document demo (arXiv CS abstracts) with end-to-end p99 under 100 ms." in note
    )
    d = json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())
    claims = {c["id"]: c for c in d["claims"]}
    # the fourth, added before freezing, from review: no search left unanswered
    assert set(d["row_decision"]["met_if_all_hold"]) == {
        "seen_all",
        "tiered_max_60",
        "tiered_search_p99_100",
        "tiered_search_failed",
    }
    assert (claims["tiered_search_failed"]["op"], claims["tiered_search_failed"]["bound"]) == (
        "eq",
        0,
    )
    assert "names the four that decide the row" in note
    assert (claims["tiered_max_60"]["bound"], claims["tiered_search_p99_100"]["bound"]) == (60, 100)
    # today's code misses the added bound while merging, and passes 60 s
    assert d200["search_ms"]["service"]["p99"] > 100
    assert d200["visible_s"]["scheduled_to_seen"]["max"] < 60


def test_the_refresher_defaults_to_fixed_delay_and_merge_rule_is_the_crawlers() -> None:
    import inspect

    from search_engine.crawl import Crawler

    assert fx.parser().parse_args(["run"]).refresher == "fixed-delay"
    default = inspect.signature(Crawler.__init__).parameters["max_segments"].default
    assert fx.MAX_SEGMENTS == default == 8


def test_summarize_counts_from_the_schedule_and_keeps_windows_apart() -> None:
    import argparse

    args = argparse.Namespace(write_rate=10.0, batch=1, seconds=100.0, probe_ms=50.0)
    arm = fx.Arm("a", "interval", "merge8", 5.0)
    docs = [
        # due at 0, sent at 1 (late), accepted at 1.1, seen at 2
        fx.Doc(0, "t0", 0.0, sent=1.0, accepted=1.1, seen=2.0, probe_sent=1.9),
        # seen 70 s after it was due
        fx.Doc(1, "t1", 1.0, sent=1.0, accepted=1.0, seen=71.0, probe_sent=70.9),
        # never seen
        fx.Doc(2, "t2", 2.0, sent=2.0, accepted=2.0),
    ]
    run = fx.Run(port=0, t0=0.0)
    run.events = [
        {"kind": "refresh", "start": 10.0, "end": 10.5, "server_s": 0.4},
        {"kind": "merge", "start": 20.0, "end": 25.0, "server_s": 4.9},
    ]
    searches = [
        [30.0, 30.0, 30.002, 200],  # otherwise: 2 ms
        [10.0, 10.1, 10.3, 200],  # overlaps the refresh: 200 ms
        [21.0, 21.0, 21.4, 200],  # overlaps the merge: 400 ms
        [40.0, 40.0, 49.0, 500],  # failed: 9 s, not a search time
        [],  # never sent
        [50.0, 50.0, 290.0, "timeout"],  # no answer: not a search time either
        [60.0, 60.0, 60.1, "error"],
    ]
    r = fx.summarize(arm, args, docs, searches, [], run, [], 99.0)
    v = r["visible_s"]
    assert v["scheduled_to_seen"]["p50"] == pytest.approx(2.0)  # from sched, not sent
    assert v["scheduled_to_seen"]["max"] == pytest.approx(70.0)
    assert v["sent_to_seen"]["p50"] == pytest.approx(1.0)
    assert v["over_60s"] == 2  # one late, one never seen
    s = r["search_ms"]
    assert (s["n_scheduled"], s["n_ok"], s["n_failed"]) == (7, 3, 4)
    assert s["failed"] == {"non_200": 1, "timeout": 1, "error": 1, "in_flight": 0, "not_sent": 1}
    # service time runs from the send, not from the scheduled time ("the time
    # from sending a GET /search to its response"): 2, 200 and 400 ms answered
    assert s["service"]["p50"] == pytest.approx(200.0)
    assert s["from_scheduled"]["p50"] == pytest.approx(300.0)
    assert s["client_timeout_s"] == fx.CLIENT_TIMEOUT_S
    assert s["service"]["max"] == pytest.approx(400.0)
    assert s["service_otherwise"]["n"] == 1
    assert s["service_otherwise"]["max"] == pytest.approx(2.0)
    assert s["service_during_refresh"]["max"] == pytest.approx(200.0)
    assert s["service_during_merge"]["max"] == pytest.approx(400.0)
    assert r["docs_seen"] == 2 and r["events"]["merges"] == 1


def _configs() -> dict:
    """The four runner explorations' shared load settings (asserted equal)."""
    keys = ("server_cpus", "client_cpus", "write_rate", "search_rate", "seconds", "probe_ms")
    cs = [_j(n)["config"] for n in ("rate10", "preload200k", "rate10_delay", "preload200k_delay")]
    shared = {k: cs[0][k] for k in keys}
    assert all({k: c[k] for k in keys} == shared for c in cs)
    return shared


def _cpu(name: str, vendor: bool) -> str:
    cpu = _j(name)["machine"]["cpu"].replace("(R)", "").replace("Intel ", "")
    cpu = " ".join(w for w in cpu.split() if not w.endswith("-Core") and w != "Processor")
    return cpu if vendor else cpu.removeprefix("AMD ")


def test_the_note_text_follows_from_the_run_configs_and_the_draft() -> None:
    note = (ROOT / "DESIGN.md").read_text()
    sec = note[note.index("## 10. Plan: updates visible within 60 s") :]
    i = sec.index("**What the row is scored on")
    para = sec[i : sec.index("**Next scored step", i)]
    nxt = sec[sec.index("**Next scored step") :]
    c = _configs()
    lo, hi = c["server_cpus"].split("-")
    demo_base = json.loads((ROOT / "results" / "freshness.json").read_text())["base_docs"]
    in_sec = [
        f"(server on vCPUs {lo} to {hi}, client on {c['client_cpus']})",
        f"writes ({c['write_rate']:g} documents a second",
        f"searches ({c['search_rate']:g} a second",
        f"{c['seconds']:g} s of writes, then a drain",
        f"every {c['probe_ms']:g} ms; that is the resolution",
        f"`results/freshness_rate10_explore.json` ({_cpu('rate10', True)})",
        f"`freshness_preload200k_explore.json` ({_cpu('preload200k', False)})",
        f"`freshness_rate10_delay_explore.json` ({_cpu('rate10_delay', False)})",
        f"`freshness_preload200k_delay_explore.json` ({_cpu('preload200k_delay', False)})",
    ]
    # "60 s is reached near a million crawled documents if it stays linear"
    d200 = _arm("preload200k_delay", "interval")
    crawled = _j("preload200k_delay")["config"]["preload"]
    est = round(60 / d200["events"]["merge_server_s"]["p50"] * crawled, -5)
    words = {1_000_000: "a million"}[est]
    in_sec.append(f"60 s is reached near {words} crawled documents if it stays linear")
    missing = [f for f in in_sec if f not in sec]
    assert not missing, missing

    d = json.loads((ROOT / "results" / "freshness60_prediction.json").read_text())
    b = {x["id"]: x["bound"] for x in d["claims"]}
    run = d["run"]
    w = int(run["writes"].split()[0])
    q = int(run["searches"].split()[0])
    order, each = run["blocks"].split("; ")
    secs = int(each.split(" s of writes each")[0])
    assert (w, q, run["crawled"]) == (c["write_rate"], c["search_rate"], crawled)
    in_para = [
        f"in one window with {w:g} writes and {q:g} searches a second",
        f"The demo's base is {demo_base:,} documents;",
        f"the largest due-to-seen is under {b['tiered_max_60']:g} s",
        f"the searches' p99 is under {b['tiered_search_p99_100']:g} ms",
        f"(p99 due-to-seen under {b['tiered_p99_2']:g} s, search p99 under "
        f"{b['tiered_search_p99']:g} ms)",
    ]
    in_next = [
        f"{run['crawled']:,} crawled, {w:g} writes and {q:g} searches a second",
        f"in blocks {order}, {secs} s each",
        f"the maximum due-to-seen under {b['tiered_max_60']:g} s and the p99 under "
        f"{b['tiered_p99_2']:g} s in each `tiered` block",
        f"search p99 under {b['tiered_search_p99']:g} ms in each `tiered` block",
        f"p99 due-to-seen over {b['current_control']:g} s",
    ]
    missing = [f for f in in_para if f not in para] + [f for f in in_next if f not in nxt]
    assert not missing, missing
    assert (b["tiered_p99_2"], b["tiered_search_p99"], b["current_control"]) == (2.0, 50, 8.0)
    assert (b["tiered_max_60"], b["tiered_search_p99_100"], b["seen_all"]) == (60, 100, 0)


def test_the_runner_smoke_ran_both_arms_in_blocks() -> None:
    """results/freshness60_smoke.json (offload 51263433356 at 057a4c0): a
    pipeline check at small scale on Linux; its timings are not read."""
    r = json.loads((ROOT / "results" / "freshness60_smoke.json").read_text())
    c = r["config"]
    assert r["phase"] == "done" and r["machine"]["extension_build"] == "release"
    assert (c["base"], c["preload"], c["seconds"]) == (20_000, 5_000, 30)
    assert r["order"] == ["current", "tiered", "tiered", "current"]
    assert [(b["block"], b["arm"]) for b in r["blocks"]] == list(enumerate(r["order"]))
    for b in r["blocks"]:
        u = b["upkeep"]
        assert b["docs"] == b["docs_seen"] == 300 and b["errors"] == {}
        assert u["refresh_errors"] == 0 and u["merge_errors"] == 0 and u["merges"] >= 1
        side = "server" if b["arm"] == "tiered" else "client"
        assert (u["refresh_source"], u["merge_source"]) == (side, side)
        assert u["health_live"]["merge_policy"] == ("tiered" if side == "server" else None)
