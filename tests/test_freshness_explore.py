"""bench/freshness_explore.py: its pieces, one small run end to end over HTTP,
and the numbers DESIGN.md's freshness plan quotes, rebuilt from the committed
exploration files."""

from __future__ import annotations

import json
import random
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


def test_windows_and_bins() -> None:
    assert fx.overlaps(1.0, 2.0, [(1.5, 3.0)])
    assert not fx.overlaps(1.0, 2.0, [(2.0, 3.0)])
    done = [[0.0, 1.0, 1.01, 200], [0.0, 12.0, 12.1, 200], [0.0, 13.0, 13.2, 200]]
    states = [{"t": 1.0, "segments": 2}, {"t": 11.0, "segments": 5}, {"t": 15.0, "segments": 4}]
    bins = fx.by_bins(done, states, 20.0)
    assert [b["segments_max"] for b in bins] == [2, 5]
    assert bins[0]["ms"]["n"] == 1 and bins[1]["ms"]["n"] == 2
    assert bins[1]["ms"]["max"] == pytest.approx(200.0)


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
            "0.25",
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
    # the crawler's rule: a merge once more than 8 segments sit on the base
    assert interval["events"]["merges"] >= 1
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
            assert not nxt or nxt[0]["start"] >= e["end"] + 0.25 - 0.002, (e, nxt[0])
    text = (tmp_path / "results" / "fresh_test_explore.json").read_text()
    saved = json.loads(text)
    assert saved["phase"] == "done"
    assert saved["config"]["refresher"] == "fixed-delay"
    # no local paths in a file meant to be committed
    assert not {"work_dir", "results_dir"} & set(saved["config"])
    # (the input file's own path is recorded as given; nothing else local)
    assert str(tmp_path) not in text.replace(str(docs), "")
    assert not any(p.name.startswith("fresh-") for p in tmp_path.iterdir())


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


def test_the_draft_prediction_is_marked_not_frozen_and_its_basis_is_the_exploration() -> None:
    d = json.loads((ROOT / "results" / "freshness60_prediction_draft.json").read_text())
    assert d["status"] == "draft, not yet frozen"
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
    d = json.loads((ROOT / "results" / "freshness60_prediction_draft.json").read_text())
    claims = {c["id"]: c for c in d["claims"]}
    assert set(d["row_decision"]["met_if_all_hold"]) == {
        "seen_all",
        "tiered_max_60",
        "tiered_search_p99_100",
    }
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
    ]
    r = fx.summarize(arm, args, docs, searches, [], run, [], 99.0)
    v = r["visible_s"]
    assert v["scheduled_to_seen"]["p50"] == pytest.approx(2.0)  # from sched, not sent
    assert v["scheduled_to_seen"]["max"] == pytest.approx(70.0)
    assert v["sent_to_seen"]["p50"] == pytest.approx(1.0)
    assert v["over_60s"] == 2  # one late, one never seen
    s = r["search_ms"]
    assert (s["n_scheduled"], s["n_ok"]) == (5, 3)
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

    d = json.loads((ROOT / "results" / "freshness60_prediction_draft.json").read_text())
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
