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
    saved = json.loads((tmp_path / "results" / "fresh_test_explore.json").read_text())
    assert saved["phase"] == "done"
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
