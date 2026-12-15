"""results/marco_v2_ties_outcome.json: recomputed from the rerun; its prose built from the files."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import pytest

from search_engine.bench.marco_v2_outcome import ties_outcome

RESULTS = Path(__file__).resolve().parents[1] / "results"
ARMS = ("exact_trec", "exact_anserini", "lucene_trec", "lucene_anserini")


def committed(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def raw() -> dict[str, Any]:
    with gzip.open(RESULTS / "marco_v2_ties_raw.json.gz") as f:
        return json.loads(f.read())


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = (
        committed("marco_v2_ties"),
        committed("marco_v2_ties_prediction"),
        committed("marco_v2_ties_outcome"),
    )
    for key, value in ties_outcome(pred, run, raw()).items():
        assert out[key] == value, key
    assert (out["held"], out["of"]) == (16, 18)
    assert out["missed"] == ["lucene_trec_dev_mrr100", "lucene_trec_dev2_mrr100"]
    # the run is the predicted command, whole, on a release build on a runner
    assert pred["command"].count(" ".join(run["argv"])) == 1
    assert run["phase"] == "done" and run["limit"] == 138_364_198
    assert run["machine"]["extension_build"] == "release"
    assert run["where"] == "GitHub Actions ubuntu-latest"
    assert run["bm25"] == {"k1": 0.9, "b": 0.4}
    # the arms' exact_trec is the run's ordinary retrieval, and the raw file
    # averages to the summary
    r, rw = run["retrieval"], raw()
    for name in ("dev", "dev2"):
        for k in ("rr100", "r100", "r1000"):
            assert run["arms"]["exact_trec"][name][k] == r[name][k]
        for arm in ARMS:
            for k in ("rr100", "r100", "r1000"):
                xs = rw["arms"][arm][name][k]
                assert len(xs) == r[name]["kept"]
                assert sum(xs) / len(xs) == pytest.approx(run["arms"][arm][name][k], abs=1e-12)
        for norms in ("exact", "lucene"):
            assert rw["hits"][norms][name]["qid"] == rw[name]["qid"]


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number."""
    run, pred, out = (
        committed("marco_v2_ties"),
        committed("marco_v2_ties_prediction"),
        committed("marco_v2_ties_outcome"),
    )
    full = committed("marco_v2_full")
    v, ch, rc, kh, st = (
        out[k] for k in ("values", "changed", "resort_check", "kept_hits", "pushed")
    )
    et, ea, lt, la = (v[a] for a in ARMS)
    ref, ix, c = pred["reference"], run["index"], {x["id"]: x for x in pred["claims"]}
    x, y = ch["dev"]["exact_trec->exact_anserini"], ch["dev2"]["exact_trec->exact_anserini"]
    lx, ly = ch["dev"]["exact_trec->lucene_trec"], ch["dev2"]["exact_trec->lucene_trec"]
    mb = (RESULTS / "marco_v2_ties_raw.json.gz").stat().st_size / 1e6

    def pct(share: float) -> str:
        return f"{100 * share:.0f}%"

    return {
        "order_of_events": [
            "The prediction (db69f73)",  # a commit, not a measurement
            f"at {st['prediction'][11:]} on {st['prediction'][:10]},",
            "(offload 49647652237)",
            f"at {st['run_created'][11:]}",
            f"finished at {st['run_finished'][11:]}",
            "its command returned 0",
        ],
        "reading": [
            f"{out['held']} of {out['of']} claims held",
            f"bring MRR@100 to within {c['lucene_trec_dev_mrr100']['tolerance']} of Anserini's, "
            f"given "
            f"{c['lucene_trec_dev_mrr100']['p']:.2f} each",
            f"the same {ix['docs']:,} passages, {ix['terms']:,} terms, {ix['postings']:,} "
            f"postings and {ix['file_bytes']:,} bytes",
            f"({run['machine']['cpu']}; the first run had {full['machine']['cpu']})",
            f"gave its MRR@100 to the last bit on both sets: {et['dev']['mrr100']!r} on dev and "
            f"{et['dev2']['mrr100']!r} on dev2",
            f"MRR@100 is {ea['dev']['mrr100']:.5f} on dev and {ea['dev2']['mrr100']:.5f} on dev2: "
            f"{ea['dev']['mrr100_under_reference']:.5f} and "
            f"{ea['dev2']['mrr100_under_reference']:.5f} under Anserini's "
            f"{ref['dev']['mrr100']:.4f} and {ref['dev2']['mrr100']:.4f}, closing "
            f"{pct(ea['dev']['share_of_gap_closed'])} and {pct(ea['dev2']['share_of_gap_closed'])}",
            f"{x['up'] + x['down']} dev queries ({x['up']} up, {x['down']} down) and "
            f"{y['up'] + y['down']} dev2 queries ({y['up']} up, {y['down']} down)",
            f"moved MRR@100 by {lt['dev']['mrr100'] - et['dev']['mrr100']:+.5f} on dev and "
            f"{lt['dev2']['mrr100'] - et['dev2']['mrr100']:+.5f} on dev2, changing the "
            f"reciprocal rank of {lx['up'] + lx['down']} and {ly['up'] + ly['down']} queries",
            f"give {la['dev']['mrr100']:.5f} on dev and {la['dev2']['mrr100']:.5f} on dev2, "
            f"{la['dev']['mrr100_under_reference']:.5f} and "
            f"{la['dev2']['mrr100_under_reference']:.5f} under Anserini's, closing "
            f"{pct(la['dev']['share_of_gap_closed'])} and {pct(la['dev2']['share_of_gap_closed'])}",
            f"R@100 is {la['dev']['r100']:.4f} and {la['dev2']['r100']:.4f} against Anserini's "
            f"{ref['dev']['r100']:.4f} and {ref['dev2']['r100']:.4f}, and R@1000 "
            f"{la['dev']['r1000']:.4f} and {la['dev2']['r1000']:.4f} against "
            f"{ref['dev']['r1000']:.4f} and {ref['dev2']['r1000']:.4f}",
            f"What is left, {la['dev']['mrr100_under_reference']:.4f} on dev and "
            f"{la['dev2']['mrr100_under_reference']:.4f} on dev2",
            f"{kh['exact']['dev']['mean']:.1f} hits a dev query on average "
            f"({kh['exact']['dev']['min']} to {kh['exact']['dev']['max']}), {mb:.1f} MB",
            "in trec_eval's first 100",  # MRR@100's cut
            "left R@1000 unchanged",  # the recall's cut
            f"({rc['exact']['dev']['queries']:,} dev and {rc['exact']['dev2']['queries']:,} dev2 "
            f"queries with exact lengths, {rc['lucene']['dev']['queries']:,} and "
            f"{rc['lucene']['dev2']['queries']:,} with the norms)",
        ],
        "against_my_expectations": [
            f"I gave Anserini's tie order {c['exact_anserini_dev_mrr100']['p']:.2f} to close the "
            f"gap to within {c['exact_anserini_dev_mrr100']['tolerance']}",
            f"I gave the norms alone {c['lucene_trec_dev_mrr100']['p']:.2f}",
            "MS MARCO v1",  # a collection's name
            "moved MRR@100 by less than 0.0002",  # checked against the data below
            f"I gave the exact arm {c['exact_trec_dev_mrr100']['p']:.2f}",
        ],
        "decisions": ["each arm's MRR@100"],  # the measure's name
        "limits": [
            "(its main branch, read on 2026-12-15)",
            "this engine's 32-bit scores by k1 + 1,",  # the float width; Lucene's scale
            "and 32-bit scores",
        ],
    }


def test_the_figures_in_the_outcomes_prose_come_from_the_run() -> None:
    out = committed("marco_v2_ties_outcome")
    keys = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
    frags = outcome_fragments()
    for key in keys:
        text = " ".join(out[key])
        spans = []
        for fragment in frags.get(key, []):
            assert text.count(fragment) == 1, fragment
            at = text.index(fragment)
            spans.append((at, at + len(fragment)))
        loose = [
            text[max(0, m.start() - 30) : m.end() + 10]
            for m in re.finditer(r"(?<![A-Za-z@])\d[\d,]*(?:\.\d+)?", text)
            if not any(a <= m.start() and m.end() <= b for a, b in spans)
        ]
        assert loose == [], key


def test_what_the_outcomes_sentences_say_beyond_their_numbers() -> None:
    run, out = committed("marco_v2_ties"), committed("marco_v2_ties_outcome")
    v, ch, rc, st = out["values"], out["changed"], out["resort_check"], out["pushed"]
    # the prediction was on GitHub before the run was created
    assert (
        st["prediction"] < st["run_created"] < run["generated_at"][:19] + "Z" < st["run_finished"]
    )
    # "has the whole-collection run's recorded sizes", "the same size for every
    # section", "on another runner CPU"
    assert all(out["same_index_sizes_as_full_run"].values())
    assert set(out["same_index_sizes_as_full_run"]) >= {"file_bytes", "sections"}
    assert out["cpu"] != out["full_run_cpu"]
    # "gave its MRR@100 to the last bit"
    full = committed("marco_v2_full")["retrieval"]
    for s in ("dev", "dev2"):
        assert v["exact_trec"][s]["mrr100"] == full[s]["rr100"]
        # "left R@1000 unchanged on both sets"
        assert v["exact_anserini"][s]["r1000"] == v["exact_trec"][s]["r1000"]
        assert v["lucene_anserini"][s]["r1000"] == v["lucene_trec"][s]["r1000"]
        # "on each set more queries moved up than down"
        moved = ch[s]["exact_trec->exact_anserini"]
        assert moved["up"] > moved["down"]
        # "by less than 0.0002"
        assert abs(v["lucene_trec"][s]["mrr100"] - v["exact_trec"][s]["mrr100"]) < 0.0002
        # "The tie order is the main cause": it closes most of the gap on each set,
        # the norms little
        assert v["exact_anserini"][s]["share_of_gap_closed"] > 0.8
        assert abs(v["lucene_trec"][s]["share_of_gap_closed"]) < 0.1
        # "under Anserini's" in every arm
        for arm in ARMS:
            assert v[arm][s]["mrr100_under_reference"] > 0
    # "for every query with a judged passage in trec_eval's first 100"
    for norms in ("exact", "lucene"):
        for s in ("dev", "dev2"):
            assert rc[norms][s]["same_reciprocal_rank"] == rc[norms][s]["queries"] > 0
    text = " ".join(" ".join(out[k]) for k in ("reading", "against_my_expectations", "limits"))
    for phrase in (
        "The tie order is the main cause of the whole-collection run's two misses",
        "is not explained here",
        "gave its MRR@100 to the last bit on both sets",
        "on another runner CPU",
        "left R@1000 unchanged on both sets",
        "on each set more queries moved up than down",
        "for every query with a judged passage in trec_eval's first 100",
        "so a later question about the order is a re-sort, not a rebuild",
        "not run, and the version behind the published numbers is not checked",
        "not with its run query by query",
    ):
        assert text.count(phrase) == 1, phrase


def test_the_whole_collection_outcome_has_a_dated_addendum_from_this_run() -> None:
    full, out = committed("marco_v2_full_outcome"), committed("marco_v2_ties_outcome")
    v = out["values"]
    text = " ".join(full["addenda"])
    assert all(a.startswith("2026-12-15: ") for a in full["addenda"])
    for s in ("dev", "dev2"):
        x = v["exact_anserini"][s]
        assert text.count(f"{x['mrr100']:.4f} on {s}") == 1
    assert (
        f"{v['exact_anserini']['dev']['mrr100_under_reference']:.4f} and "
        f"{v['exact_anserini']['dev2']['mrr100_under_reference']:.4f} under Anserini's"
    ) in text
    most = max(
        abs(v["lucene_trec"][s]["mrr100"] - v["exact_trec"][s]["mrr100"]) for s in ("dev", "dev2")
    )
    assert most < 0.0002 and text.count("by less than 0.0002") == 1
    assert "the claims stay as scored" in text
    assert "each query's metric values" in text
