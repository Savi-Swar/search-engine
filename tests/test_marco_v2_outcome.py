"""results/marco_v2_scale_outcome.json: recomputed from the run; its prose built from the files."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import pytest

from search_engine.bench.marco_v2_outcome import held, outcome, rank_correlation, thirds

ROOT = Path(__file__).resolve().parent.parent

RESULTS = Path(__file__).resolve().parents[1] / "results"
GIB = 2**30
WORDS = {1: "One"}


def committed(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_helpers() -> None:
    assert rank_correlation([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert rank_correlation([4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert rank_correlation([1.0, 1.0, 1.0]) == 0.0
    assert [len(t) for t in thirds(list(range(100)))] == [33, 33, 34]
    c = {
        "claim": "x is above the whole collection's 0.07 and at most 0.2",
        "low": 0.07,
        "high": 0.2,
    }
    assert held(c, 0.07) is False and held(c, 0.08) is True and held(c, 0.3) is False
    assert held({"claim": "x is between 1 and 2", "low": 1, "high": 2}, 1) is True
    assert held(c, None) is None


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = (
        committed("marco_v2_scale"),
        committed("marco_v2_scale_prediction"),
        committed("marco_v2_scale_outcome"),
    )
    for key, value in outcome(pred, run).items():
        assert out[key] == value, key
    assert (out["held"], out["of"], out["missed"], out["not_scored"]) == (13, 13, [], [])
    assert out["next_size"]["go"] is True
    # the run is the predicted command, whole, on a release build on a runner
    assert run["argv"] == ["--out", "marco_v2_scale", "--drop-index", "--drop-corpus"]
    assert run["phase"] == "done" and run["limit"] == 50_000_000 and run["part_docs"] == 500_000
    assert run["machine"]["extension_build"] == "release"
    assert run["where"] == "GitHub Actions ubuntu-latest"
    assert run["bm25"] == {"k1": 0.9, "b": 0.4}
    assert run["corpus"]["tar"].endswith("/msmarco_v2_passage.tar")
    assert all(p["peak_is_part"] for p in run["parts"])
    assert all(p["docs"] == 500_000 for p in run["parts"])
    assert run["phases"]["merge"]["peak_is_phase"] is True
    assert run["loaded"] == {"is_mapped": True, "is_packed": True, "heap_bytes": 0}
    # the raw per-query file agrees with the summary
    with gzip.open(RESULTS / "marco_v2_scale_raw.json.gz") as f:
        raw = json.loads(f.read())
    for name in ("dev", "dev2"):
        r = run["retrieval"][name]
        assert len(raw[name]["qid"]) == r["kept"] == len(set(raw[name]["qid"]))
        for key in ("rr100", "r100", "r1000"):
            xs = raw[name][key]
            assert sum(xs) / len(xs) == pytest.approx(r[key], abs=1e-12)


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number."""
    run, pred, out = (
        committed("marco_v2_scale"),
        committed("marco_v2_scale_prediction"),
        committed("marco_v2_scale_outcome"),
    )
    v, rep, ns = out["values"], out["reported"], out["next_size"]
    claim = {c["id"]: c for c in pred["claims"]}
    b, r, q, c = run["build_summary"], run["retrieval"], run["query_time"], run["corpus"]
    pk, hd, o = rep["part_peaks"], rep["held_after_part"], rep["over_reference"]
    per_file = sorted({n for n in c["passages_by_file"].values() if n})
    last = rep["files_used"] - 1
    ratio = pred["next_size_rule"]["passages"] / v["passages"]
    wiki = committed("wiki_scale")
    us_wiki = wiki["build_summary"]["add_build_save_s"] / wiki["index"]["postings"] * 1e6
    us_here = b["add_build_save_s"] / run["index"]["postings"] * 1e6
    stamp = out["pushed"]
    return {
        "order_of_events": [
            f"The prediction ({pred_sha()})",
            f"at {stamp['prediction'][11:]} on {stamp['prediction'][:10]},",
            "(offload 49365703120)",  # an id, not a measurement
            f"created at {stamp['run_created'][11:]}",
            f"finished at {stamp['run_finished'][11:]}",
            "its command returned 0",
            f"the first {400_000:,} passages that the prediction describes",
        ],
        "reading": [
            f"{out['held']} of {out['of']} claims held.",
            f"The first {v['passages']:,} passages are files 00 to {last:02d} whole",
            f"each holds {per_file[0]:,} passages",
            f"at the end of file {last:02d}, and file {last + 1:02d}, fetched ahead, was not read",
            f"from {pk['first_gib']:.3f} GiB in the first part to at most "
            f"{pk['largest_gib']:.3f} GiB (part {pk['largest_part']}, counting from 0)",
            f"By thirds of the {pk['parts']} parts ({pk['thirds_sizes'][0]}, "
            f"{pk['thirds_sizes'][1]} and {pk['thirds_sizes'][2]}) they average "
            f"{pk['thirds_mean_gib'][0]:.3f}, {pk['thirds_mean_gib'][1]:.3f} and "
            f"{pk['thirds_mean_gib'][2]:.3f} GiB",
            f"is {pk['rank_correlation']:.2f} over all parts and "
            f"{pk['thirds_rank_correlation'][0]:.2f}, {pk['thirds_rank_correlation'][1]:.2f} "
            f"and {pk['thirds_rank_correlation'][2]:.2f} within the thirds",
            f"averages {hd['thirds_mean_gib'][0]:.3f}, {hd['thirds_mean_gib'][1]:.3f} and "
            f"{hd['thirds_mean_gib'][2]:.3f} GiB by thirds (rank correlation "
            f"{hd['rank_correlation']:.2f} over all parts)",
            f"peaked at {v['merge_anon_gib']:.2f} GiB, of which "
            f"{rep['held_after_last_part_gib']:.2f} GiB was held",
            f"the merge added {rep['merge_added_gib']:.2f} GiB",
            f"The build's resident peak, {v['build_peak_gib']:.2f} GiB, is the merge's",
            f"On the {r['dev']['kept']:,} dev queries",
            f"MRR@100 is {r['dev']['rr100']:.4f} and R@1000 {r['dev']['r1000']:.4f}",
            f"on dev2's {r['dev2']['kept']:,}, {r['dev2']['rr100']:.4f} and "
            f"{r['dev2']['r1000']:.4f}",
            "Over the whole collection's published BM25 these are "
            f"{o['dev']['mrr100']:.2f} and {o['dev']['r1000']:.2f} times on dev and "
            f"{o['dev2']['mrr100']:.2f} and {o['dev2']['r1000']:.2f} times on dev2",
            f"with {ratio:.1f} times fewer passages",
            f"{WORDS[fewer()]} dev query returned fewer than {r['depth']:,} hits",
            f"The build took {b['add_build_save_s']:,.0f} s ({b['parts_s']:,.0f} s for the "
            f"parts, {b['merge_s']:.0f} s for the merge)",
            f"the fetch of {rep['fetch_gb']:.2f} GB, with the member table and the query and "
            f"judgment files, took {rep['fetch_s']:.0f} s",
            f"A query took {q['k10']['mean_ms_median']:.1f} ms at 10 results and "
            f"{q['k100']['mean_ms_median']:.1f} ms at 100,",
        ],
        "against_my_expectations": [
            f"the build took {v['build_s']:,.0f} s against my {claim['build_s']['expect']:,},",
            f"the merge's anonymous memory {v['merge_anon_gib']:.2f} GiB against "
            f"{claim['merge_anon_gib']['expect']:.1f}",
            f"the build's peak {v['build_peak_gib']:.2f} GiB against "
            f"{claim['build_peak_gib']['expect']:.1f}",
            f"a query {v['query_ms_k10']:.1f} ms against {claim['query_ms_k10']['expect']:.0f}",
            f"({v['dev_mrr100']:.4f} against {claim['dev_mrr100']['expect']:.2f}, "
            f"{v['dev_r1000']:.4f} against {claim['dev_r1000']['expect']:.2f})",
            f"({v['growth']:.3f} against {claim['growth']['expect']:.2f})",
            f"({run['machine']['cpu']})",
            f"the build's {us_here:.2f} microseconds a posting against the Wikipedia run's "
            f"{us_wiki:.2f}",
        ],
        "decisions": [
            f"{ns['merge_anon_bytes_per_doc']:.1f} bytes a passage, scales to "
            f"{ns['estimated_merge_anon_gib']:.2f} GiB at {ns['passages']:,} passages, under "
            f"the rule's {ns['merge_anon_limit_gib']:.0f} GiB",
            f"about {b['parts_bytes'] * ratio / 1e9:.0f} GB beside it, on a runner with "
            f"{run['machine']['memory_gb']:.1f} GiB of memory",
        ],
        "limits": [f"the first {q['k10']['queries']:,} kept dev queries"],
    }


def pred_sha() -> str:
    return committed("marco_v2_scale_outcome")["pushed"]["how"].split("its head ")[1][:7]


def fewer() -> int:
    r = committed("marco_v2_scale")["retrieval"]
    return r["dev"]["queries_with_fewer_hits"] + r["dev2"]["queries_with_fewer_hits"]


def test_the_figures_in_the_outcomes_prose_come_from_the_run() -> None:
    out = committed("marco_v2_scale_outcome")
    for key, fragments in outcome_fragments().items():
        text = " ".join(out[key])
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


def test_what_the_outcomes_sentences_say_beyond_their_numbers() -> None:
    run, pred, out = (
        committed("marco_v2_scale"),
        committed("marco_v2_scale_prediction"),
        committed("marco_v2_scale_outcome"),
    )
    text = " ".join(" ".join(out[k]) for k in ("reading", "against_my_expectations", "decisions"))
    v, rep, claim = out["values"], out["reported"], {c["id"]: c for c in pred["claims"]}
    b, r, c = run["build_summary"], run["retrieval"], run["corpus"]
    # the order of events
    st = out["pushed"]
    assert (
        st["prediction"] < st["run_created"] < run["generated_at"][:19] + "Z" <= st["run_finished"]
    )
    # "files 00 to 24 whole", "file 25, fetched ahead, was not read"
    used = [n for n in c["passages_by_file"].values() if n]
    assert len(used) == rep["files_used"] and len(set(used)) == 1
    assert sum(used) == v["passages"]
    assert rep["files_used"] < len(c["prefetched"]) and c["fetched_during_build"] == []
    # "its thirds' means do not increase"
    m = rep["held_after_part"]["thirds_mean_gib"]
    assert "its thirds' means do not increase" in text and m[0] >= m[1] >= m[2]
    # no trend word for the parts' peaks
    for word in ("rose", "rise", "climb", "level", "fell", "flat"):
        assert word not in " ".join(out["reading"]), word
    # "The build's resident peak ... is the merge's"
    assert b["peak_rss_bytes"] == b["merge_peak_rss_bytes"]
    # "higher, as expected", "not a match"
    assert all(x > 1 for s in rep["over_reference"].values() for x in s.values())
    # "One dev query returned fewer than 1,000 hits"
    assert (r["dev"]["queries_with_fewer_hits"], r["dev2"]["queries_with_fewer_hits"]) == (1, 0)
    # "Faster and smaller than I expected"
    for k in ("build_s", "merge_anon_gib", "build_peak_gib", "query_ms_k10"):
        assert v[k] < claim[k]["expect"], k
    # "a little under what I expected", "growth a little over"
    for k in ("dev_mrr100", "dev_r1000"):
        assert 0.9 * claim[k]["expect"] < v[k] < claim[k]["expect"], k
    assert claim["growth"]["expect"] < v["growth"] < 1.05 * claim["growth"]["expect"]
    # "the model of the MS MARCO v1 parts-build run, not the Wikipedia run's"
    assert run["machine"]["cpu"] == committed("parts_build_msmarco")["machine"]["cpu"]
    assert run["machine"]["cpu"] != committed("wiki_scale")["machine"]["cpu"]
    # "both score claims held"
    assert all(x["held"] for x in out["claims"] if x["id"] in ("dev_mrr100", "dev_r1000"))
    # the limits: the passages and part files were deleted; the index's space
    # is still counted at the end (unlinked while mapped)
    d = run["disk"]
    freed = d["end"]["paths"]["/"]["free_bytes"] - d["after_merge"]["paths"]["/"]["free_bytes"]
    assert freed == pytest.approx(c["prefetched_gz_bytes"] + b["parts_bytes"], rel=0.01)
    lost = d["start"]["paths"]["/"]["free_bytes"] - d["end"]["paths"]["/"]["free_bytes"]
    assert lost == pytest.approx(run["index"]["file_bytes"], rel=0.01)


def test_the_outcomes_words_checked_above_are_its_words() -> None:
    """The phrases whose meaning the test above checks against the data."""
    out = committed("marco_v2_scale_outcome")
    text = " ".join(
        " ".join(out[k])
        for k in ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")
    )
    for phrase in (
        "passages are files 00 to",
        "fetched ahead, was not read",
        "its thirds' means do not increase",
        "is the merge's: that anonymous memory plus the part files it maps",
        "higher, as expected",
        "not a match of any published number",
        "Faster and smaller than I expected",
        "a little under what I expected",
        "and growth a little over",
        "is the model of the MS MARCO v1 parts-build run, not the Wikipedia run's",
        "does not separate the CPU from the collection",
        "Quality: both score claims held",
        "under the rule's",
        "so the next run is the whole MS MARCO v2 collection",
        "the free disk read at the end still counts it",
        "and no other build of more passages",
        "the results hold no passage text",
    ):
        assert text.count(phrase) == 1, phrase


def test_the_readmes_words_about_the_marco_v2_run_are_what_the_outcome_says() -> None:
    readme = (RESULTS.parent / "README.md").read_text()
    out = committed("marco_v2_scale_outcome")
    assert readme.count("the prefix should score higher, and it does") == 1
    assert all(x > 1 for s in out["reported"]["over_reference"].values() for x in s.values())
    assert readme.count("with 13 claims, reached GitHub before the run started") == 1
    assert out["pushed"]["prediction"] < out["pushed"]["run_created"]
    assert readme.count("all 13 held") == 1 and out["held"] == out["of"]
    assert readme.count("so the next run is the whole of MS MARCO v2") == 1
    assert out["next_size"]["go"] is True
    assert readme.count("the MS MARCO v2 run had the CPU model of the MS MARCO passage row") == 1
    assert readme.count("Its build's peak is the merge's") == 1
    assert readme.count("is beside them as context, not as a reference") == 1


def test_a_run_that_is_not_whole_is_not_scored() -> None:
    import copy

    run, pred = committed("marco_v2_scale"), committed("marco_v2_scale_prediction")
    for change in ({"phase": "retrieval"}, {"limit": run["limit"] + 1}):
        cut = copy.deepcopy(run)
        cut.update(change)
        with pytest.raises(ValueError, match="not whole"):
            outcome(pred, cut)


def test_the_whole_collection_values_read_the_run() -> None:
    from search_engine.bench.marco_v2_outcome import full_values, values

    run = committed("marco_v2_scale")
    v = full_values(run)
    assert {k: v[k] for k in values(run)} == values(run)
    assert v["dev2_mrr100"] == run["retrieval"]["dev2"]["rr100"]
    assert v["dev_r100"] == run["retrieval"]["dev"]["r100"]
    assert v["dev2_r100"] == run["retrieval"]["dev2"]["r100"]
    assert v["dev2_r1000"] == run["retrieval"]["dev2"]["r1000"]
    assert v["merge_s"] == run["build_summary"]["merge_s"]
    assert v["merge_low_available_gib"] is None  # the 50M run predates the reading
    assert (
        v["disk_free_after_merge_gb"]
        == run["disk"]["after_merge"]["paths"]["/"]["free_bytes"] / 1e9
    )


def test_the_three_whole_collection_builds_are_comparable_as_the_readme_says() -> None:
    """README prints the three 138M builds side by side; what it says they share
    and how it says they differ must be in the run files."""
    readme = " ".join((ROOT / "README.md").read_text().split())
    runs = [
        json.loads((ROOT / f"results/marco_v2_{n}.json").read_text())
        for n in ("full", "ties", "norms")
    ]
    full, ties, norms = runs

    def build_args(run: dict) -> list[str]:
        argv = list(run["argv"])
        del argv[argv.index("--out") : argv.index("--out") + 2]
        # both act after the build: which rankings to score, how many queries to time
        if "--time-queries" in argv:
            del argv[argv.index("--time-queries") : argv.index("--time-queries") + 2]
        return [a for a in argv if a != "--arms"]

    for run in runs:
        assert build_args(run) == build_args(full)
        assert run["part_docs"] == full["part_docs"]
        assert run["machine"]["cores"] == 4
        assert f"{run['machine']['memory_gb']:.1f}" == "15.6"
        assert run["machine"]["extension_build"] == "release"
        assert run["index"] == full["index"] and run["index"]["docs"] == 138_364_198
        assert run["corpus"]["last_pid"] == full["corpus"]["last_pid"]
        assert run["corpus"]["text_chars"] == full["corpus"]["text_chars"]
        assert run["corpus"]["fetched_during_build_s"] == 0
    assert (
        "All three were built with the same options on a 4-vCPU runner with 15.6 GiB of memory, "
        "over the same passages, and every section of the three index files has the same size."
    ) in readme

    assert "Intel" in full["machine"]["cpu"]
    assert ties["machine"]["cpu"] == norms["machine"]["cpu"] != full["machine"]["cpu"]
    assert full["machine"]["platform"] == ties["machine"]["platform"]
    assert "7.0.0-1020" in ties["machine"]["platform"]
    assert "7.0.0-1024" in norms["machine"]["platform"]
    assert (
        "They differ in the CPU (the first had an Intel Xeon), in the runner's kernel "
        "(the third's was newer) and in the commit: "
        # Read from the diffs of the three run commits (f788f4c, db69f73, ddfd14f).
        # A shallow CI clone does not have them, so only the wording is pinned here.
        "the code that builds and merges is the same in all three, apart from one equivalent "
        "pattern in the stemmer and new search-time fields, set to empty or default values "
        "when an index is constructed."
    ) in readme
    for run in runs:
        assert not re.search(r"rustc|toolchain|compiler", json.dumps(run), re.IGNORECASE)
    assert "Which compiler each run used is unknown" in readme
    seconds = [r["build_summary"]["add_build_save_s"] for r in (norms, full, ties)]
    assert seconds == sorted(seconds)
    assert "took 2.9% longer, and the third, on the second's CPU model, 14.2% less." in readme
