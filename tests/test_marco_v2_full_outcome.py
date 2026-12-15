"""results/marco_v2_full_outcome.json: recomputed from the run; its prose built from the files."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import pytest

from search_engine.bench.marco_v2_outcome import outcome

RESULTS = Path(__file__).resolve().parents[1] / "results"
GIB = 2**30


def committed(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text())


def files() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        committed("marco_v2_full"),
        committed("marco_v2_full_prediction"),
        committed("marco_v2_full_outcome"),
    )


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = files()
    for key, value in outcome(pred, run, full=True).items():
        assert out[key] == value, key
    assert (out["held"], out["of"]) == (15, 17)
    assert out["missed"] == ["dev_mrr100", "dev2_mrr100"] and out["not_scored"] == []
    assert out["next_size"] is None
    # the run is the predicted command, whole, on a release build on a runner
    assert run["argv"] == [
        "--out",
        "marco_v2_full",
        "--limit",
        "138364198",
        "--prefetch",
        "70",
        "--drop-index",
        "--drop-corpus",
    ]
    assert pred["command"].count(" ".join(run["argv"])) == 1
    assert run["phase"] == "done" and run["limit"] == 138_364_198 and run["part_docs"] == 500_000
    assert run["machine"]["extension_build"] == "release"
    assert run["where"] == "GitHub Actions ubuntu-latest"
    assert run["bm25"] == {"k1": 0.9, "b": 0.4}
    assert all(p["peak_is_part"] for p in run["parts"])
    assert run["phases"]["merge"]["peak_is_phase"] is True
    assert run["loaded"] == {"is_mapped": True, "is_packed": True, "heap_bytes": 0}
    # the raw per-query file agrees with the summary
    with gzip.open(RESULTS / "marco_v2_full_raw.json.gz") as f:
        raw = json.loads(f.read())
    for name in ("dev", "dev2"):
        r = run["retrieval"][name]
        assert len(raw[name]["qid"]) == r["kept"] == len(set(raw[name]["qid"]))
        for key in ("rr100", "r100", "r1000"):
            xs = raw[name][key]
            assert sum(xs) / len(xs) == pytest.approx(r[key], abs=1e-12)


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number."""
    run, pred, out = files()
    v, rep, st = out["values"], out["reported"], out["pushed"]
    claim = {c["id"]: c for c in pred["claims"]}
    ref = pred["reference"]
    b, r, q = run["build_summary"], run["retrieval"], run["query_time"]
    pk, hd = rep["part_peaks"], rep["held_after_part"]
    m = run["phases"]["merge"]
    disk = {s: run["disk"][s]["paths"]["/"]["free_bytes"] / 1e9 for s in run["disk"]}
    full = [p for p in run["parts"] if p["docs"] == run["part_docs"]]
    v1 = committed("index_scale_msmarco")["quality"]
    wiki = committed("wiki_scale")
    us_wiki = wiki["build_summary"]["add_build_save_s"] / wiki["index"]["postings"] * 1e6
    us_here = b["add_build_save_s"] / run["index"]["postings"] * 1e6
    per_doc_50m = committed("marco_v2_scale_outcome")["next_size"]["merge_anon_bytes_per_doc"]
    bound = (b["merge_anon_peak_bytes"] + m["sampled_peak_swap_bytes"]) / GIB
    low = m["sampled_low_mem_available_bytes"] / GIB
    return {
        "order_of_events": [
            "The prediction (f788f4c)",  # a commit, not a measurement
            f"at {st['prediction'][11:]} on {st['prediction'][:10]},",
            f"the branch created at {st['branch_created'][11:]}",
            "(e7015bc)",
            "(offload 49615819213)",
            f"created at {st['run_created'][11:]}",
            f"finished at {st['run_finished'][11:]}",
            "its command returned 0",
            "(offload 49613384994)",
            f"no build of more than {50_000_000:,} MS MARCO v2 passages",
        ],
        "reading": [
            f"{out['held']} of {out['of']} claims held; the two MRR@100 claims missed",
            f"All {run['corpus']['tar_files']} files were fetched before the build, "
            f"{run['corpus']['prefetched_gz_bytes'] / 1e9:.2f} GB in "
            f"{run['corpus']['download_s']:.0f} s",
            f"all {run['index']['docs']:,} passages were indexed: {len(full)} parts of "
            f"{run['part_docs']:,} and a last part of {run['parts'][-1]['docs']:,},",
            f"one packed file of {run['index']['file_bytes'] / 1e9:.2f} GB holding "
            f"{run['index']['postings']:,} postings",
            f"The build took {b['add_build_save_s']:,.0f} s ({b['parts_s']:,.0f} s for the "
            f"parts, {b['merge_s']:.0f} s for the merge)",
            f"peaked at {b['peak_rss_bytes'] / GIB:.2f} GiB of resident memory, on a runner "
            f"with {run['machine']['memory_gb']:.2f} GiB",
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
            f"{hd['rank_correlation']:.2f} over all parts, "
            f"{hd['thirds_rank_correlation'][1]:.2f} within the middle third)",
            f"peaked at {b['merge_anon_peak_bytes'] / GIB:.2f} GiB, of which "
            f"{run['parts'][-1]['anon_bytes'] / GIB:.2f} GiB was held",
            f"moved up to {m['sampled_peak_swap_bytes'] / GIB:.2f} GiB of the process to swap",
            f"the merge held at most {bound:.2f} GiB",
            f"never sampled below {low:.2f} GiB",
            f"{disk['start']:.2f} GB at the start, {disk['after_download']:.2f} GB after the "
            f"fetch, {disk['after_parts']:.2f} GB after the parts and "
            f"{disk['after_merge']:.2f} GB after the merge",
            f"On all {r['dev']['kept']:,} dev queries MRR@100 is {r['dev']['rr100']:.4f}, "
            f"R@100 {r['dev']['r100']:.4f} and R@1000 {r['dev']['r1000']:.4f}",
            f"on all {r['dev2']['kept']:,} dev2 queries, {r['dev2']['rr100']:.4f}, "
            f"{r['dev2']['r100']:.4f} and {r['dev2']['r1000']:.4f}",
            f"fewer than {r['depth']:,} hits",
            f"A query took {q['k10']['mean_ms_median']:.1f} ms at 10 results and "
            f"{q['k100']['mean_ms_median']:.1f} ms at 100,",
        ],
        "the_miss": [
            f"dev_mrr100 is {r['dev']['rr100']:.5f}, under the claim's low end of "
            f"{claim['dev_mrr100']['low']:.4f} and "
            f"{ref['dev']['mrr100'] - r['dev']['rr100']:.4f} under Anserini's "
            f"{ref['dev']['mrr100']:.4f}",
            f"dev2_mrr100 is {r['dev2']['rr100']:.5f}, under the claim's low end of "
            f"{claim['dev2_mrr100']['low']:.4f} and "
            f"{ref['dev2']['mrr100'] - r['dev2']['rr100']:.4f} under Anserini's "
            f"{ref['dev2']['mrr100']:.4f}",
            f"R@1000 is {r['dev']['r1000'] - ref['dev']['r1000']:.4f} above Anserini's on dev "
            f"and {r['dev2']['r1000'] - ref['dev2']['r1000']:.4f} above on dev2",
            f"R@100 is {ref['dev']['r100'] - r['dev']['r100']:.4f} under on dev and "
            f"{ref['dev2']['r100'] - r['dev2']['r100']:.4f} under on dev2",
            "in the first 100 hits",  # the cut of MRR@100
            f"({r['dev']['queries_reordered_by_ties']:,} of {r['dev']['kept']:,} and "
            f"{r['dev2']['queries_reordered_by_ties']:,} of {r['dev2']['kept']:,})",
            "(its main branch, read on 2026-12-15,",  # when the source was read
            "which moves MRR@100 and leaves R@1000 alone: the shape of this miss",
            f"lowered our MRR@10 from {v1['exact_lengths']['mrr@10_trec_ties']:.4f} to "
            f"{v1['lucene_norms']['mrr@10_trec_ties']:.4f}",
        ],
        "against_my_expectations": [
            f"the build took {v['build_s']:,.0f} s against my {claim['build_s']['expect']:,}.",
            f"({run['machine']['cpu']})",
            f"the build took {us_here:.2f} microseconds a posting against that run's {us_wiki:.2f}",
            f"The merge took {b['merge_s']:.0f} s against my {claim['merge_s']['expect']:,},",
            f"its resident anonymous memory {v['merge_anon_gib']:.2f} GiB against my "
            f"{claim['merge_anon_gib']['expect']:.2f}",
            f"the least available memory was {low:.2f} GiB against my "
            f"{claim['merge_low_available_gib']['expect']:.1f}",
            f"The {b['merge_anon_peak_bytes'] / run['index']['docs']:.1f} bytes a passage "
            f"resident here against the 50M run's {per_doc_50m:.1f}",
            f"The file is {v['file_gb']:.2f} GB against my {claim['file_gb']['expect']:.2f}",
            f"free disk after the merge {disk['after_merge']:.2f} GB against my "
            f"{claim['disk_free_after_merge_gb']['expect']:.1f}",
            f"a query {v['query_ms_k10']:.1f} ms against my {claim['query_ms_k10']['expect']:.0f},",
            f"a part's peak {v['part_peak_gib']:.3f} GiB against my "
            f"{claim['part_peak_gib']['expect']:.2f}",
            f"growth {v['growth']:.3f} against my {claim['growth']['expect']:.2f}",
            "I expected the MRR@100 values",  # the measure's name
        ],
        "decisions": [
            "one free 16 GB runner",  # the runner's class, a name
            "Finding the MRR@100 gap",  # the measure's name
            f"{disk['after_merge']:.2f} GB of disk at the tightest point",
            f"at most {bound:.2f} GiB against the prediction's bound of "
            f"{claim['merge_anon_gib']['high']:.0f} GiB",
        ],
        "limits": [f"the first {q['k10']['queries']:,} dev queries"],
        "addenda": addenda_fragments(),
        "corrections": [
            "2026-12-15: the prediction's probe record",  # dated as an addendum
            "2026-12-15: the prediction's reference",
            "(Anserini's code on its main branch, read on 2026-12-15)",
            f"the probe's part files, {probe()['parts_bytes'] / 1e9:.2f} GB, were "
            f"{probe()['parts_bytes'] / probe_memory():.2f} of its runner's "
            f"{probe_memory() / 1e9:.2f} GB of memory",
        ],
    }


def addenda_fragments() -> list[str]:
    """The numbers of the dated addenda come from the rerun with the arms."""
    v = committed("marco_v2_ties_outcome")["values"]
    ea = v["exact_anserini"]
    return [
        "2026-12-15: a rerun",
        "(results/marco_v2_ties_outcome.json, offload 49647652237)",
        f"MRR@100 {ea['dev']['mrr100']:.4f} on dev and {ea['dev2']['mrr100']:.4f} on dev2, "
        f"{ea['dev']['mrr100_under_reference']:.4f} and "
        f"{ea['dev2']['mrr100_under_reference']:.4f} under Anserini's",
        "by less than 0.0002",  # a bound, checked in test_marco_v2_ties_outcome
        "2026-12-15: where this outcome",
    ]


def probe() -> dict[str, Any]:
    return committed("mmap_probe_runner")


def probe_memory() -> int:
    return probe()["meminfo"]["start"]["MemTotal"]


def test_the_figures_in_the_outcomes_prose_come_from_the_run() -> None:
    out = committed("marco_v2_full_outcome")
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
    run, pred, out = files()
    v, rep, claim = out["values"], out["reported"], {c["id"]: c for c in pred["claims"]}
    b, r, c, m = run["build_summary"], run["retrieval"], run["corpus"], run["phases"]["merge"]
    ref = pred["reference"]
    # the order of events: the prediction was on GitHub before the run was created
    st = out["pushed"]
    assert st["branch_created"] < st["prediction"] < st["run_created"]
    assert st["run_created"] < run["generated_at"][:19] + "Z" <= st["run_finished"]
    # "All 70 files were fetched before the build", "all ... passages were indexed"
    assert len(c["prefetched"]) == c["tar_files"] and c["fetched_during_build"] == []
    assert rep["files_used"] == c["tar_files"] and run["index"]["docs"] == pred["claims"][0]["is"]
    assert sum(p["docs"] for p in run["parts"]) == run["index"]["docs"]
    # "it climbed through the first two thirds and by less than a thousandth of a GiB after"
    hm = rep["held_after_part"]["thirds_mean_gib"]
    assert hm[0] + 0.01 < hm[1] and abs(hm[2] - hm[1]) < 0.001
    assert rep["held_after_part"]["thirds_rank_correlation"][1] > 0.99
    # no trend word for the parts' peaks
    peaks = out["reading"][3]
    for word in ("rose", "rise", "climb", "level", "fell", "flat"):
        assert word not in peaks, word
    # "the runner's swap file had no free space left at its fullest"
    assert m["sampled_low_swap_free_bytes"] == 0
    # "the least of the job": the free disk after the merge is the lowest reading
    free = {s: run["disk"][s]["paths"]["/"]["free_bytes"] for s in run["disk"]}
    assert min(free, key=free.get) == "after_merge"
    # "One query in each set returned fewer than 1,000 hits"
    assert (r["dev"]["queries_with_fewer_hits"], r["dev2"]["queries_with_fewer_hits"]) == (1, 1)
    # "under the claim's low end", "under Anserini's", "above Anserini's"
    for s in ("dev", "dev2"):
        assert r[s]["rr100"] < claim[f"{s}_mrr100"]["low"] < ref[s]["mrr100"]
        assert r[s]["r1000"] > ref[s]["r1000"] and r[s]["r100"] < ref[s]["r100"]
    # "the other way and far less than this gap"
    v1 = committed("index_scale_msmarco")["quality"]
    moved = v1["lucene_norms"]["mrr@10_trec_ties"] - v1["exact_lengths"]["mrr@10_trec_ties"]
    assert -0.001 < moved < 0
    # "changed the hits' order in every query"
    assert all(r[s]["queries_reordered_by_ties"] == r[s]["kept"] for s in ("dev", "dev2"))
    # "Slower than I expected", and the CPU "is the Wikipedia run's model"
    assert v["build_s"] > claim["build_s"]["expect"]
    assert run["machine"]["cpu"] == committed("wiki_scale")["machine"]["cpu"]
    # "since part of the process was in swap during it"
    assert m["sampled_peak_swap_bytes"] > 0
    # "the edge of this design": the bound is within the claim's limit, and close to it
    bound = (b["merge_anon_peak_bytes"] + m["sampled_peak_swap_bytes"]) / GIB
    assert 0.99 * claim["merge_anon_gib"]["high"] < bound < claim["merge_anon_gib"]["high"]
    # the limits: the passages and part files were deleted; the index's space
    # is still counted at the end (unlinked while mapped)
    freed = free["end"] - free["after_merge"]
    assert freed == pytest.approx(c["prefetched_gz_bytes"] + b["parts_bytes"], rel=0.01)
    lost = free["start"] - free["end"]
    assert lost == pytest.approx(run["index"]["file_bytes"], rel=0.01)


def test_this_runs_tie_order_is_highest_passage_id_first() -> None:
    """ "This run ranks equal scores by passage id, highest first": the order
    the harness scores with (evaluation.trec_order, as trec_eval does)."""
    from search_engine.evaluation import trec_order

    hits = [("msmarco_passage_00_10", 5.0), ("msmarco_passage_00_9", 5.0), ("x", 6.0)]
    assert [p for p, _s in trec_order(hits)] == [
        "x",
        "msmarco_passage_00_9",
        "msmarco_passage_00_10",
    ]


def test_the_outcomes_words_checked_above_are_its_words() -> None:
    """The phrases whose meaning the test above checks against the data."""
    out = committed("marco_v2_full_outcome")
    text = " ".join(
        " ".join(out[k])
        for k in (
            "order_of_events",
            "reading",
            "the_miss",
            "against_my_expectations",
            "decisions",
            "limits",
        )
    )
    for phrase in (
        "files were fetched before the build",
        "it climbed through the first two thirds and by less than a thousandth of a GiB after",
        "the runner's swap file had no free space left at its fullest",
        "the least of the job",
        "One query in each set returned fewer than",
        "the other way and far less than this gap",
        "changed the hits' order in every query",
        "Slower than I expected",
        "is the Wikipedia run's model",
        "since part of the process was in swap during it",
        "That is the edge of this design on one runner",
        "the two misses stand as a negative result",
        "The cause is not found: the two misses",
        "Not tested here either: Anserini's tie order",
        "It is a candidate, not a finding",
        "(its main branch, read on 2026-12-15, not run, and not checked against the version",
        "ranks equal scores by passage id, lowest first, then rounds each score",
        "This run ranks equal scores by passage id, highest first",
        "scored under both tie orders and with Lucene's one-byte norms",
        "the free disk read at the end still counts it",
        "the results hold no passage text",
    ):
        assert text.count(phrase) == 1, phrase


def test_the_readmes_words_about_the_whole_collection_are_what_the_run_says() -> None:
    readme = (RESULTS.parent / "README.md").read_text()
    run, pred, out = files()
    r, ref, m = run["retrieval"], pred["reference"], run["phases"]["merge"]
    for phrase in (
        "Recall matches; our MRR@100 is lower and missed the bound written before the run",
        "15 held, and the two MRR@100 claims missed",
        "the runner's swap file filled",
        "Free disk was lowest after the merge",
        "This is the edge of the design on one runner",
        "A rerun found the cause, the tie order",
        "**The miss, found: the tie order.**",
        "the same size for the file and for each of its sections, and the same per-query "
        "metric values to the last bit; no hash of the file was kept",
        "The first arm repeats the whole-collection run's MRR@100 to the last bit",
        "and leaves R@1000 unchanged, so it is the main cause of the two misses",
        "a remainder this rerun does not explain",
        "Anserini's order is emulated from its code, not run",
        "not its run query by query",
        "so a later question about the order is a re-sort, not a rebuild",
        "trec_eval's order changed the order of the hits in every query",
        "This run ranks equal scores as trec_eval does, highest passage id first",
        "Anserini's code (read on its main branch, not run) ranks equal scores lowest "
        "passage id first",
        "held a large heap beside mapped files nearly as large as the runner's memory",
    ):
        assert readme.count(phrase) == 1, phrase
    for s in ("dev", "dev2"):
        assert abs(r[s]["r1000"] - ref[s]["r1000"]) < 0.001  # "Recall matches"
        assert r[s]["rr100"] < ref[s]["mrr100"]  # "is lower"
        assert r[s]["queries_reordered_by_ties"] == r[s]["kept"]
    assert out["missed"] == ["dev_mrr100", "dev2_mrr100"]
    # the rerun: same file, another CPU, the exact arm repeats this run, the tie
    # order closes most of the gap and leaves R@1000, and something is left
    ties = committed("marco_v2_ties_outcome")
    tv = ties["values"]
    assert (
        all(ties["same_index_sizes_as_full_run"].values()) and ties["cpu"] != ties["full_run_cpu"]
    )
    for s in ("dev", "dev2"):
        assert tv["exact_trec"][s]["mrr100"] == r[s]["rr100"]
        assert tv["exact_anserini"][s]["share_of_gap_closed"] > 0.8
        assert tv["exact_anserini"][s]["r1000"] == tv["exact_trec"][s]["r1000"]
        assert tv["lucene_anserini"][s]["mrr100_under_reference"] > 0
    assert m["sampled_low_swap_free_bytes"] == 0
    free = {k: run["disk"][k]["paths"]["/"]["free_bytes"] for k in run["disk"]}
    assert min(free, key=free.get) == "after_merge"
    # the probe: mapped files nearly as large as the runner's memory, beside a heap
    pb = probe()
    assert f"{pb['parts_bytes'] / 1e9:.2f} GB in all" in pred["probe"]["what"]
    assert 0.95 < pb["parts_bytes"] / probe_memory() < 1  # "nearly as large", "not above it"
    assert pb["anon_still_held"] == 10 * GIB and pb["phase"] == "done"
