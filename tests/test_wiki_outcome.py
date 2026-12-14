"""bench/wiki_outcome: scoring the Wikipedia run against its prediction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from search_engine.bench import wiki_outcome
from search_engine.bench.wiki_outcome import GIB, claim_held, next_size, outcome, score, values


def a_run() -> dict:
    parts = [
        {"part": i, "docs": 500, "peak_rss_bytes": int(p * GIB), "peak_is_part": True}
        for i, p in enumerate((0.5, 0.55, 0.6))
    ] + [{"part": 3, "docs": 20, "peak_rss_bytes": int(0.9 * GIB), "peak_is_part": True}]
    return {
        "phase": "done",
        "limit": None,
        "machine": {"cpu": "a CPU"},
        "parts": parts,
        "index": {"docs": 1520, "postings": 80_000, "file_bytes": 3_000_000_000},
        "build_summary": {
            "part_peak_rss_bytes": int(0.9 * GIB),
            "merge_anon_peak_bytes": 2 * GIB,
            "peak_rss_bytes": 5 * GIB,
            "add_build_save_s": 700.0,
        },
        "retrieval": {"questions": 3610, "top20": 0.6301, "top100": 0.7700},
        "query_time": {"k10": {"mean_ms_median": 12.5}},
    }


PREDICTION = {
    "claims": [
        {"id": "passages", "is": 1520, "p": 0.9},
        {"id": "file_gb", "low": 2.6, "high": 3.3, "p": 0.8},
        {"id": "growth", "high": 1.25, "p": 0.7},
        {"id": "merge_anon_gib", "high": 3.0, "p": 0.8},
        {"id": "top20", "reference": 0.6294, "tolerance": 0.01, "p": 0.75},
        {"id": "top100", "reference": 0.7825, "tolerance": 0.01, "p": 0.75},
    ],
    "next_size_rule": {"passages": 50_000_000, "merge_anon_limit_gib": 8.0},
}


def test_values_are_read_from_the_runs_own_fields() -> None:
    v = values(a_run())
    assert v["whole"] is True
    assert (v["passages"], v["questions"], v["postings"]) == (1520, 3610, 80_000)
    assert v["file_gb"] == 3.0 and v["build_s"] == 700.0 and v["query_ms_k10"] == 12.5
    assert v["part_peak_gib"] == pytest.approx(0.9) and v["merge_anon_gib"] == 2.0
    assert v["build_peak_gib"] == 5.0
    # growth leaves the short last part out: 0.6 over 0.5, not 0.9 over 0.5
    assert v["growth"] == pytest.approx(1.2)


def test_memory_values_are_none_where_the_run_could_not_measure_them() -> None:
    run = a_run()
    run["parts"][1]["peak_is_part"] = False
    run["build_summary"]["merge_anon_peak_bytes"] = None
    v = values(run)
    assert v["part_peak_gib"] is None and v["build_peak_gib"] is None
    assert v["growth"] is None and v["merge_anon_gib"] is None
    held = {c["id"]: c["held"] for c in score(PREDICTION, run)}
    assert held["growth"] is None and held["merge_anon_gib"] is None
    assert next_size(PREDICTION["next_size_rule"], run) == {"passages": 50_000_000, "go": None}


def test_a_run_with_a_limit_or_an_earlier_phase_is_not_whole() -> None:
    for change in ({"limit": 1000}, {"phase": "retrieval"}):
        run = {**a_run(), **change}
        assert values(run)["whole"] is False
        with pytest.raises(ValueError, match="not whole"):
            outcome(PREDICTION, run)


def test_each_kind_of_claim_holds_at_its_edge_and_not_past_it() -> None:
    assert claim_held({"is": 3}, 3) is True and claim_held({"is": 3}, 4) is False
    ref = {"reference": 0.5, "tolerance": 0.25}
    assert claim_held(ref, 0.75) is True and claim_held(ref, 0.25) is True
    assert claim_held(ref, 0.76) is False and claim_held(ref, 0.24) is False
    band = {"low": 1.0, "high": 2.0}
    assert claim_held(band, 1.0) is True and claim_held(band, 2.0) is True
    assert claim_held(band, 0.99) is False and claim_held(band, 2.01) is False
    assert claim_held({"high": 2.0}, -5.0) is True and claim_held({"low": 1.0}, 9e9) is True
    assert claim_held(band, None) is None and claim_held({"is": 3}, None) is None


def test_the_outcome_counts_what_held_and_names_what_missed() -> None:
    out = outcome(PREDICTION, a_run())
    assert (out["held"], out["of"]) == (5, 6)
    assert out["missed"] == ["top100"] and out["not_scored"] == []  # 0.7700 is 0.0125 away
    assert [c["value"] for c in out["claims"]][:2] == [1520, 3.0]
    assert out["cpu"] == "a CPU"
    assert out["values"] == values(a_run())


def test_the_next_size_scales_the_merges_memory_by_passages() -> None:
    rule = PREDICTION["next_size_rule"]
    n = next_size(rule, a_run())
    per_doc = 2 * GIB / 1520
    assert n["merge_anon_bytes_per_doc"] == per_doc
    assert n["estimated_merge_anon_gib"] == pytest.approx(per_doc * 50_000_000 / GIB)
    assert n["go"] is False and n["merge_anon_limit_gib"] == 8.0
    small = copy.deepcopy(a_run())
    small["build_summary"]["merge_anon_peak_bytes"] = 100 * 1520  # 100 bytes a passage
    n = next_size(rule, small)
    assert n["estimated_merge_anon_gib"] == pytest.approx(5e9 / GIB) and n["go"] is True
    # at the limit exactly it goes
    assert next_size({"passages": 1520, "merge_anon_limit_gib": 2.0}, a_run())["go"] is True


def test_the_computed_keys_are_the_outcomes_keys() -> None:
    assert set(outcome(PREDICTION, a_run())) == set(wiki_outcome.COMPUTED)


def test_the_committed_prediction_can_be_scored_by_this_module() -> None:
    path = Path(__file__).resolve().parent.parent / "results" / "wiki_scale_prediction.json"
    prediction = json.loads(path.read_text())
    known = set(values(a_run())) - {"whole"}
    ids = [c["id"] for c in prediction["claims"]]
    assert set(ids) == known and len(ids) == len(known)
    for c in prediction["claims"]:
        assert 0 < c["p"] < 1
        assert sum(k in c for k in ("is", "reference")) + bool({"low", "high"} & set(c)) == 1
    ref = prediction["reference"]
    by_id = {c["id"]: c for c in prediction["claims"]}
    assert by_id["top20"]["reference"] == ref["top20"] == 0.6294
    assert by_id["top100"]["reference"] == ref["top100"] == 0.7825
    assert by_id["passages"]["is"] == 21_015_324
    assert set(prediction["next_size_rule"]) == {"passages", "merge_anon_limit_gib"}
    # every claim's definition is written down
    defined = {k.strip() for key in prediction["definitions"] for k in key.split(",")}
    assert defined == known
    score(prediction, a_run())  # no claim asks for a value the run does not have


# ------------------------------------------------- the committed run and outcome

RESULTS = Path(__file__).resolve().parent.parent / "results"
WORDS = {2: "two", 3: "three", 10: "ten", 12: "twelve", 14: "fourteen"}


def committed(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def full_parts(run: dict) -> list[dict]:
    return [p for p in run["parts"] if p["docs"] == run["part_docs"]]


def late_over_early(run: dict, key: str, n: int = 10) -> float:
    """The mean over the last n full parts over the mean of the n after the first."""
    xs = [p[key] for p in full_parts(run)]
    return sum(xs[-n:]) / sum(xs[1 : 1 + n])


def thirds(run: dict, key: str) -> list[list[float]]:
    """The full parts' values in GiB, cut into three equal runs in part order."""
    xs = [p[key] / GIB for p in full_parts(run)]
    n = len(xs) // 3
    assert len(xs) == 3 * n
    return [xs[i * n : (i + 1) * n] for i in range(3)]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def rank_correlation(xs: list[float]) -> float:
    """Spearman's correlation of a series with its own order (ties share a rank)."""

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out, i = [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in order[i : j + 1]:
                out[k] = (i + j) / 2
            i = j + 1
        return out

    a, b = ranks(xs), [float(i) for i in range(len(xs))]
    ma, mb = mean(a), mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return cov / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5


def moved(xs: list[float]) -> str:
    """The word for a stretch of parts. The cut at a rank correlation of 0.5
    was chosen after the run; the sentences give the correlation itself."""
    rho = rank_correlation(xs)
    return "rose" if rho > 0.5 else "fell" if rho < -0.5 else "were level"


def narrow(out: dict) -> list[str]:
    """Claims with an upper bound that held with less than a tenth of it to spare."""
    return [
        c["id"]
        for c in out["claims"]
        if c["held"] and "high" in c and "low" not in c and c["value"] > 0.9 * c["high"]
    ]


def outcome_fragments() -> dict[str, list[str]]:
    """Every sentence part of the outcome's prose that carries a number,
    built from the run, the prediction and the two parts-build first runs."""
    run, pred, out = (
        committed("wiki_scale"),
        committed("wiki_scale_prediction"),
        committed("wiki_scale_outcome"),
    )
    nq, ms = committed("parts_build_nq"), committed("parts_build_msmarco")
    topics = committed("nq_topics_check")
    b, ix, r, q, v = (
        run["build_summary"],
        run["index"],
        run["retrieval"],
        run["query_time"],
        out["values"],
    )
    claim = {c["id"]: c for c in pred["claims"]}
    ref, nxt = pred["reference"], out["next_size"]
    full = full_parts(run)
    held_after = [p["anon_bytes"] / GIB for p in full]
    free = {k: d["paths"]["/"]["free_bytes"] / 1e9 for k, d in run["disk"].items()}
    assert min(free, key=free.get) == "after_merge"
    k10, k100 = q["k10"], q["k100"]
    peaks_late = late_over_early(run, "peak_rss_bytes")
    held = run["parts"][-1]["anon_bytes"]
    added = run["phases"]["merge"]["sampled_peak_anon_bytes"] - held
    assert run["phases"]["merge"]["sampled_peak_anon_bytes"] == b["merge_anon_peak_bytes"]
    peak3, held3 = thirds(run, "peak_rss_bytes"), thirds(run, "anon_bytes")
    stamps = out["pushed"]
    assert (
        stamps["prediction"]
        < stamps["run_created"]
        < run["generated_at"].replace("+00:00", "Z")
        <= stamps["run_finished"]
    )
    smoke = "the first 359,551 passages"
    assert smoke in pred["written_before"]
    cpus = {x["machine"]["cpu"] for x in (nq, ms)}
    assert run["machine"]["cpu"] not in cpus  # "a different model from theirs"
    for name in ("parts_build_msmarco", "parts_build_msmarco_rerun"):
        ms_peaks = [p["peak_rss_bytes"] for p in committed(name)["parts"][:-1]]
        assert ms_peaks[-1] > ms_peaks[1]  # the rise that argued for "less"

    def per_posting(x: dict) -> float:
        return x["build_summary"]["parts_s"] / x["index"]["postings"] * 1e6

    return {
        "order_of_events": [
            f"fcdc82f (the prediction, bench/wiki_scale, the scorer) reached GitHub at "
            f"{stamps['prediction']}",
            f"Offload run 49312596002 was created at {stamps['run_created'][11:]}, checked out "
            f"fcdc82f and finished at {stamps['run_finished'][11:]} with exit code 0",
            f"a smoke run over {smoke}",
        ],
        "limits": [
            f"{WORDS[len(narrow(out))]} of the claims on time held with less than a tenth of "
            "their bound to spare",
        ],
        "reading": [
            f"The index holds {ix['docs']:,} passages and {ix['postings']:,} postings "
            f"({ix['postings_per_doc']:.1f} a passage) over {ix['terms']:,} terms, in one packed "
            f"file of {ix['file_bytes']:,} bytes ({ix['file_bytes_per_doc']:.0f} bytes a passage). "
            f"The {b['parts']} part files together were {b['parts_bytes'] / ix['file_bytes']:.3f} "
            "of it.",
            f"Parts and merge took {b['add_build_save_s']:,.0f} s, of which the merge "
            f"{b['merge_s']:.0f} s; the download took {run['corpus']['download_s']:.0f} s more. "
            f"The largest resident peak of a part was {v['part_peak_gib']:.2f} GiB. The merge held "
            f"{v['merge_anon_gib']:.2f} GiB of anonymous memory, "
            f"{nxt['merge_anon_bytes_per_doc']:.0f} bytes a passage, and with the part files it "
            f"had mapped its resident peak was {v['build_peak_gib']:.2f} GiB, the build's peak.",
            f"Of the merge's anonymous memory, {held / GIB:.2f} GiB was already held when the last "
            f"part had been saved and dropped; the merge itself added {added / GIB:.2f} GiB, "
            f"{added / ix['docs']:.0f} bytes a passage.",
            f"The largest peak of a later full part was {v['growth']:.3f} times the first's, and "
            f"the last {WORDS[10]} full parts averaged {peaks_late:.3f} "
            f"times the {WORDS[10]} after the first; the anonymous memory still held after a part "
            f"was dropped was {held_after[0]:.2f} GiB after the first part and "
            f"{held_after[-1]:.2f} GiB after the last full one, {max(held_after):.2f} GiB at most "
            f"({late_over_early(run, 'anon_bytes'):.3f} by the same average).",
            f"By thirds of the {len(full)} full parts the peaks average {mean(peak3[0]):.3f}, "
            f"{mean(peak3[1]):.3f} and {mean(peak3[2]):.3f} GiB: they {moved(peak3[0])} over the "
            f"first third (rank correlation with the part's number "
            f"{rank_correlation(peak3[0]):+.2f} within it) and {moved(peak3[1] + peak3[2])} over "
            f"the other two ({rank_correlation(peak3[1] + peak3[2]):+.2f} within them). After "
            f"every part but the first the held memory was between {min(held_after[1:]):.2f} and "
            f"{max(held_after[1:]):.2f} GiB; by thirds it averages {mean(held3[0]):.3f}, "
            f"{mean(held3[1]):.3f} and {mean(held3[2]):.3f} GiB.",
            f"Free space on / went from {free['start']:.1f} GB at the start to "
            f"{free['after_merge']:.1f} GB after the merge, the lowest reading",
            f"Over the {r['questions']:,} questions, top-20 accuracy is {r['top20']:.4f} against "
            f"Pyserini's {ref['top20']:.4f} and top-100 is {r['top100']:.4f} against "
            f"{ref['top100']:.4f}; top-1 and top-5 are {r['top1']:.4f} and {r['top5']:.4f}. "
            f"Every question got {r['depth']} passages. The search batch of all questions at "
            f"that depth took {run['phases']['search']['wall_s']:.0f} s on the runner's "
            f"{run['machine']['cores']} CPUs.",
            f"One thread, the first {k10['queries']:,} questions, the median of {k10['rounds']} "
            f"rounds: {k10['mean_ms_median']:.1f} ms at {k10['k']} results and "
            f"{k100['mean_ms_median']:.1f} ms at {k100['k']}.",
            f"Machine: {run['machine']['cpu']}, {run['machine']['cores']} CPUs, "
            f"{run['machine']['memory_gb']:.1f} GiB.",
        ],
        "decisions": [
            f"both accuracies are within {claim['top20']['tolerance']:.2f} of the reference "
            f"(top-20 {r['top20'] - ref['top20']:.4f} above it, top-100 "
            f"{abs(r['top100'] - ref['top100']):.4f} from it)",
            f"{nxt['merge_anon_bytes_per_doc']:.0f} bytes a passage times {nxt['passages']:,} "
            f"passages is {nxt['estimated_merge_anon_gib']:.2f} GiB, under the rule's "
            f"{nxt['merge_anon_limit_gib']:.0f} GiB",
            f"The {nxt['merge_anon_bytes_per_doc']:.0f} bytes include what the parts left behind "
            f"({held / GIB:.2f} GiB here, which did not grow with the parts); on the merge's own "
            f"{added / ix['docs']:.0f} bytes a passage the merge would add "
            f"{added / ix['docs'] * nxt['passages'] / GIB:.2f} GiB",
            "Pyserini's published BM25",  # a name, not a measurement
        ],
        "against_my_expectations": [
            f"Build time: {v['build_s']:,.0f} s against my {claim['build_s']['expect']:,.0f}, "
            f"{v['build_s'] / claim['build_s']['expect']:.2f} times it and "
            f"{claim['build_s']['high'] - v['build_s']:.0f} s inside the bound of "
            f"{claim['build_s']['high']:,.0f}. The parts ran at {per_posting(run):.2f} "
            f"microseconds a posting; in the first runs on NQ and MS MARCO they had run at "
            f"{per_posting(nq):.2f} and {per_posting(ms):.2f}.",
            f"Query time: {v['query_ms_k10']:.1f} ms at {k10['k']} results against my "
            f"{claim['query_ms_k10']['expect']:.0f}, "
            f"{v['query_ms_k10'] / claim['query_ms_k10']['expect']:.1f} times it and "
            f"{claim['query_ms_k10']['high'] - v['query_ms_k10']:.1f} ms inside the bound of "
            f"{claim['query_ms_k10']['high']:.0f}. From MS MARCO's first run to this one the "
            f"postings grew {ix['postings'] / ms['index']['postings']:.1f} times and the time a "
            f"query {v['query_ms_k10'] / ms['query_time']['mean_ms_median']:.1f} times "
            f"({ms['query_time']['mean_ms_median']:.1f} ms there).",
            f"Memory: the merge's anonymous memory was {v['merge_anon_gib']:.2f} GiB against my "
            f"{claim['merge_anon_gib']['expect']:.1f}, the build's peak {v['build_peak_gib']:.2f} "
            f"GiB against {claim['build_peak_gib']['expect']:.1f}, a part's peak "
            f"{v['part_peak_gib']:.2f} GiB against {claim['part_peak_gib']['expect']:.2f}, and "
            f"growth {v['growth']:.3f} against {claim['growth']['expect']:.2f}.",
            f"Size: the file is {v['file_gb']:.2f} GB against my {claim['file_gb']['expect']:.1f}",
            "This runner's CPU is a different model from theirs",
        ],
        "corrections": [
            f"I gave the claim {claim['growth']['p']:.2f}",
            f"It held, at {v['growth']:.3f}",
            "the verifier's read of PR 104",  # a name, not a measurement
            "with that series in front of me I would have given it less",
            "2026-12-14, after the verifier's read of 8e7c055",
            f"did not rise over the {len(full)} full parts",
            f"which was {peaks_late:.3f}, under a line of 1.05 that I drew after the run",
            f"the later two thirds over the first give "
            f"{mean(peak3[1] + peak3[2]) / mean(peak3[0]):.3f}",
            "2026-12-14, after the verifier's read of c83020d",
            f"the {WORDS[10]} parts after the first are {WORDS[10]} of the first third's "
            f"{WORDS[len(peak3[0])]}",
            "The ratio did show the rise" if peaks_late > 1.01 else "The ratio did not show a rise",
            "It does not:",
        ],
        "addenda": [
            "2026-12-14, after PR 105 was merged",  # a date and a name, not measurements
            (
                f"the same {topics['ours_questions']:,} questions in the same order"
                if topics["same_questions_in_order"]
                and topics["theirs_questions"] == topics["ours_questions"]
                else "different questions"
            ),
            "with the same answer lists" if topics["same_answers_in_order"] else "other answers",
            "psgs_w100.tsv is still not checked",
        ],
    }


def test_the_committed_outcome_is_recomputed_from_the_run() -> None:
    run, pred, out = (
        committed("wiki_scale"),
        committed("wiki_scale_prediction"),
        committed("wiki_scale_outcome"),
    )
    again = outcome(pred, run)
    for key, value in again.items():
        assert out[key] == value, key
    assert (out["held"], out["of"], out["missed"], out["not_scored"]) == (12, 12, [], [])
    assert out["next_size"]["go"] is True
    # the run is the predicted command, whole, on a release build on a runner
    assert run["argv"] == ["--out", "wiki_scale", "--drop-index", "--drop-corpus"]
    assert run["phase"] == "done" and run["limit"] is None and run["part_docs"] == 500_000
    assert run["machine"]["extension_build"] == "release"
    assert run["where"] == "GitHub Actions ubuntu-latest"
    assert run["bm25"] == {"k1": 0.9, "b": 0.4}
    assert run["corpus"]["passages_gz_bytes"] == 4_694_541_059
    assert all(p["peak_is_part"] for p in run["parts"])
    assert run["phases"]["merge"]["peak_is_phase"] is True
    assert run["loaded"] == {"is_mapped": True, "is_packed": True, "heap_bytes": 0}
    assert run["retrieval"]["questions_with_fewer_hits"] == 0
    # the raw file agrees with the summary
    import gzip

    with gzip.open(RESULTS / "wiki_scale_raw.json.gz") as f:
        raw = json.loads(f.read())
    ranks = raw["first_answer_rank"]
    assert len(ranks) == run["retrieval"]["questions"] == len(raw["top_hit"])
    for k in (1, 5, 20, 100):
        assert sum(0 < x <= k for x in ranks) / len(ranks) == run["retrieval"][f"top{k}"]


def test_the_figures_in_the_outcomes_prose_come_from_the_run() -> None:
    import re

    out = committed("wiki_scale_outcome")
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
    # what the sentences say beyond their numbers
    run = committed("wiki_scale")
    peak3 = thirds(run, "peak_rss_bytes")
    assert mean(peak3[0]) < mean(peak3[1])  # "rose over the first third"
    assert (moved(peak3[0]), moved(peak3[1] + peak3[2])) == ("rose", "were level")
    assert set(narrow(out)) <= {"build_s", "query_ms_k10"}  # "the claims on time"
    assert narrow(out) == ["build_s", "query_ms_k10"]  # "held narrowly"
    v, claim = out["values"], {c["id"]: c for c in out["claims"]}
    for key in ("merge_anon_gib", "build_peak_gib", "part_peak_gib", "growth", "file_gb"):
        assert v[key] < claim[key]["expect"], key  # "under what I expected"
    for key in ("build_s", "query_ms_k10"):
        assert v[key] > claim[key]["expect"], key


def test_the_readmes_words_about_the_wikipedia_run_are_what_the_outcome_says() -> None:
    """Counts and directions written as words, which the number check does not see."""
    readme = (RESULTS.parent / "README.md").read_text()
    run, pred, out = (
        committed("wiki_scale"),
        committed("wiki_scale_prediction"),
        committed("wiki_scale_outcome"),
    )
    r, ref = run["retrieval"], pred["reference"]
    rows = [committed("parts_build_nq"), committed("parts_build_msmarco"), run]
    peak3 = thirds(run, "peak_rss_bytes")
    said = {
        "all 12 held.": out["held"] == out["of"] and not out["not_scored"],
        "and top-100 equals it to four places.": f"{r['top100']:.4f}" == f"{ref['top100']:.4f}",
        "Top-20 accuracy is 0.0008 above the published figure": r["top20"] > ref["top20"],
        "so by its rule the index reproduces Pyserini's published BM25 on this test.": all(
            abs(r[k] - ref[k]) <= c["tolerance"]
            for k in ("top20", "top100")
            for c in pred["claims"]
            if c["id"] == k
        ),
        "The three rows are three runs on three CPU models,": len(
            {x["machine"]["cpu"] for x in rows}
        )
        == 3,
        "Two claims held narrowly,": len(narrow(out)) == 2,
        "The parts' peaks rose over the first third of the 42 full parts "
        "and were level after it:": (
            moved(peak3[0]),
            moved(peak3[1] + peak3[2]),
            mean(peak3[0]) < mean(peak3[1]),
            len(full_parts(run)),
        )
        == ("rose", "were level", True, 42),
        "and the last ten full parts average": len(full_parts(run)) >= 21,
        "so the next size is built with this merge as it is.": out["next_size"]["go"] is True,
        "was pushed before the run": run["generated_at"].replace("+00:00", "Z")
        > out["pushed"]["prediction"],
    }
    for sentence, true in said.items():
        assert readme.count(sentence) == 1, sentence
        assert true, sentence


def test_topics_check_compares_questions_and_answers_in_order(tmp_path: Path) -> None:
    from search_engine.bench.wiki_outcome import topics_check

    ours = tmp_path / "nq-test.qa.csv"
    ours.write_text("who wrote it\t['Ann', 'Bo']\nwhere is x\t['here']\n")
    same = tmp_path / "same.jsonl"
    same.write_text(
        '{"question": "who wrote it", "answer": ["Ann", "Bo"]}\n'
        '{"question": "where is x", "answer": ["here"]}\n'
    )
    swapped = tmp_path / "swapped.jsonl"
    swapped.write_text(
        '{"question": "where is x", "answer": ["here"]}\n'
        '{"question": "who wrote it", "answer": ["Ann", "Bo"]}\n'
    )
    other = tmp_path / "other.jsonl"
    other.write_text(
        '{"question": "who wrote it", "answer": ["Ann"]}\n'
        '{"question": "where is x", "answer": ["here"]}\n'
    )
    a = topics_check(ours, same)
    assert (a["same_questions_in_order"], a["same_answers_in_order"]) == (True, True)
    assert a["questions_sha256"]["ours"] == a["questions_sha256"]["theirs"]
    b = topics_check(ours, swapped)
    assert (b["same_questions_in_order"], b["same_question_set"]) == (False, True)
    c = topics_check(ours, other)
    assert (c["same_questions_in_order"], c["same_answers_in_order"]) == (True, False)
