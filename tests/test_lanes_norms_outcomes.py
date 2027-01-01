"""The scored runs against Lucene (lanes 1 and 2) and the MS MARCO v2 norms rerun:
the committed outcomes are the committed runs rescored, and every sentence in
their prose is rebuilt from the runs."""

from __future__ import annotations

import gzip
import json
import shutil
import statistics

import pytest

from search_engine.bench import lucene_lanes as ll
from search_engine.bench import marco_v2_outcome as mo
from search_engine.bench.lucene_ab import p99, per_query
from search_engine.bench.wiki_outcome import RESULTS
from search_engine.readme import dn, up

LANES_PIN = "064699a2e5b2ac78d6d81e2835562b643ef6b066"
NORMS_PIN = "ddfd14f9ccef8644632316bb1d9ee943d45decdc"
NAMES = {"msmarco": "MS MARCO v1", "v2_50m": "v2 50M"}
SETUP = (
    "pip install --user -q uv && export PATH=$HOME/.local/bin:$PATH && uv sync -q && "
    "df -h / /mnt | tail -2 && sudo mkdir -p /mnt/lab && sudo chown $(id -u) /mnt/lab && "
)


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def round_ratios(job: str, design: str) -> dict[str, list[float]]:
    """Lucene's time over ours, one round at a time, from the raw file."""
    with gzip.open(RESULTS / f"lucene_lanes_{job}_raw.json.gz") as f:
        rounds = json.load(f)[design]
    out: dict[str, list[float]] = {"mean": [], "p99": []}
    for r in rounds:
        lucene, ours = per_query([r["lucene"]]), per_query([r["ours"]])
        out["mean"].append(statistics.fmean(lucene) / statistics.fmean(ours))
        out["p99"].append(p99(lucene) / p99(ours))
    return out


def lanes_prose() -> dict[str, list[str]]:
    out, runs = load("lucene_lanes_outcome"), {j: load(f"lucene_lanes_{j}") for j in NAMES}
    m, v = runs["msmarco"], runs["v2_50m"]
    b = {j: r["build_summary"] for j, r in runs.items()}
    spread = {
        s: max(
            max(x) - min(x)
            for j in NAMES
            for d in ("paired", "blocks")
            for x in [round_ratios(j, d)[s]]
        )
        for s in ("mean", "p99")
    }
    speeds = "; ".join(
        f"{NAMES[j]}: mean {dn(r['paired']['mean_ratio'], '.3f')} paired and "
        f"{dn(r['blocks']['mean_ratio'], '.3f')} blocks, p99 "
        f"{dn(r['paired']['p99_ratio'], '.3f')} and "
        f"{dn(r['blocks']['p99_ratio'], '.3f')}"
        for j, r in runs.items()
    )
    a = {j: r["avgdl"] for j, r in runs.items()}
    build = {
        j: f"{dn(x['A4']['median_s'], '.1f')} s (Anserini) and {up(x['O4']['median_s'], '.1f')} s "
        f"(ours) on {NAMES[j]}, ratio {dn(x['A4']['median_s'] / x['O4']['median_s'], '.3f')}"
        for j, x in b.items()
    }
    merge = dn(v["optimize"]["ms"] / 1000, ".0f")
    return {
        "reading": [
            f"{out['held']} of {out['called']} claims held and all three targets missed. "
            "Ratios are Lucene's time over ours, so below 1 Lucene is faster.",
            f"Query time, one thread: {speeds}. Lucene is faster in every one of them. The "
            "ratios of single rounds of one design span at most "
            f"{up(spread['mean'], '.3f')} on the mean and {up(spread['p99'], '.3f')} on the p99, "
            "far less than the distance to 1.",
            "Both MS MARCO v1 latency bands missed low. They were set around the one-round "
            "smoke on an AMD EPYC 7763, where ours led on the mean (1.13 and 1.10); this run "
            f"had an {m['machine']['cpu']}. The runs differ in CPU, in rounds and in commit, so "
            "the cause of the difference is not separated here. designs_agree missed with them: "
            "on MS MARCO v1 the two designs' mean ratios are "
            f"{up(m['paired']['mean_ratio'] - m['blocks']['mean_ratio'], '.3f')} apart.",
            f"Build time at 4 threads: {build['msmarco']}; {build['v2_50m']}, just under "
            "its band's 0.9. By the prediction's design Anserini's time leaves out merging its "
            f"segments into one, which took {merge} s more on v2 50M; ours writes one file.",
            "Rankings: with Lucene's average length written into our file, "
            f"{a['msmarco']['flagged_patched']} MS MARCO v1 and {a['v2_50m']['flagged_patched']} "
            "v2 50M queries still differ from Lucene in ranking or score, and every one of them "
            "lists a document or has a term whose tokens the two analyzers cut differently: "
            f"{a['msmarco']['unexplained'] + a['v2_50m']['unexplained']} unexplained.",
            f"docs missed by one passage: Lucene's docCount on v2 50M is "
            f"{a['v2_50m']['lucene']['doc_count']:,}, because it counts only documents with at "
            f"least one indexed token, while its maxDoc and our index hold "
            f"{a['v2_50m']['lucene']['max_doc']:,}.",
        ],
        "notes": [
            f"Pinned commit {LANES_PIN} (tag lucene-lanes-pin); both jobs recorded it with a "
            "clean tree. Each job ran once and counts; no other scored run of either exists.",
            "MS MARCO v1: offload 52941545959 (-L -t 170, 2026-12-31, returned 0 after "
            f"2,447 s, {m['machine']['cpu']}). v2 50M: offload 52976858841 (-L -t 300, "
            f"2026-12-31, returned 0 after 7,489 s, {v['machine']['cpu']}).",
            "The command of each job, JOB being msmarco or v2_50m: "
            + SETUP
            + "uv run --no-sync python -m search_engine.bench.lucene_ab run $(uv run --no-sync "
            'python -m search_engine.bench.lucene_lanes args JOB) --out-dir "$OUT" --work '
            '/mnt/lab/w --jar-cache "$RUNNER_TEMP/anserini"; rc=$?; df -h / /mnt | tail -2; '
            "exit $rc",
            f"Pinning as recorded: our process on vCPU {m['affinity']['ours_queries'][0]}, the "
            f"whole JVM on vCPUs {m['affinity']['jvm_queries']}, the two hyperthreads of one core. "
            "The prediction's words were both processes on vCPU 2 with the JVM's own threads on "
            "vCPU 3; the JVM's query thread was free to use either, which favours Lucene, "
            "if anything.",
            "The -L and -t options are as submitted; the run records do not show them.",
            "Both runs used the analyzer as it was before PR 153, which reads Lucene's tokenizer "
            "tables; the prediction scores the code at the pin.",
        ],
    }


def norms_prose() -> dict[str, list[str]]:
    out, ref = load("marco_v2_norms_outcome"), load("marco_v2_norms_prediction")["reference"]
    v = out["values"]["lucene_anserini"]
    old = load("marco_v2_ties_outcome")["values"]["lucene_anserini"]
    moved = out["norm_arms_moved"]["lucene_anserini"]
    return {
        "reading": [
            f"{out['held']} of {out['of']} claims held and the row is not met: with Lucene's "
            "length encoding and Anserini's tie order, two of the four published figures are "
            "reproduced to their four decimals and two are not.",
            f"Reproduced: dev MRR@100, {v['dev']['mrr100']:.5f} against {ref['dev']['mrr100']} "
            f"(by {0.00005 - abs(v['dev']['mrr100_minus_reference']):.6f}, a narrow hit), and "
            f"dev2 R@1000, {v['dev2']['r1000']:.5f} against {ref['dev2']['r1000']}. Missed: "
            f"dev2 MRR@100, {v['dev2']['mrr100']:.5f} against {ref['dev2']['mrr100']}, and dev "
            f"R@1000, {v['dev']['r1000']:.5f} against {ref['dev']['r1000']}.",
            f"The corrected encoding moved this arm's MRR@100 by {moved['dev']:+.6f} on dev and "
            f"{moved['dev2']:+.6f} on dev2, and its R@1000 from {old['dev']['r1000']:.5f} to "
            f"{v['dev']['r1000']:.5f} on dev and from {old['dev2']['r1000']:.5f} to "
            f"{v['dev2']['r1000']:.5f} on dev2. The old encoding was therefore not the reason for "
            "the tie run's remainder on dev2, which is still unexplained.",
            "The arms with exact lengths read no norm and repeated the tie run to the last bit.",
        ],
        "limits": [
            "One run. Anserini's tie order is emulated, not run, and the comparison is with its "
            "published averages. The run used the analyzer as it was before PR 153, whose token "
            "differences from Lucene are a candidate for the remainder that no claim separates.",
        ],
        "run": [
            f"Offload 52939289643 (-L -t 200, 2026-12-31, returned 0 after 4,343 s, "
            f"{out['cpu']}) at the pinned commit {NORMS_PIN} (tag marco-v2-norms-pin). It is the "
            "only scored run.",
            "The job ran the prediction's command after `uv sync --frozen -q || exit 9;`, with "
            "lscpu, free, swapon and df printed before it and free, swapon, df, dmesg and ls "
            "after it, and returned the command's own code. The -L and -t options are as "
            "submitted; the run records do not show them.",
        ],
    }


def ties_addendum() -> str:
    """The norms prediction's third decision rule: the old norm arms are superseded."""
    v = load("marco_v2_norms_outcome")["values"]
    trec, ans = v["lucene_trec"], v["lucene_anserini"]
    return (
        "2027-01-01: the norm arms of results/marco_v2_ties.json (lucene_trec and "
        "lucene_anserini) are superseded. They ran with the one-byte length encoding that PR 148 "
        "corrected. The rerun with the corrected encoding (results/marco_v2_norms_outcome.json, "
        f"offload 52939289643) gives MRR@100 {trec['dev']['mrr100']:.5f} on dev and "
        f"{trec['dev2']['mrr100']:.5f} on dev2 for lucene_trec, and {ans['dev']['mrr100']:.5f} "
        f"and {ans['dev2']['mrr100']:.5f} for lucene_anserini. The arms with exact lengths stand: "
        "the rerun repeated them to the last bit. The claims stay as scored."
    )


def test_the_ties_outcome_says_its_norm_arms_are_superseded() -> None:
    assert load("marco_v2_ties_outcome")["addenda"] == [ties_addendum()]
    rule = load("marco_v2_norms_prediction")["decision_rules"][2]
    assert "marked superseded in a dated addendum to results/marco_v2_ties_outcome.json" in rule


def test_the_lanes_outcome_is_the_committed_runs_rescored(tmp_path) -> None:
    for j in NAMES:
        shutil.copy(RESULTS / f"lucene_lanes_{j}.json", tmp_path)
    shutil.copy(RESULTS / "lucene_lanes_outcome.json", tmp_path)
    got = ll.outcome(tmp_path, RESULTS / "lucene_lanes_prediction.json", LANES_PIN)
    assert got == load("lucene_lanes_outcome")
    assert all(j["counts"] for j in got["jobs"].values())


def test_the_norms_outcome_is_the_committed_run_rescored() -> None:
    computed = mo.norms_outcome(
        load("marco_v2_norms_prediction"),
        load("marco_v2_norms"),
        load("marco_v2_ties"),
        NORMS_PIN,
    )
    committed = load("marco_v2_norms_outcome")
    assert computed == {k: committed[k] for k in computed}
    assert committed["counts"] is True


@pytest.mark.parametrize("job", NAMES)
@pytest.mark.parametrize("design", ["paired", "blocks"])
def test_the_timing_summary_is_the_raw_rounds(job, design) -> None:
    with gzip.open(RESULTS / f"lucene_lanes_{job}_raw.json.gz") as f:
        rounds = json.load(f)[design]
    got = load(f"lucene_lanes_{job}")[design]
    lucene = per_query([r["lucene"] for r in rounds])
    ours = per_query([r["ours"] for r in rounds])
    assert got["rounds"] == len(rounds) == 3
    assert got["mean_ratio"] == pytest.approx(statistics.fmean(lucene) / statistics.fmean(ours))
    assert got["p99_ratio"] == pytest.approx(p99(lucene) / p99(ours))


def test_the_prose_is_rebuilt_from_the_runs() -> None:
    lanes, norms = load("lucene_lanes_outcome"), load("marco_v2_norms_outcome")
    for name, out, prose in (("lanes", lanes, lanes_prose()), ("norms", norms, norms_prose())):
        for key, sentences in prose.items():
            assert out[key] == sentences, (name, key)


def test_what_the_prose_says_beyond_its_numbers() -> None:
    lanes = load("lucene_lanes_outcome")
    assert not any(lanes["targets_met"].values()) and len(lanes["targets_met"]) == 3
    for j in NAMES:
        r = load(f"lucene_lanes_{j}")
        for d in ("paired", "blocks"):  # "Lucene is faster in every one of them"
            assert r[d]["mean_ratio"] < 1 and r[d]["p99_ratio"] < 1
            for s, ratios in round_ratios(j, d).items():
                assert max(ratios) < 1
                # "far less than the distance to 1"
                assert 5 * (max(ratios) - min(ratios)) < 1 - r[d][f"{s}_ratio"]
        assert r["avgdl"]["ours_docs"] == r["avgdl"]["lucene"]["max_doc"]
        assert (r["commit"], r["commit_dirty"]) == (LANES_PIN, False)
    basis = load("lucene_lanes_prediction")["basis"]["smokes"]["msmarco"]
    assert "AMD EPYC 7763, 1 round: mean 1.13 / 1.10" in basis
    v2 = load("lucene_lanes_v2_50m")
    assert v2["avgdl"]["lucene"]["max_doc"] - v2["avgdl"]["lucene"]["doc_count"] == 1
    held = {c["id"]: c["held"] for c in load("marco_v2_norms_outcome")["claims"]}
    assert [held[f"lucene_anserini_{s}_rounds"] for s in ("dev", "dev2")] == [True, False]
    assert [held[f"lucene_anserini_{s}_r1000_rounds"] for s in ("dev", "dev2")] == [False, True]
    ties, now = load("marco_v2_ties_outcome")["values"], load("marco_v2_norms_outcome")["values"]
    for arm in ("exact_trec", "exact_anserini"):
        for s in ("dev", "dev2"):
            assert now[arm][s]["mrr100"] == ties[arm][s]["mrr100"]


def test_what_the_readme_says_in_words_about_the_lanes() -> None:
    for j in NAMES:
        r = load(f"lucene_lanes_{j}")
        for d in ("paired", "blocks"):
            p50 = r[d]["lucene_p50_ms"] / r[d]["ours_p50_ms"]
            # "The medians are closer than the means, and the gap is widest at the p99"
            assert 1 > p50 > r[d]["mean_ratio"] > r[d]["p99_ratio"]
        assert r["lucene_reader"]["segments"] == 1
        assert r["avgdl"]["ranking"]["queries"] == r["queries"]
    assert [load(f"lucene_lanes_{j}")["config"]["ours_format"] for j in NAMES] == ["raw", "packed"]
    v2 = load("lucene_lanes_v2_50m")
    b = v2["build_summary"]
    # Anserini's build is faster, and slower once its merge to one segment is counted
    assert b["A4"]["median_s"] < b["O4"]["median_s"]
    assert min(b["A4"]["all_s"]) + v2["optimize"]["ms"] / 1000 > max(b["O4"]["all_s"])


def readme_part(start: str, end: str) -> str:
    text = (RESULTS.parent / "README.md").read_text()
    assert text.count(start) == 1, start
    return text[text.index(start) :].split(end, 1)[0]


def test_the_readme_keeps_the_direction_of_every_lanes_sentence() -> None:
    """The facts under these words are checked above and below; this keeps the words."""
    headline = readme_part("| BM25 query time against Lucene itself", "\n")
    section = readme_part("### Against Lucene itself", "\n### ")
    assert "| slower: Lucene's mean time is " in headline
    assert "the target, 1.2 times Lucene's speed, missed. Builds on 4 threads are level on v1 " in (
        headline
    )
    assert "and slower on v2 (" in headline
    for phrase in (
        "### Against Lucene itself: slower per query, builds level at best\n",
        "ours pinned to one vCPU and Lucene's JVM to both hyperthreads of that core (so its own "
        "threads need not share the query's vCPU, which favours Lucene, if anything)",
        "All three targets missed, and of the 16 claims 8 held",
        "Below 1, Lucene is faster. On the mean and the p99 it is faster on both collections, in "
        "both designs and in every single round.",
        "The medians are closer than the means, and the gap is widest at the p99, so ours loses "
        "most on its slowest queries.",
        "on an `AMD EPYC 7763`, had ours ahead on the mean, by ",
        "the bands set around it missed low",
        "The two runs differ in CPU, in rounds and in commit, so the cause is not separated.",
        "On 4 threads the builds are level on MS MARCO v1; on one thread, and on 50M passages, "
        "Anserini is faster.",
        "Its times leave out merging its segments into one, as the prediction fixed: on v2 that "
        "took another 116 s, which would put its total above ours, whose build always ends in one "
        "file. No claim was written on that total.",
        "every one of them lists a passage or has a term that the two analyzers cut differently",
        "these runs are from before, and query time with the newer one is not measured",
        "Ours reads the raw file on MS MARCO v1 and the packed one on v2, where the raw file would "
        "not fit the runner's memory.",
        "The `docs` claim missed by one passage: Lucene's count leaves out a passage with no "
        "indexed token.",
    ):
        assert section.count(phrase) == 1, phrase
    for j in NAMES:
        r = load(f"lucene_lanes_{j}")
        assert (r["affinity"]["ours_queries"], r["affinity"]["jvm_queries"]) == ([2], "2,3")
        # vCPUs 2 and 3 are one core: CPU NODE SOCKET CORE in lscpu -e
        rows = [x.split() for x in r["topology"]["cpu_topology"][1:]]
        core = {x[0]: x[3] for x in rows}
        assert core["2"] == core["3"] and core["0"] != core["2"]
        held = {c["id"]: c["held"] for c in load("lucene_lanes_outcome")["claims"]}
    assert not held["band:mean:msmarco"] and not held["band:p99:msmarco"]
    b = load("lucene_lanes_msmarco")["build_summary"]
    assert b["A1"]["median_s"] < b["O1"]["median_s"]
    assert abs(b["A4"]["median_s"] / b["O4"]["median_s"] - 1) < 0.01  # "level"


def test_the_readme_keeps_the_direction_of_every_norms_sentence() -> None:
    part = readme_part(
        "**The norm arms again, with the corrected encoding (2026-12-31).**", "\nLimits: "
    )
    for phrase in (
        "so its two one-byte rows are superseded: all four arms ran once more",
        "and it is not met: two of the four are reproduced, MRR@100 on dev (barely: it is 0.00005 "
        "under, at the edge of what rounds to 0.0719) and R@1000 on dev2.",
        "MRR@100 on dev2 stays 0.0003 under, and R@1000 on dev is 0.0002 over.",
        "The old encoding was not the reason for the dev2 gap: correcting it moved that arm by "
        "less than 0.0001 on either set.",
        "What is left is still not explained;",
        "is a candidate that no claim here tests",
        "The two arms with exact lengths repeated the earlier run to the last bit.",
    ):
        assert part.count(phrase) == 1, phrase
    out = load("marco_v2_norms_outcome")
    assert out["row_decision"]["met"] is False
    v = out["values"]["lucene_anserini"]
    assert v["dev"]["mrr100_minus_reference"] < 0 and v["dev2"]["mrr100_minus_reference"] < 0
    assert v["dev"]["r1000_minus_reference"] > 0
