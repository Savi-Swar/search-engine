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
            f"had an {m['machine']['cpu']}. The runs differ in CPU and in rounds, so the "
            "cause of the difference is not separated here. designs_agree missed with them: "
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
            "after it, and returned the command's own code.",
        ],
    }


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
