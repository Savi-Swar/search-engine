"""The pure parts of bench/bp_ab.py: the exactness rule and the summaries."""

from __future__ import annotations

import pytest

from search_engine.bench.bp_ab import (
    mapped,
    paired_ratios,
    ratio_of_sums,
    same_top,
    slowest,
    time_summary,
)


def test_same_top_allows_other_documents_only_at_the_kth_score() -> None:
    a = [(1, 9), (2, 7), (3, 5), (4, 5)]
    assert same_top(a, list(a))
    # a different document tied at the k-th score is the same top k
    assert same_top(a, [(1, 9), (2, 7), (3, 5), (8, 5)])
    # a different document above it is not
    assert not same_top(a, [(1, 9), (6, 7), (3, 5), (4, 5)])
    # nor is any other score
    assert not same_top(a, [(1, 9), (2, 7), (3, 5), (4, 4)])
    assert not same_top(a, a[:3])
    assert same_top([], [])


def test_mapped_reads_the_order_as_new_to_old() -> None:
    assert mapped([(0, 3), (2, 1)], [5, 6, 7]) == [(5, 3), (7, 1)]


def test_slowest_takes_one_percent_and_at_least_one() -> None:
    t = list(range(200))
    assert slowest(t) == [199, 198]
    assert slowest([3.0, 1.0]) == [0]
    assert ratio_of_sums([1, 2, 4], [2, 2, 2], [2]) == 0.5


def test_time_summary_ratios() -> None:
    orig = [1.0] * 99 + [100.0]
    bp = [1.0] * 99 + [50.0]
    s = time_summary(orig, bp)
    assert s["ratio_slowest_1pct"] == 0.5
    assert s["ratio_total"] == pytest.approx(149 / 199)
    assert s["median_query_ratio"] == 1.0


def test_paired_ratios_read_each_side_by_who_led() -> None:
    # query 0: original led (o, b, b, o); query 1: BP led (b, o, o, b)
    ns = [[[10, 5, 5, 10], [5, 10, 10, 5]]]
    r = paired_ratios(ns, [[True, False]])
    assert r["first_touch"] == 0.5
    assert r["all_four"] == 0.5


def _run(arms: list[str], sha: str = "s") -> dict:
    from search_engine.bench.bp_ab import COUNTERS

    work = {c: {"ratio": 1.0, "ratio_slowest_1pct": 1.0} for c in COUNTERS}
    t = {"ratio_total": 0.9, "ratio_slowest_1pct": 0.8}
    return {
        "arms": arms,
        "exact": {
            **{a: {"mismatches": 0} for a in arms},
            "arms_against_exhaustive": {a: 0 for a in arms},
        },
        "paired": {a: {"mismatches": 0, "first_touch": 0.92} for a in arms},
        "bp": {"order_sha256": sha, "wall_s": 300.0},
        "peak_rss_kib": 5 * 2**20,
        "packed_ratio": 0.94,
        "log_gap_bits": {"orig": 100.0, "bp": 60.0},
        "times": {a: dict(t) for a in arms},
        "work": {a: {c: dict(v) for c, v in work.items()} for a in arms},
        "against_baseline": {
            a: {"ratio_total": 0.9 if i == 0 else 1.2, "ratio_slowest_1pct": 0.8 if i == 0 else 1.3}
            for i, a in enumerate(arms)
        },
    }


def _files() -> dict:
    from search_engine.bench.bp_ab import ARMS, BMW, DATASETS

    out = {}
    for d in DATASETS:
        out[f"bp_ab_{d}"] = _run(list(ARMS))
        out[f"bp_ab_{d}"]["work"][BMW]["steps"]["ratio"] = 0.5
        out[f"bp_ab_{d}"]["times"][BMW]["ratio_total"] = 0.6
        out[f"bp_ab_{d}_order"] = {
            "bp": {"order_sha256": "s", "wall_s": 310.0},
            "peak_rss_kib": 2**22,
        }
    return out


def test_every_claim_is_scored_at_its_bound() -> None:
    from search_engine.bench.bp_ab import CLAIMS, score

    s = score(_files())
    assert [c["id"] for c in s] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in s), [c for c in s if not c["held"]]


def test_a_mismatch_or_another_order_fails_its_claim() -> None:
    from search_engine.bench.bp_ab import score

    f = _files()
    f["bp_ab_nq"]["paired"]["block_maxscore+nt+pf8"]["mismatches"] = 1
    f["bp_ab_hotpotqa_order"]["bp"]["order_sha256"] = "other"
    f["bp_ab_hotpotqa_order"]["peak_rss_kib"] = 9 * 2**20
    missed = {c["id"] for c in score(f) if not c["held"]}
    assert missed == {"exact_nq", "bp_repeat_hotpotqa", "bp_rss_hotpotqa"}


def test_order_sha256_is_the_u32_bytes() -> None:
    import hashlib

    from search_engine.bench.bp_ab import order_sha256

    order = list(range(70000))[::-1]
    want = hashlib.sha256(b"".join(x.to_bytes(4, "little") for x in order)).hexdigest()
    assert order_sha256(order) == want


def test_the_prediction_holds_claims_and_basis_from_the_committed_files() -> None:
    import json

    from search_engine.bench.bp_ab import CLAIMS
    from search_engine.bench.util import RESULTS_DIR

    pred = json.loads((RESULTS_DIR / "bp_ab_prediction.json").read_text())
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in CLAIMS
    ]
    files = {"sizing_dbpedia": "bp_ab_size_dbpedia.json"}
    files |= {f"smoke {k}": f"bp_ab_smoke_{k}.json" for k in pred["basis"]["smoke"]["files"]}
    for key, name in files.items():
        b = (
            pred["basis"]["sizing_dbpedia"]
            if key == "sizing_dbpedia"
            else pred["basis"]["smoke"]["files"][key.split(" ", 1)[1]]
        )
        d = json.loads((RESULTS_DIR / name).read_text())
        assert b["docs"] == d["docs"] and b["queries"] == d["queries"]
        assert b["packed_ratio"] == d["packed_ratio"]
        assert b["gap_ratio"] == d["log_gap_bits"]["bp"] / d["log_gap_bits"]["orig"]
        assert b["bp_wall_s"] == d["bp"]["wall_s"]
        for a in d["arms"]:
            assert b["steps_ratio"][a] == d["work"][a]["steps"]["ratio"]
            assert b["time_ratio"][a] == d["times"][a]["ratio_total"]
            assert b["slow_ratio"][a] == d["times"][a]["ratio_slowest_1pct"]
            assert b["against_baseline_slow"][a] == d["against_baseline"][a]["ratio_slowest_1pct"]
            assert b["tie_only"][a] == d["exact"][a]["tie_only"]
        assert b["mismatches"] == 0 == sum(d["exact"][a]["mismatches"] for a in d["arms"])


def _committed() -> dict:
    import json

    from search_engine.bench.bp_ab import DATASETS
    from search_engine.bench.util import RESULTS_DIR

    return {
        f"bp_ab_{d}{j}": json.loads((RESULTS_DIR / f"bp_ab_{d}{j}.json").read_text())
        for d in DATASETS
        for j in ("", "_order")
    }


def test_the_outcome_is_the_score_of_the_committed_runs() -> None:
    import json

    from search_engine.bench.bp_ab import score
    from search_engine.bench.util import RESULTS_DIR

    o = json.loads((RESULTS_DIR / "bp_ab_outcome.json").read_text())
    claims = score(_committed())
    assert o["claims"] == claims
    assert (o["held"], o["of"]) == (sum(c["held"] for c in claims), len(claims))
    for name, run in _committed().items():
        assert run["phase"] == "done" and run["machine"]["extension_build"] == "release", name


def outcome_fragments() -> list[str]:
    """Every number in the outcome's reading, rebuilt from the run files."""
    f = _committed()
    h, n = f["bp_ab_hotpotqa"], f["bp_ab_nq"]
    base, bmw = "maxscore+nt+pf8", "block_max"
    return [
        f"took {h['times'][base]['ratio_total']:.3f} of its time",
        f"{h['times'][base]['ratio_slowest_1pct']:.3f} on the slowest 1%",
        f"with {h['work'][base]['steps']['ratio']:.2f} times the steps",
        f"block-max WAND took {h['work'][bmw]['steps']['ratio']:.3f} of its steps",
        f"and {h['times'][bmw]['ratio_total']:.3f} of its time",
        f"at {h['against_baseline'][bmw]['ratio_total']:.3f} of the baseline's",
        f"and {h['against_baseline'][bmw]['ratio_slowest_1pct']:.3f} on the slowest 1%",
        f"fell only to {n['log_gap_bits']['bp'] / n['log_gap_bits']['orig']:.3f}",
        f"MaxScore took {n['times'][base]['ratio_total']:.2f} times its time",
        f"and {n['work'][base]['steps']['ratio']:.3f} times its steps",
        f"block-max WAND {n['times'][bmw]['ratio_total']:.3f} times its time",
    ]


def test_the_outcome_reading_matches_the_runs() -> None:
    import json

    from search_engine.bench.util import RESULTS_DIR

    o = json.loads((RESULTS_DIR / "bp_ab_outcome.json").read_text())
    c = o["corpus_order"]["nq"]
    pairs = f"{c['adjacent_same_title']:,} of its {c['passages'] - 1:,} adjacent pairs"
    frags = [*outcome_fragments(), pairs]
    missing = [x for x in frags if x not in o["reading"]]
    assert missing == [], missing
    # the reading says HotpotQA's order groups nothing
    assert o["corpus_order"]["hotpotqa"]["adjacent_same_title"] == 0
    assert "HotpotQA, one passage per article, has none" in o["reading"]


def test_a_mismatch_against_exhaustive_or_in_any_check_fails_exact() -> None:
    from search_engine.bench.bp_ab import BASE, BMW, score

    for where in ("arms", "exhaustive", "paired"):
        f = _files()
        run = f["bp_ab_hotpotqa"]
        if where == "arms":
            run["exact"][BMW]["mismatches"] = 1
        elif where == "exhaustive":
            run["exact"]["arms_against_exhaustive"][BASE] = 1
        else:
            run["paired"][BASE]["mismatches"] = 1
        missed = {c["id"] for c in score(f) if not c["held"]}
        assert missed == {"exact_hotpotqa"}, where


def test_corpus_order_counts_adjacent_titles(tmp_path) -> None:
    import json

    from search_engine.bench.corpus_order import adjacent_same_title

    rows = [("a", "A"), ("b", "A"), ("c", "B"), ("d", "A"), ("e", "A"), ("f", "A")]
    p = tmp_path / "corpus.jsonl"
    p.write_text("".join(json.dumps({"_id": i, "title": t, "text": ""}) + "\n" for i, t in rows))
    assert adjacent_same_title(p) == {"passages": 6, "adjacent_same_title": 3}


def test_title_groups_and_group_runs() -> None:
    import json

    from search_engine.bench.bp_doc import group_runs, title_groups

    lines = [json.dumps({"title": t}) for t in ["a", "a", "b", "c", "c", "a"]]
    groups, st = title_groups(lines)
    assert groups == [0, 0, 1, 2, 2, 0]
    assert st == {"groups": 3, "groups_split_in_file": 1}
    assert group_runs([0, 1, 5, 2, 3, 4], groups) == {"groups": 3, "not_one_run": 0}
    assert group_runs([0, 1, 2, 3, 4, 5], groups) == {"groups": 3, "not_one_run": 1}
    assert group_runs([1, 0, 5, 2, 3, 4], groups) == {"groups": 3, "not_one_run": 1}


def test_bp_doc_prediction_claims_are_the_scorers() -> None:
    import json

    from search_engine.bench.bp_doc import CLAIMS
    from search_engine.bench.util import RESULTS_DIR

    pred = json.loads((RESULTS_DIR / "bp_doc_prediction.json").read_text())
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in CLAIMS
    ]
    nq = json.loads((RESULTS_DIR / "bp_ab_nq.json").read_text())
    b = pred["basis"]["bp_ab_nq"]
    assert b["passage_bp_order_sha256"] == nq["bp"]["order_sha256"]
    assert b["passage_bp_wall_s"] == nq["bp"]["wall_s"]


def test_grouped_bp_from_python_keeps_groups_and_answers_the_same() -> None:
    from search_engine import InvertedIndex
    from search_engine.bench.bp_doc import group_runs

    ix = InvertedIndex()
    groups = []
    for i in range(400):
        g = i // 4
        groups.append(g)
        ix.add(f"d{i}", f"t{g % 5}a t{g % 5}b{i % 3} w{i % 11} x{g % 7}")
    ix.build()
    order, _ = ix.bp_order(groups=groups)
    assert sorted(order) == list(range(400))
    assert group_runs(order, groups) == {"groups": 100, "not_one_run": 0}
    re = ix.permuted(order)
    for q in ["t1a w3", "t2b1 x4", "w7"]:
        a = sorted(ix.search(q, k=400))
        b = sorted(re.search(q, k=400))
        assert a == b


def test_bp_doc_outcome_is_the_score_of_the_committed_run() -> None:
    import json

    from search_engine.bench.bp_doc import score
    from search_engine.bench.util import RESULTS_DIR

    r = json.loads((RESULTS_DIR / "bp_doc_nq.json").read_text())
    prior = json.loads((RESULTS_DIR / "bp_ab_nq.json").read_text())
    o = json.loads((RESULTS_DIR / "bp_doc_outcome.json").read_text())
    claims = score(r, prior)
    assert o["claims"] == claims
    assert (o["held"], o["of"]) == (sum(c["held"] for c in claims), len(claims))
    assert r["phase"] == "done" and r["machine"]["extension_build"] == "release"


def bp_doc_fragments() -> list[str]:
    """Every number in bp_doc's outcome reading, rebuilt from the run file."""
    import json

    from search_engine.bench.util import RESULTS_DIR

    d = json.loads((RESULTS_DIR / "bp_doc_nq.json").read_text())
    base, bmw = "maxscore+nt+pf8", "block_max"
    t, w = d["times"], d["work"]
    return [
        f"every one of NQ's {d['grouping']['groups']:,} titles as one run",
        f"cost {d['bp']['doc']['wall_s']:.1f} s against passage-level BP's "
        f"{d['bp']['bp']['wall_s']:.1f} s",
        f"took {t[base]['doc']['ratio_total']:.3f} of its file-order time",
        f"block-max WAND {t[bmw]['doc']['ratio_total']:.3f}",
        f"({t[base]['bp']['ratio_total']:.3f} and {t[bmw]['bp']['ratio_total']:.3f})",
        f"took {w[base]['doc']['steps']['ratio']:.2f} times the steps",
        f"scored {w[base]['doc']['scored']['ratio']:.2f} times as many documents fully",
        f"(passage-level: {w[base]['bp']['scored']['ratio']:.2f} times)",
        f"fell to {d['log_gap_bits']['doc'] / d['log_gap_bits']['orig']:.3f} of the file order's",
    ]


def test_bp_doc_reading_matches_the_run() -> None:
    import json

    from search_engine.bench.util import RESULTS_DIR

    o = json.loads((RESULTS_DIR / "bp_doc_outcome.json").read_text())
    missing = [x for x in bp_doc_fragments() if x not in o["reading"]]
    assert missing == [], missing


def _bp_doc_committed() -> tuple[dict, dict]:
    import json

    from search_engine.bench.util import RESULTS_DIR

    r = json.loads((RESULTS_DIR / "bp_doc_nq.json").read_text())
    prior = json.loads((RESULTS_DIR / "bp_ab_nq.json").read_text())
    return r, prior


BP_DOC_MISSED = {"doc_ms_total", "doc_bmw_total", "doc_ms_slow", "doc_over_bp_ms"}


@pytest.mark.parametrize(
    "where",
    [
        ("exact", "maxscore+nt+pf8", "bp"),
        ("exact", "block_max", "doc"),
        ("exact", "against_exhaustive", "block_max"),
        ("exact", "against_exhaustive", "maxscore+nt+pf8"),
        ("paired", "maxscore+nt+pf8", "doc"),
        ("paired", "block_max", "bp"),
    ],
)
def test_bp_doc_a_mismatch_in_any_check_fails_only_exact(where: tuple[str, str, str]) -> None:
    from search_engine.bench.bp_doc import score

    r, prior = _bp_doc_committed()
    assert {c["id"] for c in score(r, prior) if not c["held"]} == BP_DOC_MISSED
    group, a, b = where
    if b in ("bp", "doc"):
        r[group][a][b]["mismatches"] = 1
    else:
        r[group][a][b] = 1
    assert {c["id"] for c in score(r, prior) if not c["held"]} == BP_DOC_MISSED | {"exact"}


def test_bp_doc_another_passage_order_fails_only_bp_repeats() -> None:
    from search_engine.bench.bp_doc import score

    r, prior = _bp_doc_committed()
    r["bp"]["bp"]["order_sha256"] = "0" * 64
    assert {c["id"] for c in score(r, prior) if not c["held"]} == BP_DOC_MISSED | {"bp_repeats"}
    r, prior = _bp_doc_committed()
    prior["bp"]["order_sha256"] = "0" * 64
    assert {c["id"] for c in score(r, prior) if not c["held"]} == BP_DOC_MISSED | {"bp_repeats"}


def test_bp_doc_outcome_names_the_runs_cpu() -> None:
    import json

    from search_engine.bench.util import RESULTS_DIR

    r, _ = _bp_doc_committed()
    o = json.loads((RESULTS_DIR / "bp_doc_outcome.json").read_text())
    assert o["run"]["cpu"] == r["machine"]["cpu"]
