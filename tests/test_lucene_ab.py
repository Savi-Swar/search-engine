"""The Lucene comparison's ranking verdicts and timing summaries."""

import shutil
import statistics
from pathlib import Path

import pytest

from search_engine.bench import lucene_ab as la


def hits(*pairs):
    return [(d, s) for d, s in pairs]


def test_identical_lists():
    a = hits(("a", 3.0), ("b", 2.0), ("c", 1.0))
    v = la.compare_hits(a, list(a), 3)
    assert v["verdict"] == "identical" and v["score_ok"] and v["max_rel"] == 0.0


def test_a_swap_inside_a_tie_is_tie_only():
    a = hits(("a", 3.0), ("b", 2.0), ("c", 2.0), ("d", 1.0))
    b = hits(("a", 3.0), ("c", 2.0), ("b", 2.0000001), ("d", 1.0))
    v = la.compare_hits(a, b, 4)
    assert v["verdict"] == "tie_only" and v["first"] == 1


def test_a_swap_across_distinct_scores_is_a_mismatch():
    a = hits(("a", 3.0), ("b", 2.0), ("c", 1.0))
    b = hits(("b", 3.0), ("a", 2.0), ("c", 1.0))
    assert la.compare_hits(a, b, 3)["verdict"] == "mismatch"


def test_a_different_document_tied_at_the_cut_is_tie_only():
    a = hits(("a", 3.0), ("b", 1.0))
    b = hits(("a", 3.0), ("z", 1.0))
    assert la.compare_hits(a, b, 2)["verdict"] == "tie_only"
    # but not when the list is shorter than k: then nothing ran past the cut
    assert la.compare_hits(a, b, 3)["verdict"] == "mismatch"


def test_a_different_document_inside_the_list_is_a_mismatch():
    a = hits(("a", 3.0), ("b", 2.0), ("c", 1.0))
    b = hits(("a", 3.0), ("z", 2.0), ("c", 1.0))
    assert la.compare_hits(a, b, 3)["verdict"] == "mismatch"


def test_scores_that_disagree_fail_the_score_check():
    a = hits(("a", 3.0), ("b", 2.0))
    b = hits(("a", 3.0), ("b", 2.01))
    v = la.compare_hits(a, b, 2)
    assert v["verdict"] == "identical" and not v["score_ok"]
    assert v["max_rel"] == pytest.approx(0.01 / 2.01)


def test_lists_of_different_length_are_a_mismatch():
    a = hits(("a", 3.0), ("b", 2.0))
    assert la.compare_hits(a, a[:1], 2)["verdict"] == "mismatch"


def test_tie_groups():
    assert la.tie_groups([3.0, 2.0, 2.0, 1.0]) == [(0, 1), (1, 3), (3, 4)]
    assert la.tie_groups([]) == []


def test_ranking_summary_counts():
    vs = [
        {"verdict": "identical", "score_ok": True, "max_rel": 0.0},
        {"verdict": "tie_only", "score_ok": True, "max_rel": 1e-6},
        {"verdict": "mismatch", "score_ok": False, "max_rel": 0.5},
    ]
    s = la.ranking_summary(vs)
    assert (s["identical"], s["tie_only"], s["mismatch"], s["score_not_ok"]) == (1, 1, 1, 1)
    assert s["max_rel"] == 0.5


def test_p99_interpolates_like_numpy():
    xs = list(range(1, 101))
    assert la.p99(xs) == pytest.approx(99.01)
    assert la.p99([5.0]) == 5.0


def test_per_query_takes_round_means_then_the_median():
    rounds = [[[10, 20], [1, 1]], [[30, 30], [3, 5]], [[0, 2], [2, 2]]]
    assert la.per_query(rounds) == [statistics.median([15, 30, 1]), statistics.median([1, 4, 2])]


def test_ratios_are_lucene_over_ours():
    s = la.timing_summary([2e6, 4e6], [1e6, 2e6])
    assert s["mean_ratio"] == pytest.approx(2.0) and s["p99_ratio"] == pytest.approx(2.0)
    assert s["lucene_mean_ms"] == pytest.approx(3.0)


def test_warm_passes():
    assert la.warm_passes(3452, 2, 20_000) == 6
    assert la.warm_passes(6980, 2, 20_000) == 3
    assert la.warm_passes(100_000, 2, 20_000) == 2


def test_default_build_order_runs_each_arm_twice_in_both_positions():
    order = la.DEFAULT_ORDER.split()
    assert order == order[::-1]
    assert all(order.count(a) == 2 for a in set(order))
    args = la.parser().parse_args(["run", "--dataset", "nq", "--out", "x"])
    assert args.build_order == la.DEFAULT_ORDER and args.k == 10 and args.rounds == 3


def test_the_pinned_jar_is_anserini_2_4_0():
    assert la.ANSERINI["version"] == "2.4.0" and la.ANSERINI["lucene"] == "10.5.0"
    assert la.ANSERINI["url"].endswith("anserini-2.4.0-fatjar.jar")
    assert len(la.ANSERINI["sha256"]) == 64


def test_attribute_names_differing_documents_and_terms():
    a = hits(("a", 3.0), ("b", 2.0))
    b = hits(("a", 3.0), ("c", 2.0))
    why = la.attribute(a, b, ["istanbul", "visit"], {"c", "z"}, {"istanbul"})
    assert why == {"docs": ["c"], "terms": ["istanbul"], "attributed": True}
    assert la.attribute(a, b, ["visit"], {"z"}, set())["attributed"] is False


def test_attribution_summary_counts_only_mismatches_and_score_gaps():
    vs = [
        {"verdict": "identical", "score_ok": True},
        {"verdict": "tie_only", "score_ok": True, "why": {"attributed": False}},
        {"verdict": "mismatch", "score_ok": True, "why": {"attributed": True}},
        {"verdict": "identical", "score_ok": False, "why": {"attributed": False}},
    ]
    s = la.attribution_summary(vs)
    assert s == {"flagged": 3, "mismatch_or_score": 2, "attributed": 1, "not_attributed": 1}


def test_compare_analyzers_against_lucene(tmp_path):
    cache = Path.home() / "Projects" / ".cache" / "anserini"
    jars = list(cache.glob("anserini-2.4.0-fatjar.jar"))
    if not jars:
        pytest.skip("no Anserini jar here")
    if shutil.which(la.java_bin("javac")) is None:
        pytest.skip("no javac")
    jar = jars[0]
    classes = la.compile_timer(jar, tmp_path / "classes")
    items = [
        ("1", "Visit Istanbul today"),
        ("2", "plain words only"),
        # one of the differences README's analyzer paragraph still lists
        ("3", "a \u02f9word\u02fa here"),
        ("4", "a trademark\u2122 sign"),
    ]
    summary, docs, terms = la.compare_analyzers(jar, classes, iter(items), la_analyze())
    assert summary["n"] == 4 and docs == {"3"}
    assert terms == {"\u02f9word\u02fa", "\u02f9word", "\u02fa"}


def la_analyze():
    from search_engine import analyze

    return analyze


def test_flagged_accepts_tie_only_and_rejects_score_or_mismatch():
    from search_engine.bench.lucene_ab import flagged

    assert not flagged({"verdict": "identical", "score_ok": True})
    assert not flagged({"verdict": "tie_only", "score_ok": True})
    assert flagged({"verdict": "identical", "score_ok": False})
    assert flagged({"verdict": "mismatch", "score_ok": True})


def test_avgdl_summary_sorts_every_flagged_query():
    from search_engine.bench.lucene_ab import avgdl_summary

    def v(verdict, ok, attributed):
        return {"verdict": verdict, "score_ok": ok, "why": {"attributed": attributed}}

    built = [
        v("identical", False, False),  # cleared by avgdl
        v("mismatch", True, True),  # stays: token-attributed
        v("mismatch", True, False),  # stays: unexplained
        v("identical", True, False),  # fine both ways
        v("identical", True, True),  # newly flagged after the patch, attributed
    ]
    patched = [
        v("identical", True, False),
        v("mismatch", True, True),
        v("tie_only", False, False),
        v("tie_only", True, False),
        v("mismatch", True, True),
    ]
    assert avgdl_summary(built, patched) == {
        "flagged_built": 3,
        "cleared_by_avgdl": 1,
        "token_attributed": 2,
        "unexplained": 1,
        "flagged_patched": 3,
    }


def test_set_header_avgdl_writes_only_bytes_8_to_12(tmp_path):
    import struct

    from search_engine.bench.lucene_ab import set_header_avgdl

    f = tmp_path / "ix"
    body = b"SEIX" + struct.pack("<I", 2) + struct.pack("<f", 39.8) + b"\x01" * 20
    f.write_bytes(body)
    new = struct.unpack("<I", struct.pack("<f", 39.85))[0]
    old = set_header_avgdl(f, new)
    assert old == struct.unpack("<I", struct.pack("<f", 39.8))[0]
    out = f.read_bytes()
    assert out[:8] == body[:8] and out[12:] == body[12:]
    assert struct.unpack("<f", out[8:12])[0] == struct.unpack("<f", struct.pack("<f", 39.85))[0]


def test_attribution_needs_only_one_of_documents_or_terms():
    hits = [("d1", 2.0), ("d2", 1.0)]
    assert la.attribute(hits, hits, ["t"], {"d2"}, set())["attributed"] is True
    assert la.attribute(hits, hits, ["t"], set(), {"t"})["attributed"] is True
    assert la.attribute(hits, hits, ["t"], {"x"}, {"u"})["attributed"] is False


def test_tolerances_hold_at_equality(monkeypatch):
    # dyadic numbers: rel(1.0, 0.75) is exactly 0.25
    monkeypatch.setattr(la, "TIE_REL", 0.25)
    monkeypatch.setattr(la, "SCORE_REL", 0.25)
    assert la.tie_groups([1.0, 0.75]) == [(0, 2)]
    assert la.tie_groups([1.0, 0.75 - 2**-20]) == [(0, 1), (1, 2)]
    assert la.compare_hits([("a", 1.0)], [("a", 0.75)], 1)["score_ok"] is True
    assert la.compare_hits([("a", 1.0)], [("a", 0.75 - 2**-20)], 1)["score_ok"] is False


@pytest.mark.parametrize("avgdl", [161.70711, 161.0])
def test_lucene_stats_reads_the_avgdl_bits_as_hex(monkeypatch, tmp_path, avgdl):
    """161.0 is 0x43210000, whose hex has no letter, so a decimal read of it
    would still parse and give another number."""
    import struct
    import subprocess as sp

    bits = struct.unpack("<I", struct.pack("<f", avgdl))[0]

    def fake(cmd, **kw):
        assert cmd[-2:] == ["stats", str(tmp_path)]
        return sp.CompletedProcess(cmd, 0, stdout=f"stats 5183 5182 838123 {bits:x}\n")

    monkeypatch.setattr(la.subprocess, "run", fake)
    s = la.lucene_stats(Path("jar"), Path("cls"), tmp_path)
    assert s == {
        "max_doc": 5183,
        "doc_count": 5182,
        "sum_total_term_freq": 838123,
        "avgdl_bits": bits,
        "avgdl": struct.unpack("<f", struct.pack("<I", bits))[0],
    }
    assert s["avgdl"] == pytest.approx(avgdl, rel=1e-7)


def test_a_comma_build_order_is_recorded_with_spaces():
    a = la.parser().parse_args(
        ["run", "--dataset", "scifact", "--out", "x", "--build-order", "A4,O4,O4,A4"]
    )
    assert a.build_order == "A4 O4 O4 A4"
    assert la.build_order(" A1  O1 ") == "A1 O1"
