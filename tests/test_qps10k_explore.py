"""bench/qps10k_explore.py: the pruning rules, the query cut, and both modes
end to end on a made-up tar."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from test_marco_v2_scale import FILES, PER_FILE, make_tar, write_queries

from search_engine import analyze
from search_engine.bench import qps10k_explore as qx


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


TERMS = [("what", 900), ("is", 0), ("quokka", 3), ("festival", 40), ("zebra", 3)]


def test_df_rules_drop_common_terms_and_never_every_term() -> None:
    assert qx.kept_terms("df10", TERMS, 1000) == {"is", "quokka", "festival", "zebra"}
    assert qx.kept_terms("df03", TERMS, 1000) == {"is", "quokka", "zebra"}
    # every term over the cut: the rarest stays
    assert qx.kept_terms("df03", [("what", 900), ("how", 800)], 1000) == {"how"}
    assert qx.kept_terms("base", TERMS, 1000) == {t for t, _ in TERMS}
    assert qx.kept_terms("df10", [], 1000) == set()


def test_top_rule_keeps_the_rarest_with_ties_by_term() -> None:
    assert qx.kept_terms("top3", TERMS, 1000) == {"is", "quokka", "zebra"}
    assert qx.kept_terms("top1", [("b", 5), ("a", 5)], 10) == {"a"}
    with pytest.raises(ValueError):
        qx.kept_terms("bogus", TERMS, 10)


def test_a_cut_query_analyzes_to_exactly_the_kept_terms() -> None:
    text = "What is the Zebra's festival, festival?"
    kept = {"zebra", "festiv"}
    q = qx.reduce_query(text, kept)
    assert q is not None
    assert sorted(analyze(q)) == sorted(t for t in analyze(text) if t in kept)
    assert qx.reduce_query(text, set(analyze(text))) == "What Zebra's festival, festival?"


def test_a_query_that_cannot_be_cut_by_words_is_refused() -> None:
    # a word mixing a kept and a dropped term
    def two(w: str) -> list[str]:
        return {"ab": ["a", "b"], "c": ["c"]}.get(w, ["a", "b", "c"] if w == "ab c" else [])

    assert qx.reduce_query("ab c", {"a", "c"}, tokens=two) is None
    # the words' terms differ from the whole text's
    assert qx.reduce_query("x y", {"x"}, tokens=lambda w: ["x"] if w == "x" else []) is None


def test_overlap_rank_and_floor() -> None:
    assert qx.overlap([1, 2, 3], [3, 2, 9]) == pytest.approx(2 / 3)
    assert qx.overlap([], []) == 1.0
    assert qx.rr_at(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert qx.rr_at(["a"] * 10 + ["c"], {"c"}) == 0.0
    assert qx.kth_floor([(4, bits(2.5)), (1, bits(1.25))], 2) == 1.25
    assert qx.kth_floor([(4, bits(2.5))], 2) == float("-inf")
    assert qx.slowest([1.0, 9.0, 3.0], share=0.5) == [1, 2]
    assert qx.slowest([1.0, 9.0, 3.0]) == [1]


def test_repeats_count_distinct_forms() -> None:
    r = qx.repeats(["What is X", "what  is x", "X what", "other"])
    assert r["queries"] == 4
    assert r["exact"]["distinct"] == 4
    assert r["normalized"]["distinct"] == 3
    assert r["terms"]["distinct"] == 2
    assert r["terms"]["hit_rate_upper_bound"] == 0.5


def _args(tmp_path: Path, mode: str) -> list[str]:
    tar = tmp_path / "v2.tar"
    if not tar.exists():
        make_tar(tar)
        write_queries(tmp_path / "q")
        (tmp_path / "counts.json").write_text(
            json.dumps({f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)})
        )
    return [
        mode,
        "--limit",
        str(FILES * PER_FILE),
        "--part-docs",
        "10",
        "--workers",
        "2",
        "--prefixes",
        "12",
        "6",
        "3",
        "--tar",
        str(tar),
        "--counts",
        str(tmp_path / "counts.json"),
        "--data-root",
        str(tmp_path / "data"),
        "--queries-root",
        str(tmp_path / "q"),
        "--queries-dir",
        str(tmp_path / "q"),
        "--work-dir",
        str(tmp_path / "work"),
        "--warm",
        "2",
        "--results-dir",
        str(tmp_path / "results"),
    ]


def test_sizes_mode_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    r = qx.main(_args(tmp_path, "sizes"))
    assert r["phase"] == "done" and r["kind"] == "exploration, not scored"
    assert [r["indexes"][n]["parts"] for n in ("12", "6", "3")] == [12, 6, 3]
    big = r["sizes"]["12"]
    assert big["docs"] == FILES * PER_FILE
    assert r["sizes"]["3"]["docs"] == 30
    assert big["oracle1"]["same_scores_as_base"] == len(r["qids"])
    assert big["batch1"]["qps"] > 0 and "oracle1" not in r["sizes"]["6"]
    assert r["repeats"]["queries"] == len(r["qids"]) == 6
    saved = json.loads((tmp_path / "results" / "qps10k_sizes_explore.json").read_text())
    assert saved["phase"] == "done"
    assert not (tmp_path / "work").exists()


def test_prune_mode_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    r = qx.main(_args(tmp_path, "prune"))
    assert r["phase"] == "done"
    assert [p["arm"] for p in r["passes"]] == ["base", *qx.RULES, *reversed(qx.RULES), "base"]
    s = r["summary"]
    assert s["base"]["overlap_at_10_mean"] == 1.0
    assert s["base"]["identical_top10"] == len(r["qids"])
    assert set(s) == {"base", *qx.RULES}
    # dev q4 is judged 0 only; the other five have a judged passage in the 120
    assert r["judged_in_shard"] == 5
    assert all(len(v["ms"]) == len(r["qids"]) for v in r["raw"].values())
