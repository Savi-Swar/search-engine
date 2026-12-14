"""bench/index_scale.py: the memory and disk readings, the packed-size
estimate against a count done in Python, MRR@10, and one whole run on a
small corpus written in BEIR's layout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from search_engine import InvertedIndex
from search_engine.bench import index_scale
from search_engine.bench.index_scale import (
    claim_held,
    claim_values,
    disk,
    file_plan,
    maxrss_bytes,
    memory,
    packed_summary,
    parse_status,
    score_claims,
    streaming_build_needed,
)
from search_engine.evaluation import mrr_at_k, trec_order

STATUS = """Name:\tpython
VmPeak:\t  901234 kB
VmHWM:\t   20480 kB
VmRSS:\t   10240 kB
RssAnon:\t    8192 kB
RssFile:\t    2048 kB
RssShmem:\t       0 kB
Threads:\t4
"""


def test_parse_status_reads_resident_memory_in_bytes() -> None:
    assert parse_status(STATUS) == {
        "peak_rss_bytes": 20480 * 1024,
        "rss_bytes": 10240 * 1024,
        "anon_bytes": 8192 * 1024,
        "file_bytes": 2048 * 1024,
    }
    # VmPeak is virtual size, not resident: not read
    assert parse_status("VmPeak:\t 5 kB\n") == {}
    # a field without the kB unit is not guessed at
    assert parse_status("VmRSS:\t 5 pages\nVmHWM:\t7\n") == {}
    assert parse_status("") == {}


def test_maxrss_is_bytes_on_macos_and_kilobytes_on_linux() -> None:
    assert maxrss_bytes(1000, "darwin") == 1000
    assert maxrss_bytes(1000, "linux") == 1_024_000


def test_memory_reports_a_peak_at_least_the_current_size() -> None:
    m = memory()
    assert m["peak_rss_bytes"] > 10 * 2**20
    if "rss_bytes" in m:
        assert m["peak_rss_bytes"] >= m["rss_bytes"]
        assert m["rss_bytes"] == pytest.approx(m["anon_bytes"] + m["file_bytes"], rel=0.05)


def test_disk_probes_the_nearest_existing_parent(tmp_path: Path) -> None:
    missing = tmp_path / "not" / "there"
    out = disk([tmp_path, missing])
    here, there = out["paths"][str(tmp_path)], out["paths"][str(missing)]
    assert here["probed"] == str(tmp_path)
    assert there["probed"] == str(tmp_path)
    assert here["device"] == there["device"]
    assert 0 < here["free_bytes"] <= here["total_bytes"]
    assert "Filesystem" in out["df_k"]


def bits(v: int) -> int:
    return v.bit_length()


def packed_by_hand(postings: dict[str, list[tuple[int, int]]], size: int) -> dict:
    """The packed sizes counted directly from each term's (doc, tf) list."""
    doc_bytes = tf_bytes = blocks = n = 0
    doc_hist, tf_hist = [0] * 33, [0] * 33
    for plist in postings.values():
        prev = -1
        for i in range(0, len(plist), size):
            block = plist[i : i + size]
            gaps = []
            for d, _ in block:
                gaps.append(d - prev - 1)
                prev = d
            wd, wt = bits(max(gaps)), bits(max(tf - 1 for _, tf in block))
            doc_bytes += -(-len(block) * wd // 8)
            tf_bytes += -(-len(block) * wt // 8)
            doc_hist[wd] += len(block)
            tf_hist[wt] += len(block)
            blocks += 1
            n += len(block)
    return {
        "block_size": size,
        "postings": n,
        "blocks": blocks,
        "doc_bytes": doc_bytes,
        "tf_bytes": tf_bytes,
        "doc_width_hist": doc_hist,
        "tf_width_hist": tf_hist,
    }


def corpus(n: int = 700) -> list[tuple[str, str]]:
    """Documents over made-up words with very different document frequencies
    and term frequencies up to 9."""
    docs = []
    for i in range(n):
        words = ["common"]
        words += ["third"] * (1 + i % 3) if i % 3 == 0 else []
        words += ["seventh"] * 9 if i % 7 == 0 else []
        words += ["rare"] if i in (5, 400, 699) else []
        words += [f"only{i}"] * 2 if i % 50 == 0 else []
        docs.append((f"d{i}", " ".join(words)))
    return docs


@pytest.mark.parametrize("size", [1, 7, 64, 128, 1000])
def test_packed_estimate_matches_a_count_done_in_python(size: int) -> None:
    ix = InvertedIndex()
    expected: dict[str, list[tuple[int, int]]] = {}
    for i, (doc_id, text) in enumerate(corpus()):
        ix.add(doc_id, text)
        words = text.split()
        for w in set(words):
            expected.setdefault(w, []).append((i, words.count(w)))
    ix.build()
    assert ix.num_postings == sum(len(p) for p in expected.values())
    assert ix.packed_estimate(size) == packed_by_hand(expected, size)
    assert ix.packed_estimate()["block_size"] == 128
    with pytest.raises(ValueError):
        ix.packed_estimate(0)


def test_packed_summary_and_file_plan_arithmetic() -> None:
    est = {"postings": 1000, "blocks": 10, "doc_bytes": 900, "tf_bytes": 230}
    s = packed_summary(est, raw_bytes=8000)
    assert s["width_bytes"] == 20
    assert s["packed_bytes"] == 1150
    assert s["doc_bits_per_posting"] == pytest.approx(7.2)
    assert s["tf_bits_per_posting"] == pytest.approx(1.84)
    assert s["bits_per_posting"] == pytest.approx(9.2)
    assert s["packed_over_raw"] == pytest.approx(1150 / 8000)
    assert packed_summary({**est, "postings": 0}, 0)["bits_per_posting"] == 0.0
    plan = file_plan({"docs": 4000, "tfs": 4000, "dict_bytes": 1500, "doc_len": 500}, 1150, 10)
    assert plan["postings_bytes"] == 8000
    assert plan["other_bytes"] == 2000
    assert plan["postings_share"] == pytest.approx(0.8)
    # the other sections, the packed postings, and 8 bytes a block to find them
    assert plan["planned_bytes"] == 2000 + 1150 + 80
    assert plan["planned_over_current"] == pytest.approx(3230 / 10000)
    assert plan["other_share_of_planned"] == pytest.approx(2000 / 3230)


def test_section_bytes_are_the_saved_file(tmp_path: Path) -> None:
    ix = InvertedIndex()
    for doc_id, text in corpus(300):
        ix.add(doc_id, text)
    ix.build()
    path = tmp_path / "x.idx"
    ix.save(str(path))
    sections = dict(ix.section_bytes())
    assert sections["docs"] == sections["tfs"] == 4 * ix.num_postings
    assert sections["doc_len"] == 4 * ix.num_docs
    assert sections["blocks_last_doc"] == 4 * ix.num_blocks
    # 16 fixed bytes, then every section's 8-byte count and its payload padded to 8
    assert path.stat().st_size == 16 + sum(8 + -(-n // 8) * 8 for n in sections.values())
    loaded = InvertedIndex.load(str(path))
    assert dict(loaded.section_bytes()) == sections
    assert loaded.packed_estimate(128) == ix.packed_estimate(128)


def test_mrr_at_k_counts_the_first_relevant_hit_in_the_top_k() -> None:
    qrels = {
        "first": {"a": 1},
        "third": {"c": 2, "zz": 1},
        "eleventh": {"k": 1},
        "missing": {"a": 1},
        "unjudged": {"a": 0},
    }
    ten = [(chr(ord("a") + i), 10.0 - i) for i in range(11)]
    run = {"first": ten, "third": ten, "eleventh": ten, "unjudged": ten}
    # 1, 1/3, 0 (rank 11 is outside the top 10), 0 (no hits); the query with
    # no positive judgement is not counted
    assert mrr_at_k(run, qrels, 10) == pytest.approx((1 + 1 / 3 + 0 + 0) / 4)
    assert mrr_at_k(run, qrels, 11) == pytest.approx((1 + 1 / 3 + 1 / 11 + 0) / 4)
    assert mrr_at_k(run, qrels, 1) == pytest.approx(1 / 4)
    assert mrr_at_k({}, qrels) == 0.0
    assert mrr_at_k(run, {}) == 0.0


def test_trec_tie_order_is_by_score_then_document_id_descending() -> None:
    hits = [("a", 2.0), ("b", 2.0), ("c", 3.0), ("d", 1.0)]
    assert trec_order(hits) == [("c", 3.0), ("b", 2.0), ("a", 2.0), ("d", 1.0)]
    qrels = {"q": {"a": 1}}
    # in our order a is second; trec_eval puts b ahead of it
    assert mrr_at_k({"q": [("c", 3.0), ("a", 2.0), ("b", 2.0)]}, qrels) == pytest.approx(1 / 2)
    assert mrr_at_k(
        {"q": [("c", 3.0), ("a", 2.0), ("b", 2.0)]}, qrels, trec_ties=True
    ) == pytest.approx(1 / 3)


def write_beir(root: Path, name: str, docs: list[tuple[str, str]]) -> None:
    d = root / name
    (d / "qrels").mkdir(parents=True)
    with (d / "corpus.jsonl").open("w") as f:
        for doc_id, text in docs:
            f.write(json.dumps({"_id": doc_id, "title": "", "text": text}) + "\n")
    with (d / "queries.jsonl").open("w") as f:
        f.write(json.dumps({"_id": "q1", "text": "rare"}) + "\n")
        f.write(json.dumps({"_id": "q2", "text": "seventh third"}) + "\n")
        f.write(json.dumps({"_id": "q3", "text": "unjudged"}) + "\n")
    (d / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td400\t1\nq2\td0\t1\n")


def test_a_whole_run_on_a_small_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, results, kept = tmp_path / "beir", tmp_path / "results", tmp_path / "kept"
    write_beir(root, "toy", corpus(700))
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.setenv("OUT", str(kept))
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(index_scale, "machine", lambda: {"cpu": "test"})
    argv = ["index_scale", "toy", "--out", "toy_scale", "--data-root", str(root)]
    argv += ["--progress-every", "200", "--depth", "50", "--rounds", "2", "--drop-index"]
    monkeypatch.setattr(sys, "argv", argv)
    index_scale.main()
    out = json.loads((results / "toy_scale.json").read_text())
    assert json.loads((kept / "toy_scale.json").read_text()) == out
    assert out["phase"] == "done"
    assert out["corpus"]["docs"] == 700
    assert [g["docs"] for g in out["add_growth"]] == [200, 400, 600]
    ix = out["index"]
    assert ix["docs"] == 700 and ix["postings"] > 700
    assert ix["postings_per_doc"] == pytest.approx(ix["postings"] / 700)
    assert ix["sections"]["docs"] == 4 * ix["postings"]
    assert set(out["phases"]) == {"add", "build", "save", "load", "query_time"}
    for p in out["phases"].values():
        assert p["wall_s"] >= 0 and p["peak_rss_bytes"] > 0
    b = out["build_summary"]
    assert b["peak_rss_bytes"] == max(
        out["phases"][p]["peak_rss_bytes"] for p in ("add", "build", "save")
    )
    assert b["add_build_save_s"] == pytest.approx(
        sum(out["phases"][p]["wall_s"] for p in ("add", "build", "save"))
    )
    assert set(out["packed_estimate"]) == {"64", "128", "256"}
    p128 = out["packed_estimate"]["128"]
    assert p128["postings"] == ix["postings"]
    assert 0 < p128["bits_per_posting"] < 64
    assert out["file_plan"]["postings_bytes"] == 8 * ix["postings"]
    assert out["loaded"] == {"is_mapped": True, "heap_bytes": 0}
    q = out["quality"]
    assert q["split"] == "test"
    # q1 "rare": three documents hold it and tie; d400 is one of them
    assert q["exact_lengths"]["queries"] == 2
    assert 0 < q["exact_lengths"]["mrr@10"] <= 1
    assert q["exact_lengths"]["recall@50"] == 1.0
    assert out["query_time"]["queries"] == 2 and len(out["query_time"]["mean_ms_by_round"]) == 2
    # the index file is gone, and the disk was read at each stage
    assert not (root.parent / "indexes" / "toy_scale.idx").exists()
    assert set(out["disk"]) == {"start", "after_download", "after_save", "end"}
    assert "toy: 700 docs" in capsys.readouterr().out


def test_a_limited_run_stops_at_the_limit_and_keeps_its_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, results = tmp_path / "beir", tmp_path / "results"
    write_beir(root, "toy", corpus(700))
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(index_scale, "machine", lambda: {"cpu": "test"})
    idx = tmp_path / "idx"
    argv = ["index_scale", "toy", "--out", "toy_limit", "--data-root", str(root), "--limit", "120"]
    argv += ["--index-dir", str(idx), "--no-quality"]
    monkeypatch.setattr(sys, "argv", argv)
    index_scale.main()
    out = json.loads((results / "toy_limit.json").read_text())
    assert out["corpus"]["docs"] == out["index"]["docs"] == 120
    assert out["limit"] == 120
    assert "quality" not in out and "query_time" not in out
    assert (idx / "toy_limit.idx").stat().st_size == out["index"]["file_bytes"]


PREDICTION = json.loads(
    (
        Path(__file__).resolve().parents[1] / "results" / "packed_postings_prediction.json"
    ).read_text()
)
GIB = 2**30


def fake_run(postings: int, peak: int, seconds: float = 120.0) -> dict:
    run = {
        "index": {"postings": postings, "file_bytes": 9 * postings, "postings_per_doc": 40.0},
        "file_plan": {
            "postings_share": 0.85,
            "planned_over_current": 0.35,
            "other_share_of_planned": 0.45,
        },
        "packed_estimate": {"128": {"bits_per_posting": 12.5}},
        "build_summary": {
            "peak_rss_bytes": peak,
            "peak_rss_bytes_per_posting": peak / postings,
            "add_build_save_s": seconds,
        },
        "quality": {
            "exact_lengths": {"queries": 6980, "mrr@10_trec_ties": 0.1851, "recall@1000": 0.8540},
            "lucene_norms": {"queries": 6980, "mrr@10_trec_ties": 0.1859},
        },
    }
    return run


def test_every_claim_has_a_value_and_bounds() -> None:
    nq, ms = fake_run(110_000_000, 2 * GIB), fake_run(260_000_000, 5 * GIB, 300.0)
    values = claim_values(nq, ms)
    ids = [c["id"] for c in PREDICTION["claims"]]
    assert len(ids) == len(set(ids)) == 17
    assert set(values) == set(ids)
    for c in PREDICTION["claims"]:
        assert 0.5 <= c["p"] < 1
        assert ("reference" in c and "tolerance" in c) or "low" in c or "high" in c
        if "low" in c and "high" in c:
            assert c["low"] < c["high"]


def test_scoring_reads_bounds_tolerances_and_lists() -> None:
    assert claim_held({"low": 1, "high": 2}, 1) and claim_held({"low": 1, "high": 2}, 2)
    assert not claim_held({"low": 1, "high": 2}, 2.01)
    assert not claim_held({"low": 1, "high": 2}, 0.99)
    assert claim_held({"high": 2}, -5) and not claim_held({"high": 2}, 3)
    assert claim_held({"low": 0.4}, 0.4) and not claim_held({"low": 0.4}, 0.39)
    assert claim_held({"reference": 0.184, "tolerance": 0.003}, 0.1869)
    assert claim_held({"reference": 0.184, "tolerance": 0.003}, 0.1811)
    assert not claim_held({"reference": 0.184, "tolerance": 0.003}, 0.1871)
    assert claim_held({"low": 13, "high": 23}, [13, 23])
    assert not claim_held({"low": 13, "high": 23}, [13, 24])
    assert claim_held({"low": 1}, None) is None
    assert claim_held({"low": 1}, [2, None]) is None


def test_score_claims_on_made_up_runs() -> None:
    nq, ms = fake_run(110_000_000, 2 * GIB), fake_run(260_000_000, 5 * GIB, 300.0)
    scored = {c["id"]: c for c in score_claims(PREDICTION, nq, ms)}
    assert all(c["held"] for c in scored.values()), [k for k, c in scored.items() if not c["held"]]
    assert scored["peak_per_posting"]["value"] == [2 * GIB / 110e6, 5 * GIB / 260e6]
    assert scored["msmarco_file"]["value"] == 9 * 260_000_000
    # each miss is seen: a build that needs 9 GiB fits no claim about the peak
    big = {
        c["id"]: c["held"]
        for c in score_claims(PREDICTION, nq, fake_run(260_000_000, 9 * GIB, 300.0))
    }
    assert (big["msmarco_peak_fits"], big["msmarco_peak"], big["peak_per_posting"]) == (
        False,
        False,
        False,
    )
    assert big["nq_peak"] is True
    slow = {
        c["id"]: c["held"] for c in score_claims(PREDICTION, nq, fake_run(260_000_000, 5 * GIB))
    }
    assert slow["msmarco_build_s"] is False and slow["nq_build_s"] is True
    few = fake_run(90_000_000, 2 * GIB)
    assert {c["id"]: c["held"] for c in score_claims(PREDICTION, few, ms)}["nq_postings"] is False
    # an MRR over some other number of queries is reported, not scored
    other = fake_run(260_000_000, 5 * GIB, 300.0)
    other["quality"]["exact_lengths"]["queries"] = 7000
    unscored = {c["id"]: c for c in score_claims(PREDICTION, nq, other)}
    for cid in ("msmarco_mrr", "msmarco_mrr_lucene_norms", "msmarco_recall"):
        assert unscored[cid]["held"] is None and unscored[cid]["value"] is None
    off = fake_run(260_000_000, 5 * GIB, 300.0)
    off["quality"]["exact_lengths"]["mrr@10_trec_ties"] = 0.1875
    off["quality"]["lucene_norms"]["mrr@10_trec_ties"] = 0.1815
    missed = {c["id"]: c["held"] for c in score_claims(PREDICTION, nq, off)}
    assert (missed["msmarco_mrr"], missed["msmarco_mrr_lucene_norms"]) == (False, False)
    assert missed["msmarco_recall"] is True


def test_the_streaming_build_rule() -> None:
    nq, ms = fake_run(110_000_000, 2 * GIB), fake_run(260_000_000, 5 * GIB, 300.0)
    rule = streaming_build_needed(nq, ms)
    per = max(2 * GIB / 110e6, 5 * GIB / 260e6)
    assert rule["peak_bytes_per_posting"] == per
    assert rule["estimated_postings"] == 21_015_324 * 40.0
    assert rule["estimated_peak_gib"] == pytest.approx(21_015_324 * 40.0 * per / GIB)
    assert rule["streaming_build_first"] is True  # about 15.6 GiB
    light = streaming_build_needed(fake_run(110_000_000, GIB), fake_run(260_000_000, 2 * GIB))
    assert light["estimated_peak_gib"] < 12 and light["streaming_build_first"] is False
    assert streaming_build_needed(nq, ms, limit_gib=20.0)["streaming_build_first"] is False


def test_the_prediction_quotes_its_reference_and_its_rules() -> None:
    ref = PREDICTION["reference"]
    assert ref["default_k1_0.9_b_0.4"] == {"rr@10": 0.1840, "recall@1000": 0.8526}
    assert "castorini.github.io/pyserini/2cr/msmarco-v1-passage.html" in ref["source"]
    by_id = {c["id"]: c for c in PREDICTION["claims"]}
    assert by_id["msmarco_mrr"]["reference"] == ref["default_k1_0.9_b_0.4"]["rr@10"]
    assert by_id["msmarco_recall"]["reference"] == ref["default_k1_0.9_b_0.4"]["recall@1000"]
    assert len(PREDICTION["decision_rules"]) == 3
    assert "12 GiB" in PREDICTION["decision_rules"][0]
    assert len(PREDICTION["claims_for_version_3"]["claims"]) == 5
