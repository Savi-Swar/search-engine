"""bench/index_scale.py: the memory and disk readings, the packed-size
estimate against a count done in Python, MRR@10, and one whole run on a
small corpus written in BEIR's layout."""

from __future__ import annotations

import json
import re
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
    outcome,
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
VmSwap:\t     512 kB
Threads:\t4
"""


def test_parse_status_reads_resident_memory_in_bytes() -> None:
    assert parse_status(STATUS) == {
        "peak_rss_bytes": 20480 * 1024,
        "rss_bytes": 10240 * 1024,
        "anon_bytes": 8192 * 1024,
        "file_bytes": 2048 * 1024,
        "swap_bytes": 512 * 1024,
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


def run_scale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, extra: list[str]) -> dict:
    """One ``index_scale`` run over the 700-document toy corpus; its JSON."""
    root, results = tmp_path / "beir", tmp_path / "results"
    if not root.exists():
        write_beir(root, "toy", corpus(700))
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(index_scale, "machine", lambda: {"cpu": "test"})
    argv = ["index_scale", "toy", "--out", name, "--data-root", str(root)]
    argv += ["--index-dir", str(tmp_path / "idx"), "--depth", "50", "--rounds", "2", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    index_scale.main()
    return json.loads((results / f"{name}.json").read_text())


def test_a_run_in_parts_writes_the_file_one_build_would(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    one = run_scale(tmp_path, monkeypatch, "toy_one", [])
    idx = tmp_path / "idx"
    # the one-build index saved packed is what the parts must merge to
    whole = InvertedIndex.load(str(idx / "toy_one.idx"))
    whole.save(str(idx / "toy_one_v3.idx"), packed=True)
    del whole
    out = run_scale(
        tmp_path,
        monkeypatch,
        "toy_parts",
        ["--part-docs", "300", "--same-as", str(idx / "toy_one_v3.idx")],
    )
    assert out["phase"] == "done"
    assert [p["docs"] for p in out["parts"]] == [300, 300, 100]
    assert [p["part"] for p in out["parts"]] == [0, 1, 2]
    assert out["corpus"]["docs"] == 700 and out["corpus"]["text_chars"] == sum(
        len(t) for _, t in corpus(700)
    )
    same = out["same_as"]
    assert same["identical"] is True and same["sha256"] == same["other_sha256"]
    assert same["other_bytes"] == out["index"]["file_bytes"]
    assert (idx / "toy_parts.idx").read_bytes() == (idx / "toy_one_v3.idx").read_bytes()
    assert not (idx / "toy_parts.idx.parts").exists()
    ix = out["index"]
    for key in ("docs", "terms", "postings", "blocks", "total_len"):
        assert ix[key] == one["index"][key], key
    assert ix["is_packed"] is True and "packed_bytes" in ix["sections"]
    assert out["merge"] == {
        "parts": 3,
        "docs": 700,
        "terms": ix["terms"],
        "postings": ix["postings"],
        "blocks": ix["blocks"],
        "file_bytes": ix["file_bytes"],
        "longest_list": 700,  # "common" is in every document
    }
    assert set(out["phases"]) == {"parts", "merge", "load", "query_time"}
    assert out["phases"]["merge"]["samples"] >= 2
    b = out["build_summary"]
    assert b == index_scale.parts_summary(
        out["parts"], out["phases"]["merge"], ix["postings"], ix["file_bytes"]
    )
    assert b["parts"] == 3 and b["parts_bytes"] == sum(p["file_bytes"] for p in out["parts"])
    assert "packed_estimate" not in out and "file_plan" not in out
    # the loaded file answers as the one-build index does
    for norms in ("exact_lengths", "lucene_norms"):
        got, want = dict(out["quality"][norms]), dict(one["quality"][norms])
        assert got.pop("batch_seconds") >= 0 and want.pop("batch_seconds") >= 0
        assert got == want and got["queries"] == 2
    assert out["loaded"] == {"is_mapped": True, "heap_bytes": 0}
    assert set(out["disk"]) == {"start", "after_download", "after_parts", "after_merge", "end"}
    printed = capsys.readouterr().out
    assert "3 parts, same as one build: True" in printed and "part 2: 100 docs" in printed


def test_a_parts_file_size_is_its_file_not_the_resident_memory_of_that_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Linux ``memory()`` has a ``file_bytes`` of its own (RssFile). The
    first runner runs of the parts build recorded that as each part's file
    size (2026-12-14); a Mac has no such key, so the tests did not see it."""
    linux = {"rss_bytes": 40, "peak_rss_bytes": 50, "anon_bytes": 30, "file_bytes": 7}
    monkeypatch.setattr(index_scale, "memory", lambda: dict(linux))
    sizes: list[int] = []
    real = index_scale.write_parts

    def watched(docs, work, part_docs, *, limit=0, on_part=None):
        def seen(info: dict) -> None:
            sizes.append(Path(info["path"]).stat().st_size)
            on_part(info)

        return real(docs, work, part_docs, limit=limit, on_part=seen)

    monkeypatch.setattr(index_scale, "write_parts", watched)
    out = run_scale(tmp_path, monkeypatch, "toy_linux", ["--part-docs", "300", "--no-quality"])
    assert len(sizes) == 3 and min(sizes) > 1000
    assert [p["file_bytes"] for p in out["parts"]] == sizes
    assert out["build_summary"]["parts_bytes"] == sum(sizes)
    for p in out["parts"]:
        assert (p["rss_file_bytes"], p["anon_bytes"], p["peak_rss_bytes"]) == (7, 30, 50)


def test_a_run_in_parts_says_when_the_files_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other.idx"
    other.write_bytes(b"not the same file")
    out = run_scale(
        tmp_path,
        monkeypatch,
        "toy_diff",
        ["--part-docs", "250", "--limit", "600", "--no-quality", "--same-as", str(other)],
    )
    assert [p["docs"] for p in out["parts"]] == [250, 250, 100]
    assert out["index"]["docs"] == out["corpus"]["docs"] == 600
    assert out["same_as"]["identical"] is False
    assert out["same_as"]["other_bytes"] == len(b"not the same file")


def test_parts_summary_takes_the_larger_peak_and_sums_the_seconds() -> None:
    parts = [
        {"add_s": 1.0, "build_s": 0.5, "save_s": 0.25, "peak_rss_bytes": 900, "file_bytes": 40},
        {"add_s": 2.0, "build_s": 0.5, "save_s": 0.25, "peak_rss_bytes": 1200, "file_bytes": 60},
    ]
    merge = {"wall_s": 3.0, "peak_rss_bytes": 1000, "sampled_peak_anon_bytes": 700}
    s = index_scale.parts_summary(parts, merge, postings=100, file_bytes=80)
    assert s == {
        "add_build_save_s": 7.5,
        "parts": 2,
        "parts_s": 4.5,
        "merge_s": 3.0,
        "part_peak_rss_bytes": 1200,
        "merge_peak_rss_bytes": 1000,
        "merge_anon_peak_bytes": 700,
        "peak_rss_bytes": 1200,
        "peak_rss_bytes_per_posting": 12.0,
        "peak_over_file": 15.0,
        "parts_bytes": 100,
    }
    # the merge's peak wins when it is the larger; no sample (not Linux) reads as None
    s = index_scale.parts_summary(parts, {"wall_s": 1.0, "peak_rss_bytes": 5000}, 0, 0)
    assert (s["peak_rss_bytes"], s["merge_anon_peak_bytes"]) == (5000, None)
    assert (s["peak_rss_bytes_per_posting"], s["peak_over_file"]) == (0.0, 0.0)


def test_the_sampler_keeps_the_largest_of_each_reading() -> None:
    readings = iter(
        [
            {"rss_bytes": 10, "anon_bytes": 4, "file_bytes": 6, "peak_rss_bytes": 99},
            {"rss_bytes": 30, "anon_bytes": 5, "file_bytes": 25},
            {"rss_bytes": 20, "anon_bytes": 9, "file_bytes": 11},
        ]
    )
    # the machine reading (/proc/meminfo on Linux) is left out: its lows are tested below
    sampler = index_scale.Sampler(every=60.0, read=lambda: next(readings), read_machine=lambda: {})
    with sampler:
        sampler._take()  # the thread would not wake within the test
    assert sampler.summary() == {
        "samples": 3,
        "sampled_peak_rss_bytes": 30,
        "sampled_peak_anon_bytes": 9,
        "sampled_peak_file_bytes": 25,
    }
    # where /proc is absent the reading has only the process peak: nothing is claimed
    with index_scale.Sampler(
        every=60.0, read=lambda: {"peak_rss_bytes": 5}, read_machine=lambda: {}
    ) as empty:
        pass
    assert empty.summary() == {"samples": 2}


def test_the_sampler_samples_on_its_thread_while_the_block_runs() -> None:
    import threading

    seen = threading.Event()
    calls = []

    def read() -> dict[str, int]:
        calls.append(threading.current_thread() is threading.main_thread())
        if len(calls) >= 3:
            seen.set()
        return {"rss_bytes": len(calls)}

    with index_scale.Sampler(every=0.005, read=read) as sampler:
        assert seen.wait(5.0)
    assert sampler.samples == len(calls) >= 4
    assert calls[0] and calls[-1] and not all(calls)  # entry and exit here, the rest on the thread
    assert sampler.summary()["sampled_peak_rss_bytes"] == len(calls)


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


RESULTS = Path(__file__).resolve().parents[1] / "results"


def committed(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def test_the_committed_runs_are_whole_release_runs_of_the_predicted_commands() -> None:
    for name, dataset, docs in (
        ("index_scale_nq", "nq", 2_681_468),
        ("index_scale_msmarco", "msmarco", 8_841_823),
    ):
        run = committed(name)
        assert run["phase"] == "done" and run["dataset"] == dataset and run["limit"] is None
        assert run["machine"]["extension_build"] == "release"
        assert run["where"] == "GitHub Actions ubuntu-latest"
        assert run["argv"] == [dataset, "--out", name, "--drop-zip", "--drop-index"]
        assert PREDICTION["commands"][dataset].endswith(" ".join(run["argv"]))
        assert run["corpus"]["docs"] == run["index"]["docs"] == docs
        assert run["bm25"] == {"k1": 0.9, "b": 0.4}
        assert run["loaded"] == {"is_mapped": True, "heap_bytes": 0}
        # every phase's peak is its own (the high-water mark was reset), on Linux
        assert all(p["peak_is_phase"] for p in run["phases"].values())
        sections = run["index"]["sections"]
        assert run["index"]["file_bytes"] == 16 + sum(8 + -(-n // 8) * 8 for n in sections.values())
        assert sections["docs"] == sections["tfs"] == 4 * run["index"]["postings"]
        for size, est in run["packed_estimate"].items():
            assert est["block_size"] == int(size) and est["postings"] == run["index"]["postings"]
            assert sum(est["doc_width_hist"]) == sum(est["tf_width_hist"]) == est["postings"]
    assert committed("index_scale_msmarco")["quality"]["exact_lengths"]["queries"] == 6980
    assert committed("index_scale_msmarco")["quality"]["split"] == "dev"


def test_the_outcome_is_the_scorers_answer_on_the_committed_runs() -> None:
    out = committed("packed_postings_outcome")
    nq, ms = committed("index_scale_nq"), committed("index_scale_msmarco")
    fresh = outcome(PREDICTION, nq, ms)
    assert {k: out[k] for k in fresh} == json.loads(json.dumps(fresh))
    assert (out["held"], out["of"]) == (15, 17)
    assert out["missed"] == ["nq_other_share", "msmarco_build_s"] and out["not_scored"] == []
    assert out["streaming_build"]["streaming_build_first"] is True
    assert out["pack_other_sections_first"]["by_the_rule"] is False
    # the decisions say what the rules gave
    assert "comes before the 21M run" in out["decisions"]["streaming_build"]
    assert "are not packed before the larger runs" in out["decisions"]["pack_other_sections_first"]
    assert out["decisions"]["default_format"].startswith("Open")
    # the prediction was committed before either run started
    assert "3bf9d5e" in out["order_of_events"][0]
    for run in (nq, ms):
        assert run["generated_at"] > "2026-12-14T02:04:35"


def test_the_figures_in_the_outcomes_reading_come_from_the_runs() -> None:
    out = committed("packed_postings_outcome")
    nq, ms = committed("index_scale_nq"), committed("index_scale_msmarco")
    text = " ".join(out["reading"])
    gib, mb = 2**30, 1e6

    def each(fn, fmt: str) -> tuple[str, str]:
        return format(fn(nq), fmt), format(fn(ms), fmt)

    def packed(size: str, key: str):
        return lambda r: r["packed_estimate"][size][key]

    def peak(phase: str):
        return lambda r: r["phases"][phase]["peak_rss_bytes"] / gib

    docs = each(lambda r: r["index"]["docs"], ",")
    posts = each(lambda r: r["index"]["postings"], ",")
    per = each(lambda r: r["index"]["postings_per_doc"], ".1f")
    size = each(lambda r: r["index"]["file_bytes"] / mb, ",.1f")
    share = each(lambda r: r["file_plan"]["postings_share"] * 100, ".1f")
    bits = each(packed("128", "bits_per_posting"), ".2f")
    dbits = each(packed("128", "doc_bits_per_posting"), ".2f")
    tbits = each(packed("128", "tf_bits_per_posting"), ".2f")
    b64 = each(packed("64", "bits_per_posting"), ".2f")
    b256 = each(packed("256", "bits_per_posting"), ".2f")
    planned = each(lambda r: r["file_plan"]["planned_bytes"] / mb, ",.1f")
    ratio = each(lambda r: r["file_plan"]["planned_over_current"], ".3f")
    other = each(lambda r: r["file_plan"]["other_share_of_planned"] * 100, ".1f")
    top = each(lambda r: r["build_summary"]["peak_rss_bytes"] / gib, ".2f")
    perp = each(lambda r: r["build_summary"]["peak_rss_bytes_per_posting"], ".1f")
    over = each(lambda r: r["build_summary"]["peak_over_file"], ".1f")
    added = each(peak("add"), ".2f")
    step = each(lambda r: peak("build")(r) - peak("add")(r), ".2f")
    arrays = each(
        lambda r: (r["index"]["sections"]["docs"] + r["index"]["sections"]["tfs"]) / gib, ".2f"
    )
    secs = each(lambda r: r["build_summary"]["add_build_save_s"], ".1f")
    q, ref = ms["quality"], PREDICTION["reference"]["default_k1_0.9_b_0.4"]
    exact, lucene = q["exact_lengths"], q["lucene_norms"]
    start = {r["disk"]["start"]["paths"]["/"]["free_bytes"] / 1e9 for r in (nq, ms)}
    low = min(
        p["free_bytes"] for r in (nq, ms) for d in r["disk"].values() for p in d["paths"].values()
    )
    rule = out["streaming_build"]
    assert over[0] == over[1] and len({f"{x:.1f}" for x in start}) == 1
    expected = [
        f"NQ's {docs[0]} passages are {posts[0]} postings ({per[0]} a passage) "
        f"in a {size[0]} MB file; MS MARCO's {docs[1]} are {posts[1]} ({per[1]} a passage) "
        f"in {size[1]} MB. The raw doc ids and frequencies are {share[0]}% and {share[1]}% "
        "of the two files.",
        f"bit-packed in blocks of {nq['packed_estimate']['128']['block_size']}, the postings take "
        f"{bits[0]} bits each on NQ and {bits[1]} on MS MARCO against 64 raw: "
        f"{dbits[0]} and {dbits[1]} bits of doc-id gaps, {tbits[0]} and {tbits[1]} of frequencies",
        f"Blocks of 64 take {b64[0]} and {b64[1]} bits, "
        f"blocks of 256 take {b256[0]} and {b256[1]}.",
        f"the files would be {planned[0]} MB and {planned[1]} MB, "
        f"{ratio[0]} and {ratio[1]} of what they are.",
        f"is then {other[0]}% of NQ's file and {other[1]}% of MS MARCO's.",
        f"was {top[0]} GiB on NQ and {top[1]} GiB on MS MARCO, {perp[0]} and {perp[1]} bytes "
        f"a posting, {over[0]} times the finished file in both.",
        f"({added[0]} and {added[1]} GiB when the last one was in) and the peak came in build()",
        f"the step from add to peak is {step[0]} and {step[1]} GiB, "
        f"the size of those arrays ({arrays[0]} and {arrays[1]} GiB).",
        f"Add, build and save took {secs[0]} s on NQ and {secs[1]} s on MS MARCO",
        f"BM25 at k1 = {ms['bm25']['k1']}, b = {ms['bm25']['b']} on the {exact['queries']:,} "
        f"MS MARCO dev queries: MRR@10 {exact['mrr@10_trec_ties']:.4f} with exact lengths and "
        f"{lucene['mrr@10_trec_ties']:.4f} with Lucene's one-byte norms against Pyserini's "
        f"published {ref['rr@10']:.4f}, and recall@1000 {exact['recall@1000']:.4f} against "
        f"{ref['recall@1000']:.4f}. In our own tie order MRR@10 is {exact['mrr@10']:.4f}.",
        f"was {start.pop():.1f} GB at the start of both runs, on one filesystem "
        f"(/ and /mnt are the same device), and never fell below {low / 1e9:.1f} GB.",
        "neither disk nor the 16 GB runner's memory stops a build",
        f"the estimate for the {rule['passages']:,} Wikipedia passages is what does: "
        f"{rule['estimated_postings'] / 1e6:.1f}M postings at "
        f"{rule['peak_bytes_per_posting']:.1f} bytes each is {rule['estimated_peak_gib']:.1f} GiB.",
    ]
    spans = []
    for fragment in expected:
        assert text.count(fragment) == 1, fragment
        at = text.index(fragment)
        spans.append((at, at + len(fragment)))
    # what the sentences say beyond their numbers
    for r in (nq, ms):
        assert peak("build")(r) > peak("save")(r) > peak("add")(r)
        assert (
            r["packed_estimate"]["128"]["width_bytes"] == 2 * r["packed_estimate"]["128"]["blocks"]
        )
        for d in r["disk"].values():
            assert d["paths"]["/"]["device"] == d["paths"]["/mnt"]["device"]
    assert nq["machine"]["cpu"] != ms["machine"]["cpu"]
    # every number in digits in the reading lies inside one of the fragments above
    loose = [
        text[max(0, m.start() - 30) : m.end() + 10]
        for m in re.finditer(r"(?<![A-Za-z@])\d[\d,]*(?:\.\d+)?", text)
        if not any(a <= m.start() and m.end() <= b for a, b in spans)
    ]
    assert loose == []


def test_the_figures_in_the_outcomes_decisions_come_from_the_scored_rules() -> None:
    """The decisions are prose, but their numbers are the ones that decide
    each rule: built here from the outcome's computed keys, which another
    test recomputes from the run files."""
    out = committed("packed_postings_outcome")
    rule, other = out["streaming_build"], out["pack_other_sections_first"]
    millions = round(rule["passages"] / 1e6)
    expected = {
        "streaming_build": [
            f"an estimated peak above {rule['limit_gib']:.0f} GiB",
            f"before the {millions}M run",
        ],
        # "version 3" is the format's name, not a measurement
        "default_format": ["needs version 3 and its A/B"],
        "pack_other_sections_first": [
            f"NQ's share, {other['nq_other_share_of_planned']:.3f}, "
            f"is below {other['threshold']:.2f}",
            f"MS MARCO's share is {other['msmarco_other_share_of_planned']:.3f}",
        ],
    }
    assert set(out["decisions"]) == set(expected)
    for key, fragments in expected.items():
        text = out["decisions"][key]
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
    # the words follow the rules' answers
    assert rule["streaming_build_first"] is True
    assert rule["estimated_peak_gib"] > rule["limit_gib"]
    assert "a bounded-memory builder comes before" in out["decisions"]["streaming_build"]
    assert other["by_the_rule"] is False
    assert other["nq_other_share_of_planned"] < other["threshold"]
    assert "are not packed before the larger runs" in out["decisions"]["pack_other_sections_first"]
    assert other["msmarco_other_share_of_planned"] >= other["threshold"]
    assert "Open" in out["decisions"]["default_format"]


def test_readme_tables_read_each_corpus_from_its_own_run() -> None:
    from search_engine import readme

    up = readme.up  # costs are rounded up, quality down (README rounding rule)
    rows = readme.index_scale().splitlines()[2:]
    assert [r.split("|")[1].strip() for r in rows] == ["NQ", "MS MARCO passage"]
    for row, name in zip(rows, ("index_scale_nq", "index_scale_msmarco"), strict=True):
        run = committed(name)
        assert f"| {run['index']['docs']:,} |" in row
        assert f"{run['index']['postings']:,}" in row
        assert f"| {up(run['build_summary']['add_build_save_s'], '.1f')} |" in row
        assert run["machine"]["cpu"] in row
        p = run["packed_estimate"]["128"]
        assert f"= {up(p['bits_per_posting'], '.2f')} |" in row
    quality = readme.index_scale_quality()
    assert "| Pyserini, published | 0.1840 | 0.8526 |" in quality
    claims = readme.packed_postings_claims().splitlines()[2:]
    assert len(claims) == 17
    assert sum(r.endswith("| yes |") for r in claims) == 15
    assert sum(r.endswith("| **no** |") for r in claims) == 2
    assert readme.scale_value("nq_peak", 2**31) == "2.00 GiB"
    assert readme.scale_value("peak_per_posting", [20.0, 21.5]) == "20.00 and 21.50"
    assert readme.scale_value("msmarco_file", 2.5e9) == "2.50 GB"
    assert readme.scale_value("nq_postings", 118_640_084) == "118.6M"
    assert readme.scale_value("msmarco_mrr", None) == "not scored"
    assert readme.scale_value("msmarco_build_s", 155.21) == "155.3 s"  # a cost: up
    assert readme.scale_value("msmarco_mrr", 0.18419) == "0.1841"  # quality: down
    assert readme.scale_value("nq_peak", 2.001 * 2**30) == "2.01 GiB"
    assert readme.scale_value("nq_plan", 0.31234) == "0.312"


def test_meminfo_and_the_sampler_keep_the_lows() -> None:
    from search_engine.bench.index_scale import Sampler, parse_meminfo

    text = "MemTotal: 100 kB\nMemAvailable:   40 kB\nSwapFree: 7 kB\nSwapTotal: 9 kB\n"
    assert parse_meminfo(text) == {"mem_available_bytes": 40 * 1024, "swap_free_bytes": 7 * 1024}
    seen = iter(
        [
            {"mem_available_bytes": 5, "swap_free_bytes": 9},
            {"mem_available_bytes": 3, "swap_free_bytes": 10},
        ]
    )
    s = Sampler(read=lambda: {"anon_bytes": 1, "swap_bytes": 4}, read_machine=lambda: next(seen))
    s._take()
    s._take()
    out = s.summary()
    assert out["sampled_low_mem_available_bytes"] == 3
    assert out["sampled_low_swap_free_bytes"] == 9
    assert out["sampled_peak_swap_bytes"] == 4
