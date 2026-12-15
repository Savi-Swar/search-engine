"""bench/marco_v2_scale: the MS MARCO v2 prefix run, on a made-up tar."""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from search_engine.bench import marco_v2_scale
from search_engine.bench.marco_v2_scale import fetch_member, means, members, per_query

FILES = 3
PER_FILE = 40


def pid(f: int, i: int) -> str:
    return f"msmarco_passage_{f:02d}_{1000 + 37 * i}"


def make_tar(path: Path) -> None:
    """Three gzipped JSON-lines members after a directory entry, as in the real tar."""
    with tarfile.open(path, "w") as tar:
        d = tarfile.TarInfo("msmarco_v2_passage")
        d.type = tarfile.DIRTYPE
        tar.addfile(d)
        for f in range(FILES):
            lines = []
            for i in range(PER_FILE):
                text = f"passage file{f} line{i} words about topic{i % 5}"
                if (f, i) == (0, 7):
                    text += " the zebra quokka festival"
                if (f, i) == (1, 3):
                    text += " the zebra quokka parade"
                if (f, i) in ((0, 20), (0, 21)):
                    text += " wombat twin"  # equal length, equal score
                rec = {"pid": pid(f, i), "passage": text, "spans": "", "docid": "d"}
                lines.append(json.dumps(rec))
            data = gzip.compress(("\n".join(lines) + "\n").encode())
            info = tarfile.TarInfo(f"msmarco_v2_passage/msmarco_passage_{f:02d}.gz")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def write_queries(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    # dev: q1 is judged in file 0 (kept), q2 only in file 2 (past the limit),
    # q3 has a judged passage in and one out, q4 is judged 0 only
    (d / "passv2_dev_queries.tsv").write_text(
        "1\tzebra quokka festival\n2\tfile2 line5\n3\tzebra quokka parade\n4\ttopic1\n"
    )
    (d / "passv2_dev_qrels.tsv").write_text(
        f"1 0 {pid(0, 7)} 1\n2 0 {pid(2, 5)} 1\n3 0 {pid(1, 3)} 1\n"
        f"3 0 {pid(2, 9)} 1\n4 0 {pid(0, 1)} 0\n"
    )
    # q10's two passages tie; trec_eval puts the higher id (0, 21) first
    (d / "passv2_dev2_queries.tsv").write_text("9\tline11 file1\n10\twombat twin\n")
    (d / "passv2_dev2_qrels.tsv").write_text(f"9 0 {pid(1, 11)} 1\n10 0 {pid(0, 20)} 1\n")


def test_members_and_fetch_read_the_headers(tmp_path: Path) -> None:
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    table = members(tar)
    assert [m["name"] for m in table] == [f"msmarco_passage_{f:02d}.gz" for f in range(FILES)]
    with tarfile.open(tar) as t:
        for m in table:
            want = t.extractfile(f"msmarco_v2_passage/{m['name']}").read()  # type: ignore[union-attr]
            got = fetch_member(tar, m, tmp_path / "d" / m["name"]).read_bytes()
            assert got == want


def test_per_query_matches_trec_eval_definitions() -> None:
    hits = [f"p{i}" for i in range(1, 1001)]
    r = per_query(hits, {"p3", "p150", "nowhere"})
    assert r == {
        "rr100": pytest.approx(1 / 3),
        "r100": pytest.approx(1 / 3),
        "r1000": pytest.approx(2 / 3),
    }
    assert per_query(hits, {"p101"})["rr100"] == 0.0
    assert means(
        [{"rr100": 1.0, "r100": 0.5, "r1000": 1.0}, {"rr100": 0.0, "r100": 0.5, "r1000": 0.0}]
    ) == {
        "rr100": 0.5,
        "r100": 0.5,
        "r1000": 0.5,
    }


def test_run_indexes_the_prefix_and_scores_what_is_judged_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    write_queries(tmp_path / "q")
    results = tmp_path / "results"
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr("search_engine.bench.evaluator_ab.RESULTS_DIR", results)
    monkeypatch.setenv("OUT", str(tmp_path / "kept"))
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.setattr(marco_v2_scale, "machine", lambda: {"cpu": "test"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["marco_v2_scale"])
    limit = PER_FILE + 15  # all of file 00 and the first 15 lines of file 01
    args = marco_v2_scale.argparse.Namespace(
        out="marco_test",
        data_root=tmp_path / "data",
        index_dir=tmp_path / "ix",
        tar=tar,
        queries_dir=tmp_path / "q",
        limit=limit,
        prefetch=1,
        fetch_threads=2,
        part_docs=20,
        k1=0.9,
        b=0.4,
        max_queries=0,
        time_queries=5,
        time_k=[10],
        rounds=1,
        drop_index=True,
        drop_corpus=True,
        arms=True,
        keep_hits=3,
        hit_margin=0.01,
    )
    out = marco_v2_scale.run(args)
    assert out["index"]["docs"] == limit
    c = out["corpus"]
    assert c["prefetched"] == ["msmarco_passage_00.gz"]
    assert [x["name"] for x in c["fetched_during_build"]] == ["msmarco_passage_01.gz"]
    assert c["passages_by_file"] == {"msmarco_passage_00.gz": PER_FILE, "msmarco_passage_01.gz": 15}
    assert c["last_pid"] == pid(1, 14)
    assert not (tmp_path / "data" / "msmarco_passage_02.gz").exists()
    dev = out["retrieval"]["dev"]
    # q1 and q3 are kept; q2's passage is past the limit; q4's judgment is 0
    assert (dev["queries"], dev["judged_queries"], dev["kept"]) == (4, 3, 2)
    assert (dev["judged_passages"], dev["judged_passages_in_index"]) == (4, 2)
    assert dev["rr100"] == pytest.approx(1.0)
    assert dev["r1000"] == pytest.approx(1.0)
    dev2 = out["retrieval"]["dev2"]
    assert dev2["kept"] == 2 and dev2["r100"] == pytest.approx(1.0)
    assert dev2["rr100"] == pytest.approx((1.0 + 0.5) / 2)
    assert dev["queries_reordered_by_ties"] == 0
    # the arms: the exact lengths in trec_eval's order are the retrieval above;
    # query 10's judged passage ties with a passage of a higher id, so trec_eval's
    # order puts it second and Anserini's (lowest id first) puts it first
    arms = out["arms"]
    assert set(arms) == {"exact_trec", "exact_anserini", "lucene_trec", "lucene_anserini"}
    for name in ("dev", "dev2"):
        for k in ("kept", "rr100", "r100", "r1000"):
            assert arms["exact_trec"][name][k] == out["retrieval"][name][k], (name, k)
    assert arms["exact_anserini"]["dev2"]["rr100"] == pytest.approx(1.0)
    assert arms["lucene_trec"]["dev2"]["rr100"] == pytest.approx(0.75)
    assert arms["lucene_anserini"]["dev2"]["rr100"] == pytest.approx(1.0)
    assert "search_dev2_lucene_norms" in out["phases"]
    assert out["phase"] == "done"
    # --drop-index removes the merged file, and the part files are gone after the merge
    assert not (tmp_path / "ix" / "marco_test.idx").exists()
    assert list((tmp_path / "ix").iterdir()) == []
    # --drop-corpus removes the fetched files
    assert not (tmp_path / "data").exists()
    assert tar.exists()
    assert out["query_time"]["k10"]["queries"] == 2
    saved = json.loads((tmp_path / "results" / "marco_test.json").read_text())
    assert saved["phase"] == "done"
    assert (tmp_path / "kept" / "marco_test_raw.json.gz").exists()
    with gzip.open(tmp_path / "kept" / "marco_test_raw.json.gz") as f:
        raw = json.loads(f.read())
    assert set(raw["arms"]) == set(arms)
    hits = raw["hits"]["exact"]["dev2"]
    assert hits["qid"] == ["9", "10"]
    at = hits["qid"].index("10")
    full = [raw["hits"]["pid_prefix"] + p for p in hits["pid"][at][:2]]
    assert full == sorted(full) == [pid(0, 20), pid(0, 21)]
    assert hits["score"][at][0] == hits["score"][at][1]


def test_iter_passages_stops_at_the_limit(tmp_path: Path) -> None:
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    paths = [fetch_member(tar, m, tmp_path / "d" / m["name"]) for m in members(tar)]
    counts: dict[str, int] = {}
    got = list(marco_v2_scale.iter_passages(iter(paths), PER_FILE + 3, counts))
    assert len(got) == PER_FILE + 3 and got[-1][0] == pid(1, 2)
    assert counts == {"msmarco_passage_00.gz": PER_FILE, "msmarco_passage_01.gz": 3}
    everything: dict[str, int] = {}
    assert len(list(marco_v2_scale.iter_passages(iter(paths), 0, everything))) == FILES * PER_FILE
