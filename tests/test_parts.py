"""search_engine.parts: an index built as parts and merged is the index built
in one go, byte for byte."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_index_scale import corpus

from search_engine import InvertedIndex
from search_engine.parts import build_in_parts, write_parts


def whole(docs: list[tuple[str, str]]) -> bytes:
    ix = InvertedIndex()
    for doc_id, text in docs:
        ix.add(doc_id, text)
    ix.build()
    return ix.to_bytes(packed=True)


def pairs(n: int) -> list[tuple[str, str]]:
    return corpus(n)


@pytest.mark.parametrize("part_docs", [1, 7, 128, 300, 301, 1000])
def test_parts_merge_to_the_bytes_of_one_build(tmp_path: Path, part_docs: int) -> None:
    docs = pairs(300)
    out = tmp_path / "merged.idx"
    seen: list[dict] = []
    stats = build_in_parts(iter(docs), out, part_docs, on_part=seen.append)
    assert out.read_bytes() == whole(docs)
    expected_parts = -(-len(docs) // part_docs)
    assert stats["part_files"] == stats["parts"] == len(seen) == expected_parts
    assert [p["part"] for p in seen] == list(range(expected_parts))
    assert sum(p["docs"] for p in seen) == stats["docs"] == len(docs)
    assert all(p["docs"] == part_docs for p in seen[:-1]) and 0 < seen[-1]["docs"] <= part_docs
    assert stats["file_bytes"] == out.stat().st_size
    one = InvertedIndex.load(str(out))
    assert (one.num_docs, one.num_postings, one.is_packed) == (len(docs), stats["postings"], True)
    # the parts are gone, and nothing else is left beside the output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["merged.idx"]


def test_an_empty_stream_and_a_limit(tmp_path: Path) -> None:
    out = tmp_path / "empty.idx"
    stats = build_in_parts(iter([]), out, 10)
    assert (stats["docs"], stats["part_files"]) == (0, 1)
    assert out.read_bytes() == whole([])
    docs = pairs(100)
    out = tmp_path / "limited.idx"
    stats = build_in_parts(iter(docs), out, 30, limit=65)
    assert (stats["docs"], stats["part_files"]) == (65, 3)
    assert out.read_bytes() == whole(docs[:65])
    # a limit on a part boundary does not add an empty part
    stats = build_in_parts(iter(docs), out, 30, limit=60)
    assert (stats["docs"], stats["part_files"]) == (60, 2)


def test_parts_can_be_kept_and_a_used_work_dir_is_refused(tmp_path: Path) -> None:
    docs = pairs(50)
    out, work = tmp_path / "m.idx", tmp_path / "work"
    build_in_parts(iter(docs), out, 20, work_dir=work, keep_parts=True)
    kept = sorted(p.name for p in work.iterdir())
    assert kept == ["part00000.idx", "part00001.idx", "part00002.idx"]
    # each kept part is a loadable packed index of its own documents
    loaded = [InvertedIndex.load(str(work / name)) for name in kept]
    assert [p.num_docs for p in loaded] == [20, 20, 10]
    assert all(p.is_packed for p in loaded)
    del loaded
    before = out.read_bytes()
    with pytest.raises(ValueError, match="not empty"):
        build_in_parts(iter(docs), out, 20, work_dir=work)
    # the refusal touched neither the kept parts nor the output
    assert sorted(p.name for p in work.iterdir()) == kept and out.read_bytes() == before
    with pytest.raises(ValueError, match="positive"):
        write_parts(iter(docs), tmp_path / "w2", 0)


def test_a_failed_merge_still_removes_the_parts(tmp_path: Path) -> None:
    docs = pairs(40)
    out = tmp_path / "taken"
    (out / "inside").mkdir(parents=True)  # the final rename onto a directory fails
    with pytest.raises(ValueError):
        build_in_parts(iter(docs), out, 15)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["taken"]


def test_merge_files_reports_what_it_wrote_and_rejects_bad_input(tmp_path: Path) -> None:
    docs = pairs(260)
    paths = write_parts(iter(docs), tmp_path / "w", 100)
    out = tmp_path / "m.idx"
    stats = InvertedIndex.merge_files([str(p) for p in paths], str(out))
    one = InvertedIndex.load(str(out))
    assert stats == {
        "parts": 3,
        "docs": 260,
        "terms": one.num_terms,
        "postings": one.num_postings,
        "blocks": one.num_blocks,
        "file_bytes": out.stat().st_size,
        "longest_list": stats["longest_list"],
    }
    assert 0 < stats["longest_list"] <= 260
    with pytest.raises(ValueError):
        InvertedIndex.merge_files([], str(out))
    with pytest.raises(ValueError):
        InvertedIndex.merge_files([str(tmp_path / "absent.idx")], str(out))
