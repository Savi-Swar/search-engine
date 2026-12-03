from pathlib import Path

from search_engine import InvertedIndex
from search_engine.live import LiveIndex

DOCS = [
    ("a", "the quick brown fox"),
    ("b", "the quick quick dog"),
    ("c", "a lazy dog sleeps all day long under the sun"),
    ("d", "fox and dog play in the sun"),
    ("e", "a fox is not a dog"),
]


def whole_index(docs) -> InvertedIndex:
    ix = InvertedIndex()
    for d, t in docs:
        ix.add(d, t)
    ix.build()
    return ix


def test_segments_score_like_one_index(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    for d, t in DOCS[:2]:
        li.add(d, t)
    li.refresh()
    for d, t in DOCS[2:]:
        li.add(d, t)
    li.refresh()
    assert len(li.segments) == 2 and li.num_docs == 5
    expect = whole_index(DOCS).search("quick dog sun", 10)
    got = li.search("quick dog sun", 10)
    assert [d for d, _ in got] == [d for d, _ in expect]
    for (_, a), (_, b) in zip(got, expect, strict=True):
        assert abs(a - b) < 1e-5


def test_add_is_visible_after_refresh_and_delete_is_immediate(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "the quick brown fox")
    assert li.search("fox") == []  # pending, not yet visible
    li.refresh()
    assert [d for d, _ in li.search("fox")] == ["a"]
    li.add("z", "another fox")
    li.refresh()
    assert {d for d, _ in li.search("fox")} == {"a", "z"}
    assert li.delete("a")
    assert [d for d, _ in li.search("fox")] == ["z"]
    assert not li.delete("a")
    # re-adding an id replaces the old document
    li.add("z", "now a dog")
    li.refresh()
    assert li.search("fox") == [] and [d for d, _ in li.search("dog")] == ["z"]
    assert li.num_docs == 1


def test_reopen_and_merge_keep_documents_and_tombstones(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    for d, t in DOCS:
        li.add(d, t)
        li.refresh()  # one segment per document
    li.delete("c")
    assert len(li.segments) == 5

    back = LiveIndex.open(tmp_path)
    assert back.num_docs == 4 and not back.contains("c") and back.contains("d")
    assert "c" not in [d for d, _ in back.search("dog", 10)]

    back.merge()
    assert len(back.segments) == 1 and back.num_docs == 4
    assert sorted(p.name for p in tmp_path.glob("seg-*")) == [
        "seg-000005.idx",
        "seg-000005.jsonl",
    ]
    live_docs = [x for x in DOCS if x[0] != "c"]
    expect = whole_index(live_docs).search("dog sun", 10)
    got = back.search("dog sun", 10)
    assert [d for d, _ in got] == [d for d, _ in expect]
    for (_, a), (_, b) in zip(got, expect, strict=True):
        assert abs(a - b) < 1e-5
