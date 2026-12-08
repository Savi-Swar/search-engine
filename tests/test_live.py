import json
from pathlib import Path

import pytest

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
    assert back.store.segment_names() == ["seg-000005"]  # the old segments are gone
    live_docs = [x for x in DOCS if x[0] != "c"]
    expect = whole_index(live_docs).search("dog sun", 10)
    got = back.search("dog sun", 10)
    assert [d for d, _ in got] == [d for d, _ in expect]
    for (_, a), (_, b) in zip(got, expect, strict=True):
        assert abs(a - b) < 1e-5


@pytest.mark.file_backend_only
def test_merge_leaves_only_the_merged_segments_files(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    for d, t in DOCS:
        li.add(d, t)
        li.refresh()
    li.delete("c")
    li.merge()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "manifest.json",
        "seg-000005.idx",
        "seg-000005.jsonl",
    ]


def test_search_during_merge_sees_old_segments(tmp_path: Path):
    """The merged segment is built before it is published: a search issued
    while it is being written still sees every document."""
    seen: list[list[tuple[str, float]]] = []

    class Probe(LiveIndex):
        def _write_segment(self, docs):
            seen.append(self.search("alpha", 10))
            return super()._write_segment(docs)

    li = Probe.open(tmp_path)
    li.add("a", "alpha one")
    li.refresh()
    li.add("b", "alpha two")
    li.refresh()
    seen.clear()
    li.merge()
    assert [sorted(d for d, _ in hits) for hits in seen] == [["a", "b"]]
    assert sorted(d for d, _ in li.search("alpha", 10)) == ["a", "b"]
    assert len(li.segments) == 1


def test_reopen_ignores_segment_without_manifest_entry(tmp_path: Path):
    """A crash after a segment is saved but before the manifest names it leaves
    an orphan segment; reopening ignores it and the index stays consistent."""
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    li.refresh()
    orphan = li._write_segment({"x": "alpha orphan"})  # saved, never published
    assert orphan.name in li.store.segment_names()
    again = LiveIndex.open(tmp_path)
    assert [d for d, _ in again.search("alpha", 10)] == ["a"]
    assert not again.contains("x")
    again.add("b", "alpha two")
    again.refresh()
    assert sorted(d for d, _ in LiveIndex.open(tmp_path).search("alpha", 10)) == ["a", "b"]


@pytest.mark.file_backend_only
def test_an_unpublished_segment_is_a_file_the_manifest_does_not_name(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    li.refresh()
    orphan = li._write_segment({"x": "alpha orphan"})
    assert (tmp_path / f"{orphan.name}.idx").exists()
    assert orphan.name not in json.loads((tmp_path / "manifest.json").read_text())["segments"]


class FailingOnce:
    """A store that passes everything through, except that its first
    ``add_tombstone`` fails the way an unreachable store does."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.failed = False

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def add_tombstone(self, name: str, doc_id: str) -> None:
        if not self.failed:
            self.failed = True
            raise OSError("store unreachable")
        self.inner.add_tombstone(name, doc_id)


def test_a_delete_the_store_refused_changes_nothing_and_can_be_retried(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "the quick brown fox")
    li.add("z", "another fox")
    li.refresh()
    real = li.store
    li.store = FailingOnce(real)
    with pytest.raises(OSError, match="unreachable"):
        li.delete("a")
    # Memory is not ahead of the store: the document is still found, counted
    # and known, and a reopened index agrees.
    assert {d for d, _ in li.search("fox")} == {"a", "z"}
    assert li.num_docs == 2
    assert {d for d, _ in LiveIndex.open(tmp_path, store=real).search("fox")} == {"a", "z"}
    assert li.delete("a")  # the retry does the whole delete
    assert [d for d, _ in li.search("fox")] == ["z"] and li.num_docs == 1
    assert [d for d, _ in LiveIndex.open(tmp_path, store=real).search("fox")] == ["z"]
    assert not li.delete("a")


def test_a_store_that_is_passed_in_is_used_without_reading_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from search_engine.segment_store import DirectoryStore

    monkeypatch.setenv("SEARCH_STORE", "not a store")
    with pytest.raises(ValueError, match="SEARCH_STORE"):
        LiveIndex.open(tmp_path / "from-env")
    store = DirectoryStore(tmp_path / "given")
    li = LiveIndex.open(tmp_path / "given", store=store)
    assert li.store is store
    li.add("a", "the quick brown fox")
    li.refresh()
    assert [d for d, _ in LiveIndex.open(tmp_path / "given", store=store).search("fox")] == ["a"]
