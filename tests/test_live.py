import json
import threading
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

    li.close()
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
        "LOCK",
        "manifest.json",
        "seg-000005.idx",
        "seg-000005.jsonl",
    ]


def test_search_during_merge_sees_old_segments(tmp_path: Path):
    """The merged segment is built before it is published: a search issued
    while it is being written still sees every document."""
    seen: list[list[tuple[str, float]]] = []

    class Probe(LiveIndex):
        def _write_segment(self, docs, name=None):
            seen.append(self.search("alpha", 10))
            return super()._write_segment(docs, name)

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
    li.close()
    again = LiveIndex.open(tmp_path)
    assert [d for d, _ in again.search("alpha", 10)] == ["a"]
    assert not again.contains("x")
    again.add("b", "alpha two")
    again.refresh()
    again.close()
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
    # and known, and the store has no tombstone for it.
    assert {d for d, _ in li.search("fox")} == {"a", "z"}
    assert li.num_docs == 2
    assert "a" not in real.tombstones(li._where["a"])
    assert li.delete("a")  # the retry does the whole delete
    assert [d for d, _ in li.search("fox")] == ["z"] and li.num_docs == 1
    assert not li.delete("a")
    li.close()
    assert [d for d, _ in LiveIndex.open(tmp_path, store=real).search("fox")] == ["z"]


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
    li.close()
    assert [d for d, _ in LiveIndex.open(tmp_path / "given", store=store).search("fox")] == ["a"]


class HeldWrite:
    """A store that passes everything through, except that its first
    ``write_segment`` waits until the test releases it: a refresh or merge
    that is half done, with another thread free to write meanwhile."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.entered = threading.Event()
        self.release = threading.Event()
        self.held = False

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def write_segment(self, name, index, docs) -> None:
        if not self.held:
            self.held = True
            self.entered.set()
            assert self.release.wait(10), "the test never released the write"
        self.inner.write_segment(name, index, docs)


def while_held(li: LiveIndex, first, second, held: bool = True) -> None:
    """Run ``first`` until its segment write is held, then ``second`` in
    another thread; give ``second`` time to finish if nothing stops it, then
    let ``first`` complete. ``held``: whether the write lock must hold
    ``second`` back (a refresh holds it while writing; a merge's build
    does not)."""
    real = li.store
    gate = HeldWrite(real)
    li.store = gate
    errors: list[BaseException] = []

    def run(f):
        try:
            f()
        except BaseException as e:  # reported below
            errors.append(e)

    t1 = threading.Thread(target=run, args=(first,))
    t1.start()
    assert gate.entered.wait(10)
    t2 = threading.Thread(target=run, args=(second,))
    t2.start()
    if held:
        t2.join(0.3)  # without a write lock it is done by now
        # Every caller's second writer starts with an add or a delete, which the
        # lock must hold until the first write is published.
        assert t2.is_alive(), "the second writer was not held by the write lock"
    else:
        t2.join(10)
        assert not t2.is_alive(), "the second writer waited for the merge's build"
    gate.release.set()
    t1.join(10)
    t2.join(10)
    li.store = real
    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []


def test_an_add_during_a_refresh_is_not_lost(tmp_path: Path):
    """POST /index runs on the server's thread pool, so an add can arrive
    while a refresh (the crawler's, or another request's) is writing its
    segment. The add must land in the next refresh, not in the segment being
    written, whose index was built without it."""
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    while_held(li, li.refresh, lambda: li.add("b", "alpha two"))
    li.refresh()
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b"]
    assert li.num_docs == 2
    li.close()
    assert sorted(d for d, _ in LiveIndex.open(tmp_path).search("alpha")) == ["a", "b"]


def test_a_refresh_during_a_merge_is_not_dropped(tmp_path: Path):
    """The crawler merges its segments now and then; a segment another writer
    publishes meanwhile must survive the merge's publish. The merge builds
    outside the write lock, so the add and refresh do not wait for it."""
    li = LiveIndex.open(tmp_path)
    for d in ("a", "b"):
        li.add(d, f"alpha {d}")
        li.refresh()

    def add_and_refresh() -> None:
        li.add("c", "alpha c")
        li.refresh()

    while_held(li, li.merge, add_and_refresh, held=False)
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b", "c"]
    assert li.num_docs == 3
    # merge() returns with everything in one segment: it went round again
    assert len(li.segments) == 1 and li.merges == 2
    li.close()
    assert sorted(d for d, _ in LiveIndex.open(tmp_path).search("alpha")) == ["a", "b", "c"]


def test_a_delete_during_a_refresh_is_not_undone(tmp_path: Path):
    """A delete of a document that is being refreshed must not leave it
    searchable once the refresh publishes it."""
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    li.add("b", "alpha two")
    while_held(li, li.refresh, lambda: li.delete("a"))
    assert [d for d, _ in li.search("alpha")] == ["b"]
    assert li.num_docs == 1
    li.close()
    assert [d for d, _ in LiveIndex.open(tmp_path).search("alpha")] == ["b"]


def searching_meanwhile(search, stop: threading.Event, errors: list[BaseException]):
    """A thread that runs ``search`` until ``stop`` is set."""

    def loop() -> None:
        try:
            while not stop.is_set():
                search()
        except BaseException as e:  # reported by the caller
            errors.append(e)

    t = threading.Thread(target=loop)
    t.start()
    return t


def corpus(n: int) -> list[tuple[str, str]]:
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta"]
    return [
        (f"d{i}", " ".join(words[(i * j) % len(words)] for j in range(1, 30))) for i in range(n)
    ]


def test_deletes_while_another_thread_searches_the_same_index():
    """A search releases the GIL while it runs, so a delete (a DELETE request
    on the server's thread pool) can arrive in the middle of one on the same
    index. The delete must apply, not fail because a search is reading."""
    ix = InvertedIndex()
    for d, t in corpus(20_000):
        ix.add(d, t)
    ix.build()
    stop, errors = threading.Event(), []
    t = searching_meanwhile(lambda: ix.search("alpha beta gamma delta omega", 10), stop, errors)
    try:
        victims = [f"d{i}" for i in range(0, 20_000, 50)]
        for d in victims:
            assert ix.delete(d)
    finally:
        stop.set()
        t.join(10)
    assert errors == []
    assert ix.num_deleted == len(victims)
    assert all(ix.is_deleted(d) for d in victims)
    assert not {d for d, _ in ix.search("alpha", 20_000)} & set(victims)


def test_a_delete_during_a_search_stays_deleted_through_merge_and_reopen(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    for d, t in corpus(20_000):
        li.add(d, t)
    li.add("victim", "zebra stripes")
    li.refresh()
    stop, errors = threading.Event(), []
    t = searching_meanwhile(lambda: li.search("alpha beta gamma delta omega"), stop, errors)
    try:
        for _ in range(50):  # many tries, so one lands inside a search
            li.add("victim", "zebra stripes")
            li.refresh()
            assert li.delete("victim")
    finally:
        stop.set()
        t.join(10)
    assert errors == []
    assert li.search("zebra") == []
    li.merge()
    assert li.search("zebra") == []
    li.close()
    assert LiveIndex.open(tmp_path).search("zebra") == []


class DeleteFailsOnce:
    """An index that passes everything through, except that its first
    ``delete`` fails, after the store has already written the tombstone."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.failed = False

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def delete(self, doc_id: str) -> bool:
        if not self.failed:
            self.failed = True
            raise RuntimeError("in-memory delete failed")
        return self.inner.delete(doc_id)


def test_a_delete_that_fails_in_memory_can_be_retried(tmp_path: Path):
    """The tombstone is stored first; if the segment's own delete then fails,
    the index must still know the document, so a retry deletes it and a merge
    cannot carry it forward."""
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    li.add("b", "alpha two")
    li.refresh()
    seg = li.segments[0]
    seg.index = DeleteFailsOnce(seg.index)
    with pytest.raises(RuntimeError, match="in-memory delete failed"):
        li.delete("a")
    assert li.contains("a")
    assert li.delete("a")  # the retry does the whole delete
    assert [d for d, _ in li.search("alpha")] == ["b"] and li.num_docs == 1
    li.merge()
    assert [d for d, _ in li.search("alpha")] == ["b"]
    li.close()
    assert [d for d, _ in LiveIndex.open(tmp_path).search("alpha")] == ["b"]


def built_corpus(n: int) -> InvertedIndex:
    ix = InvertedIndex()
    for d, t in corpus(n):
        ix.add(d, t)
    ix.build()
    return ix


def test_scoring_switches_can_be_flipped_while_another_thread_searches():
    """The scoring switches only choose how a search evaluates; each search
    copies them when it starts, so flipping one mid-search is not an error."""
    ix = built_corpus(20_000)
    q = "alpha beta gamma delta omega"
    want = ix.search(q, 10)
    stop, errors = threading.Event(), []
    t = searching_meanwhile(lambda: ix.search(q, 10), stop, errors)
    try:
        for i in range(600):
            ix.maxscore = i % 2 == 0
            ix.block_max = i % 3 == 0
            ix.lucene_norms = False
    finally:
        stop.set()
        t.join(10)
    assert errors == []
    for maxscore, block_max in [(True, False), (False, True), (False, False)]:
        ix.maxscore, ix.block_max = maxscore, block_max
        assert ix.search(q, 10) == want


def test_block_size_is_refused_clearly_while_a_search_reads_the_index():
    """Changing the block size rebuilds metadata a running search reads, so it
    is refused while one runs, with an error that says why, and the index
    keeps its old block size; with no search running it applies."""
    ix = built_corpus(20_000)
    q = "alpha beta gamma delta omega"
    ix.block_max, ix.maxscore = True, False
    want = ix.search(q, 10)
    stop, errors = threading.Event(), []
    t = searching_meanwhile(lambda: ix.search(q, 10), stop, errors)
    refused, current = 0, ix.block_size
    try:
        for i in range(600):
            size = 64 if i % 2 else 256
            try:
                ix.block_size = size
                current = size
            except RuntimeError as e:
                assert "while a search is running" in str(e), str(e)
                assert ix.block_size == current  # the refused change did nothing
                refused += 1
    finally:
        stop.set()
        t.join(10)
    assert errors == []
    assert refused > 0, "no setter call overlapped a search; the test proved nothing"
    ix.block_size = 4096
    assert ix.block_size == 4096
    assert ix.search(q, 10) == want
    # the range a file can carry: 1 to 65,536, the bound load checks
    for bad in (0, 65_537):
        with pytest.raises(ValueError, match="from 1 to 65536"):
            ix.block_size = bad
        assert ix.block_size == 4096
    ix.block_size = 65_536
    assert ix.block_size == 65_536 and ix.search(q, 10) == want
