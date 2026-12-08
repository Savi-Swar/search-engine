"""The live index's storage seam: both stores keep the same contract, and a
live index on rkv answers like one on files. rkv here is the in-process fake
(tests/fake_rkv.py); CI's ``store: rkv`` job runs the whole suite on a real
cluster."""

from pathlib import Path
from typing import Any

import pytest
from fake_rkv import FakeRkv

from search_engine import InvertedIndex, rkv, segment_store
from search_engine.live import LiveIndex
from search_engine.segment_store import DirectoryStore, RkvStore, SegmentStore, store_for

DOCS = [
    ("a", "the quick brown fox"),
    ("b", "the quick quick dog"),
    ("c", "a lazy dog sleeps all day long under the sun"),
    ("d", "fox and dog play in the sun"),
    ("e", "a fox is not a dog"),
]


@pytest.fixture
def node():
    with FakeRkv() as n:
        yield n


@pytest.fixture(params=["dir", "rkv"])
def store(request: pytest.FixtureRequest, tmp_path: Path, node: FakeRkv) -> SegmentStore:
    if request.param == "dir":
        return DirectoryStore(tmp_path / "store")
    return RkvStore(rkv.Client([node.addr], timeout=3.0), "t")


def built(docs) -> InvertedIndex:
    ix = InvertedIndex()
    for d, t in docs:
        ix.add(d, t)
    ix.build()
    return ix


def test_manifest_is_absent_then_replaced(store: SegmentStore):
    assert store.read_manifest() is None
    store.write_manifest({"next": 1, "segments": ["seg-000000"]})
    store.write_manifest({"next": 2, "segments": ["seg-000000", "seg-000001"]})
    assert store.read_manifest() == {"next": 2, "segments": ["seg-000000", "seg-000001"]}


def test_a_segment_reads_back_as_the_same_index_and_documents(store: SegmentStore):
    ix = built(DOCS)
    store.write_segment("seg-000000", ix, DOCS)
    back = store.load_index("seg-000000", 0.9, 0.4)
    assert back.num_docs == 5 and back.search("quick dog sun", 10) == ix.search("quick dog sun", 10)
    assert list(store.read_docs("seg-000000")) == DOCS
    assert store.segment_names() == ["seg-000000"]
    with pytest.raises((OSError, ValueError)):  # no such segment
        store.load_index("seg-000009", 0.9, 0.4)


def test_tombstones_accumulate_per_segment(store: SegmentStore):
    assert store.tombstones("seg-000000") == set()
    for doc_id in ("a", "arxiv:2401.00001v2", "a"):
        store.add_tombstone("seg-000000", doc_id)
    store.add_tombstone("base", "z")
    assert store.tombstones("seg-000000") == {"a", "arxiv:2401.00001v2"}
    assert store.tombstones("base") == {"z"}


def test_delete_segment_removes_it_and_its_tombstones_only(store: SegmentStore):
    for name in ("seg-000001", "seg-0000010"):  # one name is a prefix of the other
        store.write_segment(name, built(DOCS[:2]), DOCS[:2])
        store.add_tombstone(name, "a")
    store.delete_segment("seg-000001")
    store.delete_segment("seg-000001")  # a missing segment is not an error
    assert store.segment_names() == ["seg-0000010"]
    assert store.tombstones("seg-000001") == set()
    assert store.tombstones("seg-0000010") == {"a"}
    assert list(store.read_docs("seg-0000010")) == DOCS[:2]


def test_rkv_segments_are_cut_into_parts_and_checked(
    node: FakeRkv, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(segment_store, "PART_BYTES", 64)
    store = RkvStore(rkv.Client([node.addr], timeout=3.0), "t")
    ix = built(DOCS)
    store.write_segment("seg-000000", ix, DOCS)
    parts = sorted(k for k in node.rows if k.startswith(b"s/t/seg/seg-000000/idx/"))
    assert len(parts) > 1 and all(len(node.rows[k]) <= 64 for k in parts)
    assert parts[0].endswith(b"/00000000") and parts[1].endswith(b"/00000001")
    assert b"".join(node.rows[k] for k in parts) == ix.to_bytes()
    assert store.load_index("seg-000000", 0.9, 0.4).search("fox", 10) == ix.search("fox", 10)
    # Every key stays clear of the byte pair rkv reserves.
    assert not any(b"\x00\x00" in k for k in node.rows)
    # A missing or changed part is an error, not a quietly different index.
    saved = node.rows.pop(parts[1])
    with pytest.raises(OSError, match="does not match"):
        store.load_index("seg-000000", 0.9, 0.4)
    node.rows[parts[1]] = bytes(len(saved))
    with pytest.raises(OSError, match="does not match"):
        store.load_index("seg-000000", 0.9, 0.4)
    # A segment whose head was never written does not exist.
    del node.rows[b"s/t/head/seg-000000"]
    assert store.segment_names() == []


class FailingAfter(rkv.Client):
    """A client whose writes start failing after ``ok`` more of them: a crash
    part-way through a multi-key write or delete."""

    def __init__(self, addr: str, ok: int) -> None:
        super().__init__([addr], timeout=3.0)
        self.ok = ok

    def _call(self, kind: int, **fields: Any) -> dict[str, Any]:
        if kind in (rkv.PUT, rkv.DELETE):
            if self.ok == 0:
                raise rkv.Unavailable("crashed")
            self.ok -= 1
        return super()._call(kind, **fields)


def test_a_segment_written_part_way_does_not_exist(node: FakeRkv, monkeypatch: pytest.MonkeyPatch):
    """The head is written after every part, so a crash before it leaves a
    segment nobody lists or loads, whichever write it stopped at."""
    monkeypatch.setattr(segment_store, "PART_BYTES", 64)
    ix = built(DOCS)
    store = RkvStore(rkv.Client([node.addr], timeout=3.0), "t")
    store.write_segment("seg-000000", ix, DOCS)
    writes = len([k for k in node.rows if k.startswith(b"s/t/")])
    node.rows.clear()
    for ok in range(writes):
        failing = RkvStore(FailingAfter(node.addr, ok), "t")
        with pytest.raises(rkv.Unavailable):
            failing.write_segment("seg-000000", ix, DOCS)
        assert store.segment_names() == [], ok
        with pytest.raises(FileNotFoundError):
            store.load_index("seg-000000", 0.9, 0.4)
        node.rows.clear()


def test_a_segment_deleted_part_way_is_gone(node: FakeRkv, monkeypatch: pytest.MonkeyPatch):
    """The head is deleted first, so a delete that stops after any key leaves
    no listed segment behind (only unreferenced parts)."""
    monkeypatch.setattr(segment_store, "PART_BYTES", 64)
    store = RkvStore(rkv.Client([node.addr], timeout=3.0), "t")
    store.write_segment("seg-000000", built(DOCS), DOCS)
    store.add_tombstone("seg-000000", "a")
    keys = len(node.rows)
    saved = dict(node.rows)
    for ok in range(1, keys):
        failing = RkvStore(FailingAfter(node.addr, ok), "t")
        with pytest.raises(rkv.Unavailable):
            failing.delete_segment("seg-000000")
        assert store.segment_names() == [], ok
        node.rows.clear()
        node.rows.update(saved)


def test_tombstone_keys_are_hex_so_any_document_id_round_trips(node: FakeRkv):
    store = RkvStore(rkv.Client([node.addr], timeout=3.0), "t")
    ids = {"a/b", "x\x00\x00y", "\u00e9t\u00e9", "../manifest", ""}
    for doc_id in ids:
        store.add_tombstone("seg-000000", doc_id)
    assert store.tombstones("seg-000000") == ids
    prefix = b"s/t/del/seg-000000/"
    names = [k[len(prefix) :] for k in node.rows if k.startswith(prefix)]
    assert len(names) == len(ids) and all(set(n) <= set(b"0123456789abcdef") for n in names)


def test_a_directory_index_without_its_documents_is_not_a_segment(tmp_path: Path):
    store = DirectoryStore(tmp_path)
    store.write_segment("seg-000000", built(DOCS), DOCS)
    store.write_segment("seg-000001", built(DOCS), DOCS)
    (tmp_path / "seg-000001.jsonl").unlink()  # a crash between the two files
    assert store.segment_names() == ["seg-000000"]


def test_two_indexes_in_one_cluster_do_not_see_each_other(node: FakeRkv):
    c = rkv.Client([node.addr], timeout=3.0)
    one, two = RkvStore(c, "one"), RkvStore(c, "one2")
    one.write_manifest({"next": 1, "segments": []})
    one.write_segment("seg-000000", built(DOCS), DOCS)
    assert two.read_manifest() is None and two.segment_names() == []
    for bad in ("", "a/b"):
        with pytest.raises(ValueError):
            RkvStore(c, bad)


def test_store_for_reads_search_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SEARCH_STORE", raising=False)
    assert isinstance(store_for(tmp_path), DirectoryStore)
    assert isinstance(store_for(tmp_path, "dir"), DirectoryStore)
    monkeypatch.setenv("SEARCH_STORE", "rkv://127.0.0.1:1,127.0.0.1:2")
    s = store_for(tmp_path)
    assert isinstance(s, RkvStore) and s.client.addrs == ["127.0.0.1:1", "127.0.0.1:2"]
    # The index name follows the directory: stable for one, distinct for two.
    assert s.index == store_for(tmp_path).index != store_for(tmp_path / "other").index
    for bad in ("rkv://", "redis://x:1", "s3"):
        with pytest.raises(ValueError):
            store_for(tmp_path, bad)


def run_workload(li: LiveIndex) -> None:
    for d, t in DOCS:
        li.add(d, t)
        li.refresh()
    li.delete("c")
    li.add("b", "the quick cat")  # replaces b
    li.refresh()


def test_live_index_on_rkv_answers_like_the_file_index(tmp_path: Path, node: FakeRkv):
    """The same adds, deletes, reopen and merge on both stores: same segments,
    same hits with the same scores, and nothing written into the directory."""
    queries = ["quick dog sun", "fox", "cat", "lazy"]

    def rkv_store() -> RkvStore:
        return RkvStore(rkv.Client([node.addr], timeout=3.0), "live")

    files = LiveIndex.open(tmp_path / "files", store=DirectoryStore(tmp_path / "files"))
    on_rkv = LiveIndex.open(tmp_path / "rkv", store=rkv_store())
    for li in (files, on_rkv):
        run_workload(li)
    assert [s.name for s in on_rkv.segments] == [s.name for s in files.segments]
    for q in queries:
        assert on_rkv.search(q, 10) == files.search(q, 10)

    reopened = LiveIndex.open(tmp_path / "rkv", store=rkv_store())
    assert reopened.num_docs == files.num_docs == 4
    assert not reopened.contains("c") and reopened.contains("b")
    for q in queries:
        assert reopened.search(q, 10) == files.search(q, 10)

    orphan = reopened._write_segment({"x": "fox orphan"})  # saved, never published
    reopened.merge()
    files.merge()
    assert reopened.store.segment_names() == [orphan.name, "seg-000007"]
    again = LiveIndex.open(tmp_path / "rkv", store=rkv_store())
    assert len(again.segments) == 1 and not again.contains("x")
    for q in queries:
        assert again.search(q, 10) == files.search(q, 10)
    assert list((tmp_path / "rkv").iterdir()) == []


def test_search_store_env_moves_a_live_index_onto_rkv(
    tmp_path: Path, node: FakeRkv, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SEARCH_STORE", f"rkv://{node.addr}")
    li = LiveIndex.open(tmp_path)
    run_workload(li)
    assert isinstance(li.store, RkvStore) and list(tmp_path.iterdir()) == []
    assert node.rows  # the segments are in the cluster
    back = LiveIndex.open(tmp_path)
    assert back.num_docs == 4 and [d for d, _ in back.search("cat", 10)] == ["b"]
