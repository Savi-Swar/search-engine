import json
from pathlib import Path

import pytest

from search_engine.docstore import DocStore


def _write(path: Path, docs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(d) + "\n" for d in docs))
    return path


def test_lookups_match_the_file(tmp_path: Path) -> None:
    docs = [
        {"_id": "a", "title": "Alpha", "text": "first"},
        {"_id": 'q"uote', "title": "Escaped id", "text": "second"},  # falls back to json
        {"title": "Key order", "_id": "c", "text": "third, with ünïcode"},
    ]
    store = DocStore(_write(tmp_path / "d.jsonl", docs))
    for d in docs:
        assert store.get(d["_id"]) == {"title": d["title"], "text": d["text"]}
        assert store[d["_id"]]["text"] == d["text"]
    assert store.get("missing") is None and store.get("missing", {}) == {}
    assert len(store) == 3 and set(store) == {d["_id"] for d in docs}
    with pytest.raises(KeyError):
        store["missing"]


def test_overlay_and_deletes(tmp_path: Path) -> None:
    store = DocStore(_write(tmp_path / "d.jsonl", [{"_id": "a", "title": "A", "text": "x"}]))
    store["b"] = {"title": "B", "text": "y"}
    store["a"] = {"title": "A2", "text": "x2"}
    assert store.get("a")["title"] == "A2" and "b" in store and len(store) == 2
    assert store.pop("a")["title"] == "A2"
    assert store.get("a") is None and "a" not in store and len(store) == 1
    store["a"] = {"title": "A3", "text": "x3"}
    assert store.get("a")["title"] == "A3" and len(store) == 2


def test_empty_file(tmp_path: Path) -> None:
    store = DocStore(_write(tmp_path / "d.jsonl", []))
    assert len(store) == 0 and store.get("a") is None


def test_serve_reads_snippets_from_the_store(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from search_engine import InvertedIndex
    from search_engine.serve import Engine, create_app

    docs = [{"_id": "d1", "title": "Statins", "text": "statin use and breast cancer"}]
    ix = InvertedIndex()
    ix.add("d1", "Statins statin use and breast cancer")
    ix.build()
    ix.save(str(tmp_path / "bm25.idx"))
    monkeypatch.setenv("SE_LEXICAL_INDEX", str(tmp_path / "bm25.idx"))
    monkeypatch.setenv("SE_DOCS", str(_write(tmp_path / "docs.jsonl", docs)))
    monkeypatch.delenv("SE_PUBLIC", raising=False)
    client = TestClient(create_app(Engine.from_env()))
    hit = client.get("/search", params={"q": "statin"}).json()["hits"][0]
    assert hit["title"] == "Statins" and hit["snippet"].startswith("statin use")


def test_sidecar_is_written_once_and_reused(tmp_path: Path, monkeypatch) -> None:
    import search_engine.docstore as ds

    path = _write(tmp_path / "d.jsonl", [{"_id": "a", "title": "A", "text": "x"}])
    DocStore(path).close()
    assert (tmp_path / "d.jsonl.ids").exists()

    def no_scan(self):  # a second open must map the sidecar, not rescan
        raise AssertionError("rescanned")

    monkeypatch.setattr(ds.DocStore, "_scan", no_scan)
    store = DocStore(path)
    assert store.get("a")["title"] == "A" and isinstance(store._keys, ds.np.memmap)


def test_stale_sidecar_is_rebuilt(tmp_path: Path) -> None:
    path = _write(tmp_path / "d.jsonl", [{"_id": "a", "title": "A", "text": "x"}])
    DocStore(path).close()
    _write(path, [{"_id": "b", "title": "B", "text": "much longer text than before"}])
    store = DocStore(path)
    assert store.get("a") is None and store.get("b")["title"] == "B" and len(store) == 1


def test_duplicate_ids_keep_the_last_line(tmp_path: Path) -> None:
    docs = [
        {"_id": "a", "title": "first", "text": ""},
        {"_id": "b", "title": "B", "text": ""},
        {"_id": "a", "title": "second", "text": ""},
    ]
    store = DocStore(_write(tmp_path / "d.jsonl", docs))
    assert store.get("a")["title"] == "second"
    assert len(store) == 2 and list(store) == ["a", "b"]


def test_hash_collisions_are_resolved_by_reading_the_id(tmp_path: Path, monkeypatch) -> None:
    import search_engine.docstore as ds

    monkeypatch.setattr(ds, "id_hash", lambda doc_id: 7)  # every id collides
    docs = [{"_id": str(i), "title": f"t{i}", "text": ""} for i in range(20)]
    docs.append({"_id": "3", "title": "t3 again", "text": ""})
    store = DocStore(_write(tmp_path / "d.jsonl", docs))
    assert [store.get(str(i))["title"] for i in (0, 5, 19)] == ["t0", "t5", "t19"]
    assert store.get("3")["title"] == "t3 again" and store.get("20") is None
    assert len(store) == 20
    store.pop("4")
    assert len(store) == 19 and store.get("4") is None


def test_read_only_directory_keeps_the_index_in_memory(tmp_path: Path) -> None:
    path = _write(tmp_path / "d.jsonl", [{"_id": "a", "title": "A", "text": "x"}])
    tmp_path.chmod(0o555)
    try:
        store = DocStore(path)
        assert store.get("a")["title"] == "A"
        assert not (tmp_path / "d.jsonl.ids").exists()
    finally:
        tmp_path.chmod(0o755)


def _v1_index(path: Path) -> None:
    """A version-1 file, byte for byte as the old writer made it, for an index
    of d0 = "fox" and d1 = "fox fox"."""
    import struct

    def strs(xs: list[str]) -> bytes:
        return b"".join(struct.pack("<I", len(x.encode())) + x.encode() for x in xs)

    def arr(fmt: str, xs: list[int]) -> bytes:
        return struct.pack("<Q", len(xs)) + struct.pack(f"<{len(xs)}{fmt}", *xs)

    path.write_bytes(
        b"SEII"
        + struct.pack("<If", 1, 1.5)
        + struct.pack("<Q", 1)
        + strs(["fox"])
        + arr("Q", [0, 2])
        + arr("I", [0, 1])
        + arr("I", [1, 2])
        + arr("I", [1, 2])
        + struct.pack("<Q", 2)
        + strs(["d0", "d1"])
    )


def test_upgrade_rewrites_a_version_1_index_once(tmp_path: Path) -> None:
    from search_engine import InvertedIndex
    from search_engine.upgrade_index import file_version, upgrade

    path = tmp_path / "bm25.idx"
    _v1_index(path)
    old = InvertedIndex.load(str(path))
    assert not old.is_mapped and old.num_docs == 2
    assert upgrade(path) and file_version(path) == 2
    assert file_version(tmp_path / "bm25.idx.v1") == 1
    new = InvertedIndex.load(str(path))
    assert new.is_mapped and new.heap_bytes == 0
    built = InvertedIndex()
    built.add("d0", "fox")
    built.add("d1", "fox fox")
    built.build()
    assert new.search("fox", 2) == old.search("fox", 2) == built.search("fox", 2)
    assert not upgrade(path)  # already version 2


def test_many_lines_with_one_id_keep_the_last(tmp_path: Path) -> None:
    # Over 16 equal keys, an unstable sort could reorder them; the last line must win.
    docs = [{"_id": "a", "title": f"v{i}", "text": ""} for i in range(40)]
    docs += [{"_id": str(i), "title": "", "text": ""} for i in range(30)]
    store = DocStore(_write(tmp_path / "d.jsonl", docs))
    assert store.get("a")["title"] == "v39" and len(store) == 31


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    a, b = '{"_id": "a", "title": "A", "text": ""}', '{"_id": "b", "title": "B"}'
    path.write_text(f"\n{a}\n\n   \n{b}\n\n")
    store = DocStore(path)
    assert len(store) == 2 and list(store) == ["a", "b"] and store.get("b")["title"] == "B"


def test_many_duplicates_scan_in_linear_time(tmp_path: Path) -> None:
    import time

    # 200,000 lines, 100,000 of them repeating an earlier id: the quadratic
    # count took 5.2 s on 200k lines with 100k duplicates, the dict 0.08 s.
    lines = [{"_id": f"d{i % 100_000}", "title": "", "text": ""} for i in range(200_000)]
    path = _write(tmp_path / "d.jsonl", lines)
    t = time.perf_counter()
    store = DocStore(path)
    assert len(store) == 100_000 and time.perf_counter() - t < 5
