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
