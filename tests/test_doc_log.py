"""Crawled papers keep their titles and snippets across a server restart.

The crawler appends each new paper's title and abstract to the live
directory's doc log while it holds the directory's lock; the server loads the
log at start. Before this, crawled papers came back after a restart as bare
ids with no title or snippet."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import serve
from search_engine.crawl import Crawler, Paper, ReplaySource
from search_engine.live import DOC_LOG_NAME, LiveIndex, LiveIndexClosed, LiveIndexLocked

pytestmark = pytest.mark.file_backend_only


def paper(pid: str, title: str, abstract: str) -> Paper:
    return Paper(
        id=pid,
        version=1,
        title=title,
        abstract=abstract,
        updated="2026-12-10T00:00:00Z",
        published="2026-12-10T00:00:00Z",
        categories=("cs.IR",),
    )


PAPERS = [
    paper("2612.00001", "Quantised graph indexes", "Storing vectors as int8 speeds up search."),
    paper("2612.00002", "Lock files for writers", "One writer per directory avoids lost segments."),
]


def test_a_restarted_server_shows_crawled_papers_with_title_and_snippet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with LiveIndex.open(tmp_path) as live:
        Crawler(live, ReplaySource([PAPERS])).poll()
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.delenv("SE_CRAWL_INTERVAL", raising=False)
    with TestClient(serve.create_app()) as client:  # a fresh server process's view
        hits = client.get("/search", params={"q": "int8 vectors", "mode": "bm25"}).json()["hits"]
    top = hits[0]
    assert top["doc_id"] == "2612.00001"
    assert top["title"] == "Quantised graph indexes"
    assert top["snippet"] == "Storing vectors as int8 speeds up search."


def test_a_torn_last_line_is_skipped_and_the_next_record_is_intact(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    with LiveIndex.open(tmp_path) as live:
        Crawler(live, ReplaySource([PAPERS])).poll()
    log = tmp_path / DOC_LOG_NAME
    log.write_bytes(log.read_bytes() + b'{"_id": "2612.00003", "title": "Cut sho')  # crash
    with LiveIndex.open(tmp_path) as live, caplog.at_level(logging.WARNING):
        assert set(live.read_doc_log()) == {"2612.00001", "2612.00002"}
        assert "skipped 1 unreadable line" in caplog.text
        Crawler(
            live, ReplaySource([[paper("2612.00004", "After the crash", "Still whole.")]])
        ).poll()
        assert live.read_doc_log()["2612.00004"] == {
            "title": "After the crash",
            "text": "Still whole.",
        }
    lines = log.read_bytes().split(b"\n")
    assert lines[-3].startswith(b'{"_id": "2612.00003"')  # the torn line, ended
    assert json.loads(lines[-2])["_id"] == "2612.00004"


def test_records_need_the_directory_lock(tmp_path: Path):
    live = LiveIndex.open(tmp_path)
    live.close()
    with pytest.raises(LiveIndexClosed):
        live.record_docs({"x": {"title": "t", "text": "x"}})
    assert not (tmp_path / DOC_LOG_NAME).exists()


def test_merge_drops_deleted_documents_from_the_log(tmp_path: Path):
    with LiveIndex.open(tmp_path) as live:
        Crawler(live, ReplaySource([PAPERS])).poll()
        live.delete("2612.00002")
        live.merge()
        assert set(live.read_doc_log()) == {"2612.00001"}
    ids = [json.loads(x)["_id"] for x in (tmp_path / DOC_LOG_NAME).read_text().splitlines()]
    assert ids == ["2612.00001"]


def test_documents_added_through_the_api_survive_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.delenv("SE_CRAWL_INTERVAL", raising=False)
    monkeypatch.delenv("SE_PUBLIC", raising=False)  # /index is not public
    doc = {"_id": "d1", "title": "Hand added", "text": "posted through the index endpoint"}
    with TestClient(serve.create_app()) as client:
        assert client.post("/index", json={"docs": [doc], "refresh": True}).status_code == 200
    with TestClient(serve.create_app()) as client:
        hit = client.get("/search", params={"q": "endpoint", "mode": "bm25"}).json()["hits"][0]
    assert (hit["doc_id"], hit["title"]) == ("d1", "Hand added")


def test_a_server_that_shuts_down_releases_the_live_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.setenv("SE_CRAWL_INTERVAL", "3600")
    monkeypatch.setattr(serve, "start_crawler", lambda e, interval_s: None)
    with TestClient(serve.create_app()), pytest.raises(LiveIndexLocked):
        LiveIndex.open(tmp_path)  # held while the server runs
    LiveIndex.open(tmp_path).close()
