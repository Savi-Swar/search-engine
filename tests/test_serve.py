from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.serve import Engine, create_app


@pytest.fixture
def client(beir_tiny: Path) -> TestClient:
    ix = InvertedIndex()
    docs = {}
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
        docs[d] = {"title": "", "text": t}
    ix.build()
    return TestClient(create_app(Engine(lexical=ix, docs=docs)))


def test_health_reports_modes(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["modes"] == ["bm25"]
    assert body["lexical_docs"] == 3


def test_search_bm25(client: TestClient) -> None:
    r = client.get("/search", params={"q": "statin breast cancer", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["hits"][0]["doc_id"] == "d1"
    assert "statin" in body["hits"][0]["snippet"].lower()
    assert body["took_ms"] >= 0 and len(body["hits"]) <= 2


def test_unavailable_mode_is_400(client: TestClient) -> None:
    assert client.get("/search", params={"q": "x", "mode": "dense"}).status_code == 400
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 400
