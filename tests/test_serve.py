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


class FakeLLM:
    name = "fake"

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        return "Statins may lower breast cancer risk [1]. This sentence has no citation."


def test_answer_endpoint_cites_passages(beir_tiny: Path) -> None:
    ix = InvertedIndex()
    docs = {}
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
        docs[d] = {"title": "", "text": t}
    ix.build()
    client = TestClient(create_app(Engine(lexical=ix, docs=docs, llm=FakeLLM())))
    r = client.get("/answer", params={"q": "statin breast cancer", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["llm"] == "fake" and not body["abstained"]
    assert body["sentences"] == [
        {"text": "Statins may lower breast cancer risk [1].", "citations": [1]}
    ]
    assert body["dropped_uncited"] == ["This sentence has no citation."]
    assert body["passages"][0]["doc_id"] == "d1"
    assert body["retrieval_ms"] <= body["took_ms"]
    assert client.get("/answer", params={"q": "x", "k": 50}).status_code == 400


def test_unavailable_mode_is_400(client: TestClient) -> None:
    assert client.get("/search", params={"q": "x", "mode": "dense"}).status_code == 400
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 400


def test_suggest_and_correct_endpoints(beir_tiny: Path) -> None:
    from search_engine import Autocomplete, Speller

    ix = InvertedIndex()
    sp = Speller()
    ac = Autocomplete()
    docs = {}
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
        sp.add_text(t)
        ac.add(t[:30], 1)
        docs[d] = {"title": "", "text": t}
    ix.build()
    sp.build()
    ac.build()
    client = TestClient(create_app(Engine(lexical=ix, docs=docs, speller=sp, autocomplete=ac)))
    body = client.get("/correct", params={"q": "statn breast cancre"}).json()
    assert body["corrected"] == "statin breast cancer" and body["changed"]
    body = client.get("/suggest", params={"q": "s", "k": 5}).json()
    assert body["suggestions"] and all(s["text"].startswith("s") for s in body["suggestions"])
    # the corrected search finds the same top document as the clean query
    clean = client.get("/search", params={"q": "statin breast cancer"}).json()["hits"][0]["doc_id"]
    fixed = client.get("/search", params={"q": "statn breast cancre", "correct": "true"}).json()
    assert fixed["hits"][0]["doc_id"] == clean
    assert fixed["query"] == "statin breast cancer"


def test_suggest_without_table_is_400(client: TestClient) -> None:
    assert client.get("/suggest", params={"q": "s"}).status_code == 400
    assert client.get("/correct", params={"q": "s"}).status_code == 400


def test_live_index_endpoints(tmp_path: Path) -> None:
    from search_engine.live import LiveIndex

    client = TestClient(create_app(Engine(lexical=LiveIndex.open(tmp_path))))
    assert client.get("/health").json()["modes"] == ["bm25"]
    r = client.post(
        "/index",
        json={"docs": [{"_id": "x1", "title": "Fox", "text": "a quick brown fox"}]},
    ).json()
    assert r["added"] == 1 and r["pending"] == 1 and r["refresh_s"] is None
    assert client.get("/search", params={"q": "fox"}).json()["hits"] == []
    r = client.post("/refresh").json()
    assert r["segments"] == 1 and r["docs"] == 1
    hits = client.get("/search", params={"q": "fox"}).json()["hits"]
    assert hits[0]["doc_id"] == "x1" and hits[0]["title"] == "Fox"
    r = client.post(
        "/index",
        json={"docs": [{"_id": "x2", "text": "a lazy dog"}], "refresh": True},
    ).json()
    assert r["refreshed"] and r["pending"] == 0
    assert client.get("/search", params={"q": "dog"}).json()["hits"][0]["doc_id"] == "x2"
    assert client.delete("/index/x1").json()["docs"] == 1
    assert client.get("/search", params={"q": "fox"}).json()["hits"] == []
    assert client.delete("/index/x1").status_code == 404
    assert client.get("/health").json()["lexical_docs"] == 1
