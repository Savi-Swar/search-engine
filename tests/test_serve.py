import os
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


def test_interleaving_and_click_endpoints(beir_tiny: Path, tmp_path: Path) -> None:
    from search_engine.clicks import ClickLog

    ix = InvertedIndex()
    docs = {}
    for d, t in iter_corpus(beir_tiny):
        ix.add(d, t)
        docs[d] = {"title": "", "text": t}
    ix.build()
    # the second "ranker" is the same index with no length normalisation
    log = ClickLog(tmp_path / "clicks.jsonl")
    engine = Engine(lexical=ix, docs=docs, clicks=log)
    client = TestClient(create_app(engine))
    r = client.get(
        "/search", params={"q": "statin breast cancer", "k": 3, "interleave": "bm25,bm25"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["query_id"] and body["interleave"] == ["bm25", "bm25"]
    # the tiny corpus has one document matching all three terms; both lists are the same
    assert {h["team"] for h in body["hits"]} <= {"a", "b"} and 1 <= len(body["hits"]) <= 3
    assert len({h["doc_id"] for h in body["hits"]}) == len(body["hits"])
    top = body["hits"][0]
    assert client.post(
        "/click", json={"query_id": body["query_id"], "doc_id": top["doc_id"], "rank": 1}
    ).json() == {"logged": True}
    out = client.get("/interleaving").json()
    assert out["queries"] == 1 and out["decided"] == 1 and out["clicks"] == 1
    assert (out["wins_a"], out["wins_b"]) == ((1, 0) if top["team"] == "a" else (0, 1))
    assert client.get("/search", params={"q": "x", "interleave": "bm25,dense"}).status_code == 400
    plain = TestClient(create_app(Engine(lexical=ix)))
    assert plain.get("/search", params={"q": "x", "interleave": "bm25,bm25"}).status_code == 400
    assert plain.post("/click", json={"query_id": "a", "doc_id": "b"}).status_code == 400


def test_cors_allows_the_pages_origin(client: TestClient) -> None:
    r = client.get("/health", headers={"Origin": "https://savi-swar.github.io"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"
    r = client.options(
        "/click",
        headers={
            "Origin": "https://savi-swar.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200 and "POST" in r.headers.get("access-control-allow-methods", "")


def test_health_advertises_interleave_only_when_runnable(tmp_path: Path) -> None:
    ix = InvertedIndex()
    ix.add("d1", "alpha beta")
    ix.build()
    from search_engine.clicks import ClickLog

    with_log = Engine(
        lexical=ix, clicks=ClickLog(tmp_path / "c.jsonl"), interleave=["bm25", "bm25"]
    )
    assert TestClient(create_app(with_log)).get("/health").json()["interleave"] == ["bm25", "bm25"]
    no_log = Engine(lexical=ix, interleave=["bm25", "bm25"])
    assert TestClient(create_app(no_log)).get("/health").json()["interleave"] is None
    bad_mode = Engine(
        lexical=ix, clicks=ClickLog(tmp_path / "c.jsonl"), interleave=["bm25", "dense"]
    )
    assert TestClient(create_app(bad_mode)).get("/health").json()["interleave"] is None


def _public_client(tmp_path: Path, **limits) -> tuple[TestClient, Engine]:
    from search_engine.clicks import ClickLog
    from search_engine.live import LiveIndex
    from search_engine.serve import PublicLimits

    ix = LiveIndex.open(tmp_path / "live")
    ix.add("d1", "alpha beta")
    ix.refresh()
    engine = Engine(
        lexical=ix,
        docs={"d1": {"title": "", "text": "alpha beta"}},
        llm=FakeLLM(),
        clicks=ClickLog(tmp_path / "clicks.jsonl"),
        interleave=["bm25", "bm25"],
    )
    return TestClient(create_app(engine, public=PublicLimits(**limits))), engine


def test_public_mode_exposes_only_read_endpoints(tmp_path: Path) -> None:
    client, engine = _public_client(tmp_path)
    health = client.get("/health").json()
    assert health["answers"] is False and health["interleave"] == ["bm25", "bm25"]
    assert client.get("/search", params={"q": "alpha"}).json()["hits"][0]["doc_id"] == "d1"
    # writes, the model-backed answer, internals and API docs are all off
    assert client.post("/index", json={"docs": [{"_id": "x", "text": "y"}]}).status_code == 404
    assert client.post("/refresh").status_code == 404
    assert client.delete("/index/d1").status_code == 404
    assert client.get("/answer", params={"q": "alpha"}).status_code == 404
    assert client.get("/stats", params={"q": "alpha"}).status_code == 404
    assert client.get("/interleaving").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert engine.lexical.num_docs == 1


def test_public_mode_caps_inputs(tmp_path: Path) -> None:
    client, _ = _public_client(tmp_path)
    assert client.get("/search", params={"q": "a" * 201}).status_code == 400
    assert client.get("/search", params={"q": "alpha", "k": 51}).status_code == 400
    assert client.get("/search", params={"q": "alpha", "k": "-1"}).status_code == 400
    assert client.get("/search", params={"q": "alpha", "k": 50}).status_code == 200
    stats = '{"num_docs": 1, "total_len": 1, "df": {}}'
    assert client.get("/search", params={"q": "alpha", "stats": stats}).status_code == 400
    assert client.get("/search", params={"q": "alpha", "gen": 0}).status_code == 400
    # only the advertised experiment runs
    ok = client.get("/search", params={"q": "alpha", "interleave": "bm25,bm25"})
    assert ok.status_code == 200 and ok.json()["query_id"]


def test_public_mode_rate_limits_per_client(tmp_path: Path) -> None:
    client, _ = _public_client(tmp_path, requests_per_window=3, window_s=60)
    a = {"cf-connecting-ip": "203.0.113.1"}
    b = {"cf-connecting-ip": "203.0.113.2"}
    codes = [client.get("/health", headers=a).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert client.get("/health", headers=b).status_code == 200
    # a CORS preflight is answered before the limiter, so it never spends the budget
    pre = client.options(
        "/click",
        headers={"Origin": "https://saviturswarup.com", "Access-Control-Request-Method": "POST"},
    )
    assert pre.status_code == 200


def test_behind_the_funnel_the_limit_is_per_forwarded_address(tmp_path: Path) -> None:
    front = tmp_path / "front"
    front.write_text("funnel\n")
    client, _ = _public_client(tmp_path, requests_per_window=2, window_s=60, front_file=str(front))
    funnel = {"tailscale-funnel-request": "?1"}
    a = {**funnel, "x-forwarded-for": "198.51.100.1"}
    # a client varying a CF-Connecting-IP of its own does not get a new budget
    spoofs = [{**a, "cf-connecting-ip": f"203.0.113.{i}"} for i in range(3)]
    assert [client.get("/health", headers=h).status_code for h in spoofs] == [200, 200, 429]
    b = {**funnel, "x-forwarded-for": "198.51.100.2"}
    assert client.get("/health", headers=b).status_code == 200
    # without tailscaled's mark, X-Forwarded-For is the client's own and is not used:
    # these share the socket peer's budget
    bare = [{"x-forwarded-for": f"192.0.2.{i}"} for i in range(3)]
    assert [client.get("/health", headers=h).status_code for h in bare] == [200, 200, 429]


def test_behind_the_quick_tunnel_the_limit_is_per_cf_connecting_ip(tmp_path: Path) -> None:
    front = tmp_path / "front"
    front.write_text("cloudflare\n")
    client, _ = _public_client(tmp_path, requests_per_window=2, window_s=60, front_file=str(front))
    # a forged Funnel mark through Cloudflare does not move the key off CF-Connecting-IP
    forged = [
        {
            "cf-connecting-ip": "203.0.113.1",
            "tailscale-funnel-request": "?1",
            "x-forwarded-for": f"198.51.100.{i}",
        }
        for i in range(3)
    ]
    assert [client.get("/health", headers=h).status_code for h in forged] == [200, 200, 429]


def test_the_front_is_read_on_each_request_and_defaults_to_cloudflare(tmp_path: Path) -> None:
    from search_engine.serve import PublicLimits

    front = tmp_path / "front"
    limits = PublicLimits(front_file=str(front))
    marked = {
        "tailscale-funnel-request": "?1",
        "x-forwarded-for": "198.51.100.1",
        "cf-connecting-ip": "203.0.113.1",
    }
    assert limits.client(marked, "127.0.0.1") == "203.0.113.1"  # no file yet
    front.write_text("funnel\n")
    assert limits.client(marked, "127.0.0.1") == "198.51.100.1"
    front.write_text("cloudflare\n")
    assert limits.client(marked, "127.0.0.1") == "203.0.113.1"
    assert PublicLimits().client({}, "127.0.0.1") == "127.0.0.1"


def test_the_public_limits_take_the_front_file_from_the_environment(monkeypatch) -> None:
    from search_engine.serve import PublicLimits

    monkeypatch.setenv("SE_PUBLIC", "1")
    monkeypatch.setenv("SE_FRONT_FILE", "/tmp/x/front")
    assert PublicLimits.from_env().front_file == "/tmp/x/front"
    monkeypatch.delenv("SE_FRONT_FILE")
    assert PublicLimits.from_env().front_file is None


def test_public_mode_caps_the_click_log(tmp_path: Path) -> None:
    client, engine = _public_client(tmp_path, max_click_log_bytes=10)
    body = client.get("/search", params={"q": "alpha", "interleave": "bm25,bm25"}).json()
    click = {"query_id": body["query_id"], "doc_id": "d1", "rank": 1}
    assert engine.clicks.path.stat().st_size > 10  # the impression alone passes the cap
    assert client.post("/click", json=click).status_code == 503


def test_public_answers_opt_in(tmp_path: Path) -> None:
    client, _ = _public_client(tmp_path, answers=True)
    assert client.get("/health").json()["answers"] is True
    assert client.get("/answer", params={"q": "alpha"}).status_code == 200


def test_public_mode_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from search_engine.serve import PublicLimits

    monkeypatch.delenv("SE_PUBLIC", raising=False)
    assert PublicLimits.from_env() is None
    monkeypatch.setenv("SE_PUBLIC", "1")
    assert PublicLimits.from_env().answers is False
    monkeypatch.setenv("SE_PUBLIC_ANSWERS", "1")
    assert PublicLimits.from_env().answers is True


def test_similar_and_recent(tmp_path: Path) -> None:
    from search_engine.crawl import Crawler, ReplaySource, parse_atom
    from search_engine.live import LiveIndex

    live = LiveIndex.open(tmp_path / "live")
    docs = {
        "a": {"title": "Graph neural networks", "text": "message passing on molecular graphs"},
        "b": {"title": "Molecular graphs", "text": "graph networks predict molecule properties"},
        "c": {"title": "Sorting", "text": "quicksort and mergesort compared"},
    }
    for i, d in docs.items():
        live.add(i, f"{d['title']} {d['text']}")
    live.refresh()
    engine = Engine(lexical=live, docs=dict(docs))
    client = TestClient(create_app(engine))
    body = client.get("/similar", params={"doc_id": "a"}).json()
    assert body["hits"][0]["doc_id"] == "b"
    assert "a" not in [h["doc_id"] for h in body["hits"]]
    assert client.get("/similar", params={"doc_id": "zzz"}).status_code == 404
    assert client.get("/recent").json() == {"crawler": False, "papers": []}
    feed = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_bytes()
    engine.crawler = Crawler(live, ReplaySource([parse_atom(feed)]), docs=engine.docs)
    engine.crawler.poll()
    papers = client.get("/recent", params={"k": 5}).json()["papers"]
    assert [p["doc_id"] for p in papers] == ["2412.00001", "2412.00002"]
    assert papers[0]["title"].startswith("Sparse Retrieval")
    # both endpoints answer in public mode
    from search_engine.serve import PublicLimits

    pub = TestClient(create_app(engine, public=PublicLimits()))
    assert pub.get("/similar", params={"doc_id": "a"}).status_code == 200
    assert pub.get("/recent").status_code == 200


def _handler_tokens(app_client: TestClient) -> float:
    import anyio.to_thread

    async def tokens() -> float:
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert app_client.portal is not None
    return app_client.portal.call(tokens)


def test_handler_threads_caps_the_worker_pool(beir_tiny: Path, monkeypatch) -> None:
    ix = InvertedIndex()
    ix.add("d1", "hello world")
    ix.build()
    monkeypatch.setenv("SE_HANDLER_THREADS", "3")
    with TestClient(create_app(Engine(lexical=ix))) as c:
        assert _handler_tokens(c) == 3
        assert c.get("/search", params={"q": "hello"}).status_code == 200
    monkeypatch.delenv("SE_HANDLER_THREADS")
    with TestClient(create_app(Engine(lexical=ix))) as c:
        assert _handler_tokens(c) == 40  # anyio's default, untouched


def test_eager_engine_is_built_before_the_first_request(tmp_path: Path, monkeypatch) -> None:
    ix = InvertedIndex()
    ix.add("d1", "hello world")
    ix.build()
    ix.save(str(tmp_path / "x.idx"))
    ready = tmp_path / "ready"
    ready.mkdir()
    monkeypatch.setenv("SE_LEXICAL_INDEX", str(tmp_path / "x.idx"))
    monkeypatch.setenv("SE_READY_DIR", str(ready))
    monkeypatch.delenv("SE_EAGER_ENGINE", raising=False)
    with TestClient(create_app()):
        assert list(ready.iterdir()) == []  # lazy by default
    monkeypatch.setenv("SE_EAGER_ENGINE", "1")
    with TestClient(create_app()) as c:
        assert [p.name for p in ready.iterdir()] == [f"ready.{os.getpid()}"]
        assert c.get("/search", params={"q": "hello"}).json()["hits"][0]["doc_id"] == "d1"
