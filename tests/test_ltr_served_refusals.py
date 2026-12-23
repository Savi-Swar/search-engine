"""With no click-trained model configured, serve answers every refusal path
byte for byte as main did before the ranker existed (``mode`` keeps main's
Literal, so a bad mode's 422 does not list ``ltr``); with a model, mode=ltr
is accepted and a bad mode still gets FastAPI's 422. The expected bytes are
main's own, recorded in ``tests/fixtures/serve_main_answers.json`` from
serve.py at 2bf934c over the same tiny corpus; this needs no Rust binary,
unlike ``test_shard_bin.py``, which compares serve with se-shard."""

import json
import re
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from test_ltr_served import tiny_dataset
from test_shard_bin import NOT_JSON, STRANGE

from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.clicks import ClickLog
from search_engine.docstore import DocStore
from search_engine.ltr import LinearRanker, LtrModel, save_model
from search_engine.serve import Engine, create_app

FIXTURE = Path(__file__).parent / "fixtures" / "serve_main_answers.json"
EPOCH = "0123456789abcdef"
EXTRA = [
    "/search?q=x&mode=nope",
    "/search?q=x&mode=",
    "/search?mode=nope",
    "/answer?q=x&mode=nope",
    "/answer?q=x&mode=",
    "/answer?mode=ltr",
    "/search?q=x&mode=ltr",
    "/search?q=x&mode=LTR",
    "/search?q=x&mode=ltr&k=0",
    "/search?q=x&interleave=ltr,bm25",
    "/search?q=x&interleave=bm25,ltr&k=0",
    "/answer?q=x&mode=ltr",
    "/answer?q=x&mode=foo",
    "/answer?q=x&k=0",
    "/health",
    "/stats?q=topic1",
    "/interleaving",
    "/ltr/reload",
]
PATHS = [p for p in STRANGE if p != "//"] + NOT_JSON + EXTRA
METHOD_PATHS = [
    (m, p)
    for m in ("POST", "HEAD", "PUT", "OPTIONS", "DELETE")
    for p in ("/search?q=x", "/health", "/nope", "/ltr/reload", "/answer?q=x")
]


# refusals of an engine that logs clicks (interleaving on, nothing logged:
# every one is refused before a search)
CLICK_PATHS = [
    "/search?q=x&interleave=ltr,bm25",
    "/search?q=x&interleave=bm25,ltr",
    "/search?q=x&interleave=bm25,foo",
    "/search?q=x&interleave=bm25",
    "/search?q=x&interleave=bm25,bm25,bm25",
    "/search?q=x&interleave=dense,bm25",
    "/search?q=x&mode=ltr&interleave=bm25,bm25",
    "/search?q=x&interleave=bm25,bm25&k=0",
    "/interleaving?a=ltr&b=bm25",
]


# an engine with dense, hybrid and a click log (bag-of-words vectors): only
# refusals, which never reach the vectors or the log, and /health
DENSE_PATHS = [
    "/search?q=x&mode=nope",
    "/search?q=x&mode=",
    "/search?q=x&mode=BM25",
    "/search?mode=nope",
    "/search?q=x&mode=ltr",
    "/search?q=x&mode=ltr&k=0",
    "/search?q=x&mode=hybrid&k=0",
    "/search?q=x&interleave=ltr,dense",
    "/search?q=x&interleave=hybrid,ltr",
    "/answer?q=x&mode=ltr",
    "/answer?q=x&mode=nope",
    "/health",
    "/ltr/reload",
]


def dense_parts(root: Path):
    """The tiny lexical engine's parts plus a bag-of-words Hnsw and encoder."""
    from test_ltr_served import FakeEncoder

    from search_engine import Hnsw

    lexical, docs = tiny_engine_parts(root)
    texts = dict(iter_corpus(root / "tiny"))
    ids = list(texts)
    enc = FakeEncoder()
    return {
        "lexical": lexical,
        "docs": docs,
        "dense": Hnsw(enc.encode([texts[i] for i in ids])),
        "dense_ids": ids,
        "encoder": enc,
        # logs clicks, so the interleave refusals list three modes; nothing is logged
        "clicks": ClickLog(root / "dense_clicks.jsonl"),
    }


def tiny_engine_parts(root: Path):
    d = root / "tiny"
    if not d.exists():
        tiny_dataset(d)
    ix = InvertedIndex(0.9, 0.4)
    for i, t in iter_corpus(d):
        ix.add(i, t)
    ix.build()
    ix.save(str(root / "lexical.idx"))
    return InvertedIndex.load(str(root / "lexical.idx")), DocStore(d / "corpus.jsonl")


def masked(text: str) -> str:
    return re.sub(r'"took_ms":[0-9.e+-]+', '"took_ms":0', text)


def answers(make_app, engine) -> dict:
    engine.epoch = EPOCH
    c = TestClient(make_app(engine), raise_server_exceptions=False)
    out = []
    for path in PATHS:
        r = c.get(path)
        out.append(["GET", path, r.status_code, r.headers.get("content-type"), masked(r.text)])
    for method, path in METHOD_PATHS:
        r = c.request(method, path)
        out.append([method, path, r.status_code, r.headers.get("allow"), masked(r.text)])
    return {"answers": out}


def dense_answers(make_app, engine) -> dict:
    engine.epoch = EPOCH
    c = TestClient(make_app(engine), raise_server_exceptions=False)
    out = []
    for path in DENSE_PATHS:
        r = c.get(path)
        out.append(["GET", path, r.status_code, r.headers.get("content-type"), masked(r.text)])
    for method in ("POST", "PUT", "DELETE"):
        r = c.request(method, "/ltr/reload")
        out.append([method, "/ltr/reload", r.status_code, r.headers.get("allow"), masked(r.text)])
    return {"dense_answers": out}


def click_answers(make_app, engine) -> dict:
    engine.epoch = EPOCH
    c = TestClient(make_app(engine), raise_server_exceptions=False)
    out = []
    for path in CLICK_PATHS:
        r = c.get(path)
        out.append(["GET", path, r.status_code, r.headers.get("content-type"), masked(r.text)])
    return {"click_answers": out}


def test_flags_off_every_refusal_is_mains_byte_for_byte(tmp_path) -> None:
    want = json.loads(FIXTURE.read_text())["answers"]
    lexical, docs = tiny_engine_parts(tmp_path)
    got = answers(create_app, Engine(lexical=lexical, docs=docs))["answers"]
    assert [a[:2] for a in got] == [w[:2] for w in want]
    for g, w in zip(got, want, strict=True):
        assert g == w, g[:2]
    by_path = {(w[0], w[1]): w for w in want}
    # the case the shard comparison caught: a bad mode does not mention ltr
    assert "'ltr'" not in by_path[("GET", "/search?q=x&mode=foo")][4]
    assert by_path[("GET", "/search?q=x&mode=ltr")][2] == 422


def test_flags_off_interleave_refusals_are_mains(tmp_path) -> None:
    want = json.loads(FIXTURE.read_text())["click_answers"]
    lexical, docs = tiny_engine_parts(tmp_path)
    e = Engine(lexical=lexical, docs=docs, clicks=ClickLog(tmp_path / "clicks.jsonl"))
    got = click_answers(create_app, e)["click_answers"]
    assert got == want
    log = tmp_path / "clicks.jsonl"
    assert not log.exists() or log.read_text() == ""  # nothing was logged
    by_path = {w[1]: w for w in want}
    assert "ltr" not in by_path["/search?q=x&interleave=ltr,bm25"][4]


def test_flags_off_with_dense_and_hybrid_every_refusal_is_mains(tmp_path) -> None:
    want = json.loads(FIXTURE.read_text())["dense_answers"]
    got = dense_answers(create_app, Engine(**dense_parts(tmp_path)))["dense_answers"]
    assert got == want
    by_path = {(w[0], w[1]): w for w in want}
    assert '"modes":["bm25","dense","hybrid"]' in by_path[("GET", "/health")][4]
    two_of = "interleave needs two of ['bm25', 'dense', 'hybrid']"
    assert two_of in by_path[("GET", "/search?q=x&interleave=ltr,dense")][4]
    for path in ("/search?q=x&mode=ltr", "/answer?q=x&mode=ltr", "/search?q=x&mode=nope"):
        status, body = by_path[("GET", path)][2], by_path[("GET", path)][4]
        assert status == 422 and "'ltr'" not in body
    assert {by_path[(m, "/ltr/reload")][2] for m in ("GET", "POST", "PUT", "DELETE")} == {404}
    log = tmp_path / "dense_clicks.jsonl"
    assert not log.exists() or log.read_text() == ""


def test_flags_off_from_the_environment_too(tmp_path, monkeypatch) -> None:
    """An app built from the environment with SE_LTR_MODEL unset, or set
    empty, validates mode against main's Literal and has no reload path
    (checked without building the engine)."""
    from search_engine.serve import ltr_config

    want = {(w[0], w[1]): w for w in json.loads(FIXTURE.read_text())["answers"]}
    for value in (None, ""):
        if value is None:
            monkeypatch.delenv("SE_LTR_MODEL", raising=False)
        else:
            monkeypatch.setenv("SE_LTR_MODEL", value)
        assert ltr_config()[1] is None
        c = TestClient(create_app())
        for path in ("/search?q=x&mode=ltr", "/answer?q=x&mode=ltr"):
            r = c.get(path)
            assert (r.status_code, masked(r.text)) == tuple(want[("GET", path)][2:5:2]), value
        for method in ("GET", "POST"):
            r = c.request(method, "/ltr/reload")
            assert (r.status_code, r.text) == tuple(want[(method, "/ltr/reload")][2:5:2]), value


def test_with_a_model_mode_ltr_is_served_and_a_bad_mode_gets_fastapis_422(tmp_path) -> None:
    lexical, docs = tiny_engine_parts(tmp_path)
    path = tmp_path / "m.json"
    save_model(path, LinearRanker(np.array([1.0, 0, 0, 0, 0, 0, 0])), {"feature_set": "lexical"})
    idx = str(tmp_path / "lexical.idx")
    e = Engine(
        lexical=lexical,
        lexical_b0=InvertedIndex.load(idx, 0.9, 0.0),
        docs=docs,
        ltr=LtrModel.load(path),
        ltr_path=str(path),
    )
    c = TestClient(create_app(e))
    r = c.get("/search", params={"q": "topic1 word7", "mode": "ltr"})
    assert r.status_code == 200 and r.json()["mode"] == "ltr" and r.json()["hits"]
    r = c.get("/search", params={"q": "x", "mode": "foo"})
    assert r.status_code == 422
    (err,) = r.json()["detail"]
    assert err["type"] == "literal_error" and err["loc"] == ["query", "mode"]
    assert err["msg"] == "Input should be 'bm25', 'dense', 'hybrid' or 'ltr'"
    assert err["input"] == "foo" and err["ctx"] == {
        "expected": "'bm25', 'dense', 'hybrid' or 'ltr'"
    }
    # the shape of main's 422 for the same request, with 'ltr' added
    want = {(w[0], w[1]): w for w in json.loads(FIXTURE.read_text())["answers"]}
    main = json.loads(want[("GET", "/search?q=x&mode=foo")][4])
    assert main["detail"][0].keys() == err.keys()
    # /answer never takes ltr: its 422 is main's either way
    assert (
        c.get("/answer", params={"q": "x", "mode": "foo"}).text
        == want[("GET", "/answer?q=x&mode=foo")][4]
    )
    # FairPairs alone (no model) keeps main's Literal
    fair = Engine(
        lexical=InvertedIndex.load(idx),
        lexical_b0=InvertedIndex.load(idx, 0.9, 0.0),
        docs=docs,
        fair_pairs="swap",
        clicks=__import__("search_engine.clicks", fromlist=["ClickLog"]).ClickLog(
            tmp_path / "c.jsonl"
        ),
    )
    r = TestClient(create_app(fair)).get("/search", params={"q": "x", "mode": "foo"})
    assert masked(r.text) == want[("GET", "/search?q=x&mode=foo")][4]
