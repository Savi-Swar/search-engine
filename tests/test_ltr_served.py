"""The click-trained ranker served: with the flags off /search answers as
before; FairPairs logging round-trips votes; the model loads, serves and
reloads under concurrent searches; public mode keeps its limits; training
never reads the simulated users' qrels; and a tiny end-to-end harness run
over HTTP matches the same sequence in process and is read by the scorer.
Every user here is simulated."""

import copy
import json
import random
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import search_engine.bench.ltr_served as lsv
from search_engine import InvertedIndex
from search_engine.beir import iter_corpus
from search_engine.clicks import ClickLog
from search_engine.docstore import DocStore
from search_engine.ltr import (
    FEATURES,
    MODEL_FORMAT,
    LinearRanker,
    LtrModel,
    candidates,
    fair_pair_votes,
    fair_pairs_order,
    log_pairs,
    save_model,
    train_from_log,
)
from search_engine.serve import Engine, PublicLimits, create_app, ltr_config

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = "7/tiny/present/fair_pairs"


def write_beir(d: Path, queries: dict, train: list, test: list, docs: dict) -> None:
    (d / "qrels").mkdir(parents=True)
    with (d / "corpus.jsonl").open("w") as f:
        for i, (title, text) in docs.items():
            f.write(json.dumps({"_id": i, "title": title, "text": text}) + "\n")
    with (d / "queries.jsonl").open("w") as f:
        for i, t in queries.items():
            f.write(json.dumps({"_id": i, "text": t}) + "\n")
    for name, rows in (("train", train), ("test", test)):
        with (d / "qrels" / f"{name}.tsv").open("w") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for q, doc in rows:
                f.write(f"{q}\t{doc}\t1\n")


def tiny_dataset(d: Path) -> None:
    """48 documents in 6 topics; 20 queries, 12 train and 8 test, each with one
    relevant document that BM25 ranks high but not always first."""
    docs = {
        f"d{i}": (
            f"topic{i % 6} note",
            f"topic{i % 6} word{i} shard replica segment {'pad ' * (i % 4)}"
            f"{'word' + str(i - 6) if i >= 6 else ''}",
        )
        for i in range(48)
    }
    queries = {f"q{i}": f"topic{i % 6} word{i}" for i in range(20)}
    train = [(f"q{i}", f"d{i}") for i in range(12)]
    test = [(f"q{i}", f"d{i}") for i in range(12, 20)]
    write_beir(d, queries, train, test, docs)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("beir") / "tiny"
    tiny_dataset(d)
    docs = dict(iter_corpus(d))
    ix, ix0 = InvertedIndex(0.9, 0.4), InvertedIndex(0.9, 0.0)
    for i, t in docs.items():
        ix.add(i, t)
        ix0.add(i, t)
    ix.build()
    ix0.build()
    path = d.parent / "lexical.idx"
    ix.save(str(path))
    return {"dir": d, "docs": docs, "ix": ix, "ix0": ix0, "index": path}


def engine(corpus: dict, tmp_path: Path, **kw) -> Engine:
    idx = str(corpus["index"])
    defaults = {
        "lexical": InvertedIndex.load(idx),
        "lexical_b0": InvertedIndex.load(idx, 0.9, 0.0),
        "docs": DocStore(corpus["dir"] / "corpus.jsonl"),
        "clicks": ClickLog(tmp_path / "clicks.jsonl"),
    }
    return Engine(**{**defaults, **kw})


def plain(corpus: dict, tmp_path: Path, **kw) -> Engine:
    """An engine as before this change: no b = 0 index, no ranker."""
    return Engine(
        lexical=InvertedIndex.load(str(corpus["index"])),
        docs=DocStore(corpus["dir"] / "corpus.jsonl"),
        **kw,
    )


def masked(content: bytes) -> bytes:
    return re.sub(rb'"took_ms":[0-9.e+-]+', b'"took_ms":0', content)


def model_file(path: Path, weights, feature_set: str = "lexical") -> str:
    return save_model(path, LinearRanker(np.array(weights, float)), {"feature_set": feature_set})


QUERIES = ["topic1 word7", "topic3 word15", "shard replica", "topic0 word0 segment", "nothing"]


# --- flags off -------------------------------------------------------------------


def test_with_the_flags_off_search_answers_byte_for_byte_as_before(corpus, tmp_path) -> None:
    """The bytes FastAPI wrote for /search before this change (took_ms
    aside): the fields in their old order, the hits as the index ranks them."""
    c = TestClient(create_app(plain(corpus, tmp_path)))
    store = DocStore(corpus["dir"] / "corpus.jsonl")
    for q in QUERIES:
        for k in (1, 10, 60):
            r = c.get("/search", params={"q": q, "k": k})
            hits = [
                {
                    "doc_id": d,
                    "score": s,
                    "title": store.get(d, {}).get("title", ""),
                    "snippet": store.get(d, {}).get("text", "")[:300],
                    "team": None,
                }
                for d, s in corpus["ix"].search(q, k)
            ]
            want = {
                "query": q,
                "mode": "bm25",
                "hits": hits,
                "took_ms": 0,
                "query_id": None,
                "interleave": None,
            }
            body = json.dumps(want, ensure_ascii=False, separators=(",", ":")).encode()
            assert masked(r.content) == body
    health = c.get("/health").json()
    assert "ltr" not in health and health["modes"] == ["bm25"]


def test_a_loaded_model_leaves_bm25_answers_alone(corpus, tmp_path) -> None:
    model_file(tmp_path / "m.json", [1, 0, 0, 0, 0, 0, 0])
    e = engine(corpus, tmp_path, ltr=LtrModel.load(tmp_path / "m.json"), clicks=None)
    with_model = TestClient(create_app(e))
    before = TestClient(create_app(plain(corpus, tmp_path)))
    for q in QUERIES:
        a = with_model.get("/search", params={"q": q})
        b = before.get("/search", params={"q": q})
        assert masked(a.content) == masked(b.content)
    assert not (tmp_path / "clicks.jsonl").exists()


def test_a_seeded_interleaving_draws_the_same_coins_as_before(corpus, tmp_path) -> None:
    """``interleave_lists`` is the old handler's code moved: same lists, same
    team draft, same coin."""
    from search_engine.clicks import team_draft

    e = plain(corpus, tmp_path, clicks=ClickLog(tmp_path / "c.jsonl"))
    e.rng = random.Random("s")
    rng = random.Random("s")
    c = TestClient(create_app(e))
    for q in QUERIES:
        got = c.get("/search", params={"q": q, "interleave": "bm25,bm25"}).json()
        a = [d for d, _ in corpus["ix"].search(q, 10)]
        docs, teams = team_draft(a, a, 10, rng)
        assert [h["doc_id"] for h in got["hits"]] == docs
        assert [h["team"] for h in got["hits"]] == teams


def test_interleaving_two_modes_credits_each_team_with_its_own_list(corpus, tmp_path) -> None:
    """``interleave=ltr,bm25`` with a model that ranks unlike BM25: the draft is
    team_draft(ltr's list, bm25's list) with the seeded coin, so every team-a
    document comes from the first mode's list and every team-b one from the
    second's."""
    from search_engine.clicks import team_draft

    path = tmp_path / "m.json"
    model_file(path, [-1.0, 0, 0, 0, 0, 0, 0])  # the pool by ascending BM25
    e = engine(corpus, tmp_path, ltr=LtrModel.load(path), ltr_path=str(path))
    e.rng = random.Random("teams")
    rng = random.Random("teams")
    c = TestClient(create_app(e))
    only_in_a = only_in_b = 0
    for q in QUERIES[:4]:
        a = [d for d, _ in e.search(q, "ltr", 10)]
        b = [d for d, _ in corpus["ix"].search(q, 10)]
        assert a != b
        r = c.get("/search", params={"q": q, "interleave": "ltr,bm25", "k": 10}).json()
        assert r["interleave"] == ["ltr", "bm25"] and r["query_id"]
        docs, teams = team_draft(a, b, 10, rng)
        assert [h["doc_id"] for h in r["hits"]] == docs
        assert [h["team"] for h in r["hits"]] == teams
        for h in r["hits"]:
            assert h["doc_id"] in (a if h["team"] == "a" else b)
            only_in_a += h["team"] == "a" and h["doc_id"] not in b
            only_in_b += h["team"] == "b" and h["doc_id"] not in a
    assert only_in_a > 0 and only_in_b > 0  # the lists really differ in what is shown


# --- FairPairs logging -------------------------------------------------------------


def test_with_fair_pairs_and_a_model_mode_ltr_is_ranked_by_the_model_unlogged(
    corpus, tmp_path
) -> None:
    """FairPairs presents only plain bm25 searches: a mode=ltr search on the
    same server is the model's ranking, with no query_id and nothing logged."""
    path = tmp_path / "m.json"
    model_file(path, [-1.0, 0, 0, 0, 0, 0, 0])
    e = engine(
        corpus, tmp_path, fair_pairs="swap", seed=SEED, ltr=LtrModel.load(path), ltr_path=str(path)
    )
    c = TestClient(create_app(e))
    for q in QUERIES[:4]:
        r = c.get("/search", params={"q": q, "mode": "ltr", "k": 10}).json()
        assert r["mode"] == "ltr" and r["query_id"] is None and r["interleave"] is None
        want = e.search(q, "ltr", 10)
        assert [(h["doc_id"], h["score"]) for h in r["hits"]] == want
        assert [h["doc_id"] for h in r["hits"]] != [d for d, _ in corpus["ix"].search(q, 10)]
    assert (
        not (tmp_path / "clicks.jsonl").exists()
        or not ClickLog(tmp_path / "clicks.jsonl").presentations()
    )
    # the same server still presents a plain bm25 search
    assert c.get("/search", params={"q": QUERIES[0], "k": 10}).json()["query_id"]
    assert len(ClickLog(tmp_path / "clicks.jsonl").presentations()) == 1


def test_fair_pairs_show_the_offline_top_k_one_swap_away_and_log_it(corpus, tmp_path) -> None:
    e = engine(corpus, tmp_path, fair_pairs="swap", seed=SEED)
    c = TestClient(create_app(e))
    rng = random.Random(SEED)
    for q in QUERIES[:4]:
        r = c.get("/search", params={"q": q, "k": 10}).json()
        assert r["query_id"] and r["interleave"] is None and r["mode"] == "bm25"
        offline = corpus["ix"].search(q, 50)[:10]
        shown, pairs = fair_pairs_order([d for d, _ in offline], rng)
        assert [h["doc_id"] for h in r["hits"]] == shown
        assert {h["doc_id"]: h["score"] for h in r["hits"]} == dict(offline)
        assert all(h["team"] is None for h in r["hits"])
        rec, clicked = ClickLog(tmp_path / "clicks.jsonl").presentations()[-1]
        assert clicked == [] and rec["query_id"] == r["query_id"]
        assert rec["docs"] == shown and rec["pairs"] == [list(p) for p in pairs]
        _, feats = e.ltr_pool(q)
        assert rec["features"] == [feats[d].tolist() for d in shown]
        assert rec["feature_set"] == "lexical" and rec["ranker"] == "bm25"
        # nothing in the record names a user
        assert set(rec) == {
            "kind",
            "query_id",
            "ts",
            "query",
            "ranker",
            "docs",
            "pairs",
            "feature_set",
            "features",
        }


def test_a_click_on_a_swapped_pair_round_trips_as_one_vote(corpus, tmp_path) -> None:
    e = engine(corpus, tmp_path, fair_pairs="swap", seed=SEED)
    c = TestClient(create_app(e))
    want = []
    for q in QUERIES[:4]:
        r = c.get("/search", params={"q": q}).json()
        rec, _ = ClickLog(tmp_path / "clicks.jsonl").presentations()[-1]
        up, lo = rec["pairs"][0]
        shown = rec["docs"]
        # a click on the lower result of the first pair, and on the upper of the second
        assert c.post("/click", json={"query_id": r["query_id"], "doc_id": shown[lo]}).status_code
        if len(rec["pairs"]) > 1:
            c.post("/click", json={"query_id": r["query_id"], "doc_id": shown[rec["pairs"][1][0]]})
        votes = fair_pair_votes(
            shown,
            [tuple(p) for p in rec["pairs"]],
            {shown[lo]} | ({shown[rec["pairs"][1][0]]} if len(rec["pairs"]) > 1 else set()),
        )
        assert votes == [(shown[lo], shown[up])]
        f = dict(zip(shown, rec["features"], strict=True))
        want.append(np.array(f[shown[lo]]) - np.array(f[shown[up]]))
    diffs, info = log_pairs(tmp_path / "clicks.jsonl", "fair_pairs")
    assert info["presentations"] == 4 and info["pairs"] == 4 and info["with_pairs"] == 4
    assert np.array_equal(diffs, np.array(want))
    # a click on another query id is no vote
    c.post("/click", json={"query_id": "nope", "doc_id": "d1"})
    assert log_pairs(tmp_path / "clicks.jsonl")[1]["pairs"] == 4
    ranker, info = train_from_log(tmp_path / "clicks.jsonl")
    assert info["pairs"] == 4 and info["log_sha256"] and not np.all(ranker.w == 0)


def test_unswapped_logging_shows_the_ranked_list_and_feeds_skip_above(corpus, tmp_path) -> None:
    e = engine(corpus, tmp_path, fair_pairs="unswapped", seed=SEED)
    c = TestClient(create_app(e))
    r = c.get("/search", params={"q": QUERIES[0]}).json()
    assert [h["doc_id"] for h in r["hits"]] == [d for d, _ in corpus["ix"].search(QUERIES[0], 10)]
    shown = [h["doc_id"] for h in r["hits"]]
    c.post("/click", json={"query_id": r["query_id"], "doc_id": shown[3]})
    assert log_pairs(tmp_path / "clicks.jsonl", "fair_pairs")[1]["pairs"] == 0
    diffs, info = log_pairs(tmp_path / "clicks.jsonl", "skip_above")
    assert info["pairs"] == 3 and info["with_pairs"] == 0 and len(diffs) == 3
    assert e.rng.random() == random.Random(SEED).random()  # no coin was drawn


def test_interleave_and_coordinator_requests_take_precedence(corpus, tmp_path) -> None:
    e = engine(corpus, tmp_path, fair_pairs="swap", seed=SEED)
    c = TestClient(create_app(e))
    log = ClickLog(tmp_path / "clicks.jsonl")
    r = c.get("/search", params={"q": QUERIES[0], "interleave": "bm25,bm25"}).json()
    assert r["interleave"] == ["bm25", "bm25"] and all(h["team"] for h in r["hits"])
    assert log.presentations() == [] and log.evaluate().queries == 1
    st = json.dumps({"num_docs": 48, "total_len": 600, "df": {}})
    for params in ({"stats": st}, {"gen": e.generation()}, {"k": 51}):
        r = c.get("/search", params={"q": QUERIES[0], **params})
        assert r.status_code == 200 and r.json()["query_id"] is None
    assert log.presentations() == []
    assert c.get("/search", params={"q": QUERIES[0], "k": 50}).json()["query_id"]


def test_the_server_features_are_ltr_sims(corpus, tmp_path) -> None:
    """ltr_sim's prepare: lists from BM25 and BM25 with b = 0 (top 50 by
    search_batch), titles from the corpus, lengths in words of iter_corpus."""
    e = engine(corpus, tmp_path, fair_pairs="swap")
    titles = {}
    with (corpus["dir"] / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            titles[row["_id"]] = row.get("title") or ""
    lengths = {i: len(t.split()) for i, t in corpus["docs"].items()}
    a = corpus["ix"].search_batch(QUERIES, k=50)
    b = corpus["ix0"].search_batch(QUERIES, k=50)
    for q, la, lb in zip(QUERIES, a, b, strict=True):
        want = candidates(q, {"bm25": la, "bm25_b0": lb}, titles, lengths, 50)
        ranked, feats = e.ltr_pool(q)
        assert ranked == la
        assert list(feats) == [c.doc_id for c in want]
        for c in want:
            assert np.array_equal(feats[c.doc_id], c.features)


class FakeEncoder:
    """Bag-of-words vectors, so a dense list means something without a model."""

    def encode(self, texts, batch_size: int = 128, query: bool = False) -> np.ndarray:
        import zlib

        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % 32] += 1.0
            out[i] /= np.linalg.norm(out[i]) or 1.0
        return out


def test_the_dense_features_are_an_exact_search(corpus, tmp_path) -> None:
    """With ``ltr_features="dense"`` the pool adds the exact top 50 by cosine
    (ltr_sim's ``exact_top``), up to float32 rounding of the score. Scores
    within that rounding (``TIE``) are a tie: the engine's distance kernel
    (AVX2/AVX-512 with fused multiply-adds on x86) and numpy's matrix product
    sum in different orders, so a tied document's dense rank, and which tied
    documents make the cut at 50, may differ inside its tie group and nowhere
    else."""
    from search_engine import Hnsw
    from search_engine.bench.ltr_sim import exact_top

    ids = list(corpus["docs"])
    enc = FakeEncoder()
    emb = enc.encode([corpus["docs"][i] for i in ids])
    e = engine(
        corpus,
        tmp_path,
        dense=Hnsw(emb),
        dense_ids=ids,
        encoder=enc,
        fair_pairs="swap",
        ltr_features="dense",
    )
    assert e.ltr_feature_set == "dense"
    titles = {
        i: json.loads(x)["title"]
        for i, x in zip(ids, (corpus["dir"] / "corpus.jsonl").read_text().splitlines(), strict=True)
    }
    lengths = {i: len(t.split()) for i, t in corpus["docs"].items()}
    qemb = enc.encode(QUERIES, query=True)
    tops = exact_top(emb, qemb, 50)
    fulls = exact_top(emb, qemb, len(emb))
    tie = 1e-6
    exact = [0, 1, 2, 5, 6]
    for q, top, full in zip(QUERIES, tops, fulls, strict=True):
        lists = {
            "bm25": corpus["ix"].search(q, 50),
            "bm25_b0": corpus["ix0"].search(q, 50),
            "dense": [(ids[j], s) for j, s in top],
        }
        want = candidates(q, lists, titles, lengths, 50)
        _, feats = e.ltr_pool(q)
        score = {ids[j]: s for j, s in full}
        rank = {ids[j]: r for r, (j, _) in enumerate(full, 1)}
        near_cut = {d for d, s in score.items() if abs(s - top[-1][1]) <= tie}
        assert set(feats) ^ {c.doc_id for c in want} <= near_cut
        for c in want:
            if c.doc_id not in feats:
                continue
            got = feats[c.doc_id]
            assert got[exact] == pytest.approx(c.features[exact], abs=1e-6)
            group = [rank[d] for d, s in score.items() if abs(s - score[c.doc_id]) <= tie]
            allowed = [1 / r if r <= 50 else 0.0 for r in range(min(group), max(group) + 1)]
            assert min(abs(got[4] - a) for a in allowed) <= 1e-12, (c.doc_id, got[4], group)
            if got[4] > 0:
                assert got[3] == pytest.approx(score[c.doc_id], abs=1e-6)
            else:
                assert got[3] == 0.0 and c.doc_id in near_cut | {d for d in score if rank[d] > 50}
        assert any(feats[c.doc_id][3] > 0 for c in want if c.doc_id in feats)


# --- the model ---------------------------------------------------------------------


def test_the_model_file_round_trips_and_serves_as_mode_ltr(corpus, tmp_path) -> None:
    w = [0.2, 1.5, -0.3, 0.0, 0.0, 2.0, -0.5]
    sha = model_file(tmp_path / "m.json", w)
    m = LtrModel.load(tmp_path / "m.json")
    assert m.weights == tuple(w) and m.sha256 == sha and m.feature_set == "lexical"
    body = json.loads((tmp_path / "m.json").read_text())
    assert body["format"] == MODEL_FORMAT and body["features"] == list(FEATURES)
    e = engine(corpus, tmp_path, ltr=m, ltr_path=str(tmp_path / "m.json"))
    c = TestClient(create_app(e))
    assert "ltr" in c.get("/health").json()["modes"]
    assert c.get("/health").json()["ltr"]["model_sha256"] == sha
    for q in QUERIES:
        _, feats = e.ltr_pool(q)
        from search_engine.ltr import Candidate

        want = LinearRanker(np.array(w)).score([Candidate(d, f) for d, f in feats.items()])[:10]
        r = c.get("/search", params={"q": q, "mode": "ltr"}).json()
        assert [(h["doc_id"], h["score"]) for h in r["hits"]] == want
        r = c.get("/search", params={"q": q, "interleave": "ltr,bm25"}).json()
        assert r["interleave"] == ["ltr", "bm25"]
    assert c.get("/interleaving", params={"ranker_a": "ltr"}).json()["queries"] == len(QUERIES)


@pytest.mark.parametrize(
    "edit, problem",
    [
        (lambda b: b.update(format="other"), "not a se-ltr-linear/1"),
        (lambda b: b.update(features=list(reversed(FEATURES))), "features"),
        (lambda b: b.update(weights=[0.0] * 6), "weights"),
        (lambda b: b["weights"].__setitem__(2, float("nan")), "weights"),
        (lambda b: b.update(feature_set="sparse"), "feature set"),
        (lambda b: b.update(pool=10), "pool"),
    ],
)
def test_a_bad_model_file_is_refused(tmp_path, edit, problem) -> None:
    model_file(tmp_path / "m.json", [1, 0, 0, 0, 0, 0, 0])
    body = json.loads((tmp_path / "m.json").read_text())
    edit(body)
    (tmp_path / "m.json").write_text(json.dumps(body))
    with pytest.raises(ValueError, match=problem):
        LtrModel.load(tmp_path / "m.json")


def test_the_train_command_refuses_a_log_with_nothing_to_train_from(tmp_path, capsys) -> None:
    from search_engine import ltr

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    only = ClickLog(tmp_path / "impressions.jsonl")
    only.log_impression("q", "bm25", "bm25", ["d1"], ["a"])
    for log in (empty, tmp_path / "impressions.jsonl"):
        out = tmp_path / f"{log.stem}.model.json"
        with pytest.raises(SystemExit, match="no presentations to train from"):
            ltr.main(["train", str(log), "--out", str(out)])
        assert not out.exists()
    # one presentation with a click is enough: the model it writes loads
    log = ClickLog(tmp_path / "one.jsonl")
    feats = [[1.0, 0, 0, 0, 0, 0, 0], [0.0, 1, 0, 0, 0, 0, 0]]
    qid = log.log_presentation("q", "bm25", ["d1", "d2"], [(0, 1)], "lexical", feats)
    log.log_click(qid, "d2")
    ltr.main(["train", str(tmp_path / "one.jsonl"), "--out", str(tmp_path / "one.model.json")])
    printed = json.loads(capsys.readouterr().out)
    assert printed["presentations"] == 1 and printed["clicks"] == 1
    assert LtrModel.load(tmp_path / "one.model.json").sha256 == printed["sha256"]


def test_a_dense_model_needs_a_dense_server(corpus, tmp_path) -> None:
    model_file(tmp_path / "m.json", [1, 0, 0, 1, 0, 0, 0], "dense")
    with pytest.raises(ValueError, match="trained on 'dense'"):
        engine(corpus, tmp_path, ltr=LtrModel.load(tmp_path / "m.json"))
    with pytest.raises(ValueError, match="needs SE_DENSE_INDEX"):
        engine(corpus, tmp_path, fair_pairs="swap", ltr_features="dense")
    with pytest.raises(ValueError, match="static lexical index"):
        Engine(lexical=corpus["ix"], fair_pairs="swap", clicks=ClickLog(tmp_path / "c.jsonl"))
    with pytest.raises(ValueError, match="click log"):
        engine(corpus, tmp_path, fair_pairs="swap", clicks=None)


def test_reload_swaps_a_good_file_and_keeps_the_old_model_on_a_bad_one(corpus, tmp_path) -> None:
    path = tmp_path / "m.json"
    sha_a = model_file(path, [1, 0, 0, 0, 0, 0, 0])
    e = engine(corpus, tmp_path, ltr=LtrModel.load(path), ltr_path=str(path))
    c = TestClient(create_app(e))
    sha_b = model_file(path, [0, 0, 0, 0, 0, 1, 1])
    r = c.post("/ltr/reload").json()
    assert r["model_sha256"] == sha_b != sha_a and r["reloads"] == 1
    path.write_text("{")
    r = c.post("/ltr/reload")
    assert r.status_code == 400 and "not reloaded" in r.json()["detail"]
    assert c.get("/health").json()["ltr"]["model_sha256"] == sha_b
    model_file(path, [1, 0, 0, 1, 0, 0, 0], "dense")
    assert c.post("/ltr/reload").status_code == 400
    assert e.ltr is not None and e.ltr.sha256 == sha_b
    no_model = TestClient(create_app(engine(corpus, tmp_path, fair_pairs="swap")))
    assert no_model.post("/ltr/reload").status_code == 404  # no model, no reload path


def test_reload_under_concurrent_searches_serves_one_whole_model(corpus, tmp_path) -> None:
    """Searches running while the model is swapped back and forth each rank
    with one model or the other, never a mix, and none fails."""
    path = tmp_path / "m.json"
    wa, wb = [1.0, 0, 0, 0, 0, 0, 0], [-1.0, 0, 0, 0, 0, 0, 0.5]
    model_file(path, wa)
    e = engine(corpus, tmp_path, ltr=LtrModel.load(path), ltr_path=str(path))
    want = {}
    for q in QUERIES:
        e.ltr = LtrModel(tuple(wa), "lexical", "a")
        a = e.search(q, "ltr", 10)
        e.ltr = LtrModel(tuple(wb), "lexical", "b")
        want[q] = (a, e.search(q, "ltr", 10))
        assert want[q][0] != want[q][1] or q == "nothing"
    e.reload_ltr()
    stop = threading.Event()
    seen: dict[str, set[int]] = {q: set() for q in QUERIES}
    errors: list[BaseException] = []

    def searcher(i: int) -> None:
        try:
            while not stop.is_set():
                q = QUERIES[i % len(QUERIES)]
                got = e.search(q, "ltr", 10)
                assert got in want[q], (q, got)
                seen[q].add(want[q].index(got))
                i += 1
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=searcher, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for n in range(60):
        model_file(path, wb if n % 2 == 0 else wa)
        e.reload_ltr()
    stop.set()
    for t in threads:
        t.join()
    assert not errors
    assert e.ltr_reloads == 61
    assert seen["topic1 word7"] == {0, 1}  # both models served during the swaps


# --- public mode -------------------------------------------------------------------


def test_public_mode_keeps_its_limits_with_fair_pairs_and_a_model(corpus, tmp_path) -> None:
    path = tmp_path / "m.json"
    model_file(path, [1, 0, 0, 0, 0, 0, 0])
    e = engine(
        corpus,
        tmp_path,
        fair_pairs="swap",
        ltr=LtrModel.load(path),
        ltr_path=str(path),
        interleave=["ltr", "bm25"],
    )
    c = TestClient(create_app(e, public=PublicLimits(max_click_log_bytes=4000)))
    r = c.get("/search", params={"q": QUERIES[0]})
    assert r.status_code == 200 and r.json()["query_id"]
    assert c.post("/ltr/reload").status_code == 404
    assert c.get("/interleaving").status_code == 404
    assert c.get("/search", params={"q": QUERIES[0], "k": 51}).status_code == 400
    assert c.get("/search", params={"q": QUERIES[0], "interleave": "bm25,bm25"}).status_code == 400
    assert c.get("/search", params={"q": QUERIES[0], "interleave": "ltr,bm25"}).status_code == 200
    assert c.get("/search", params={"q": QUERIES[0], "mode": "ltr"}).status_code == 200
    while (tmp_path / "clicks.jsonl").stat().st_size <= 4000:
        c.get("/search", params={"q": QUERIES[1]})
    n = len(ClickLog(tmp_path / "clicks.jsonl").presentations())
    r = c.get("/search", params={"q": QUERIES[1]})
    # over the cap: the search still answers, as ranked, and nothing is logged
    assert r.status_code == 200 and r.json()["query_id"] is None
    assert [h["doc_id"] for h in r.json()["hits"]] == [
        d for d, _ in corpus["ix"].search(QUERIES[1], 10)
    ]
    assert len(ClickLog(tmp_path / "clicks.jsonl").presentations()) == n
    assert c.post("/click", json={"query_id": "x", "doc_id": "d1"}).status_code == 503


@pytest.mark.parametrize(
    "env, problem",
    [
        ({"SE_FAIRPAIRS": "yes"}, "SE_FAIRPAIRS: expected"),
        ({"SE_FAIRPAIRS": "1", "SE_DOCS": "d"}, "needs SE_LEXICAL_INDEX"),
        ({"SE_FAIRPAIRS": "1", "SE_LEXICAL_INDEX": "i"}, "needs SE_DOCS"),
        ({"SE_FAIRPAIRS": "1", "SE_LEXICAL_INDEX": "i", "SE_DOCS": "d"}, "needs SE_CLICK_LOG"),
        ({"SE_LTR_MODEL": "m", "SE_LIVE_INDEX": "l"}, "not SE_LIVE_INDEX"),
        ({"SE_LTR_FEATURES": "sparse"}, "SE_LTR_FEATURES"),
    ],
)
def test_bad_settings_stop_the_start(monkeypatch, env, problem) -> None:
    for k in ("SE_FAIRPAIRS", "SE_LTR_MODEL", "SE_LTR_FEATURES", "SE_LIVE_INDEX", "SE_DOCS"):
        monkeypatch.delenv(k, raising=False)
    for k in ("SE_LEXICAL_INDEX", "SE_CLICK_LOG"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=problem):
        ltr_config()
    with pytest.raises(ValueError, match=problem), TestClient(create_app()):
        pass


def test_unset_settings_are_off(monkeypatch) -> None:
    for k in ("SE_FAIRPAIRS", "SE_LTR_MODEL", "SE_LTR_FEATURES"):
        monkeypatch.delenv(k, raising=False)
    assert ltr_config() == (None, None, "auto")
    monkeypatch.setenv("SE_FAIRPAIRS", "0")
    assert ltr_config()[0] is None


def test_with_the_flags_off_no_second_index_is_loaded(corpus, tmp_path, monkeypatch) -> None:
    """The b = 0 copy of the index (the bm25_b0 feature) is loaded only for
    FairPairs or a model; with the flags off the engine is as before."""
    for k in ("SE_FAIRPAIRS", "SE_LTR_MODEL", "SE_LTR_FEATURES", "SE_LIVE_INDEX"):
        monkeypatch.delenv(k, raising=False)
    for k in ("SE_DENSE_INDEX", "SE_SPELLER", "SE_AUTOCOMPLETE", "SE_INTERLEAVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SE_LEXICAL_INDEX", str(corpus["index"]))
    monkeypatch.setenv("SE_DOCS", str(corpus["dir"] / "corpus.jsonl"))
    monkeypatch.setenv("SE_CLICK_LOG", str(tmp_path / "c.jsonl"))
    e = Engine.from_env()
    assert e.lexical_b0 is None and e.ltr is None and e.fair_pairs is None
    monkeypatch.setenv("SE_FAIRPAIRS", "1")
    e = Engine.from_env()
    assert e.lexical_b0 is not None and e.fair_pairs == "swap"
    path = tmp_path / "m.json"
    model_file(path, [1.0, 0, 0, 0, 0, 0, 0])
    monkeypatch.setenv("SE_FAIRPAIRS", "0")
    monkeypatch.setenv("SE_LTR_MODEL", str(path))
    e = Engine.from_env()
    assert e.lexical_b0 is not None and e.ltr is not None and e.fair_pairs is None


# --- the harness, end to end over HTTP ---------------------------------------------


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory) -> dict:
    """The command on the tiny dataset: lexical features, two seeds, the
    first also in process; real serve processes on free ports."""
    base = tmp_path_factory.mktemp("served")
    data = base / "beir" / "tiny"
    tiny_dataset(data)
    results = base / "results"
    mp = pytest.MonkeyPatch()
    mp.setattr("search_engine.beir.download", lambda name: data)
    mp.setattr("search_engine.bench.util.RESULTS_DIR", results)
    mp.setenv("OUT", str(base / "out"))
    mp.delenv("SE_KEEP_DIR", raising=False)
    saves: list[dict] = []
    real = lsv.persist

    def persist(name, payload, raw):
        path = real(name, payload, raw)
        saves.append(json.loads(path.read_text()))
        return path

    mp.setattr(lsv, "persist", persist)
    try:
        lsv.main(
            [
                "tiny",
                "--seeds",
                "2",
                "--seed",
                "7",
                "--train-users",
                "60",
                "--test-users",
                "50",
                "--work",
                str(base / "work"),
                "--out",
                "ltr_served_tiny",
            ]
        )
    finally:
        mp.undo()
    return {
        "run": json.loads((results / "ltr_served_tiny.json").read_text()),
        "saves": saves,
        "results": results,
        "work": base / "work" / "tiny",
        "data": data,
        "out": base / "out",
    }


def test_the_tiny_run_answers_every_request_and_matches_in_process(tiny_run) -> None:
    run = tiny_run["run"]
    assert run["scope"].startswith("simulated users")
    assert run["click_model"] == {
        "cascade": True,
        "p_click_relevant": 0.7,
        "p_click_nonrelevant": 0.05,
        "p_stop": 0.5,
        "relevance": "BEIR qrels, read by the simulated users only",
    }
    assert [r["seed"] for r in run["runs"]] == [7, 8]
    for r in run["runs"]:
        assert set(r["log"]) == {"fair_pairs", "skip_above"}
        assert set(r["test"]) == {"null", "fair_pairs", "skip_above"}
        for rule, p in r["log"].items():
            assert p["errors"] == 0 and p["sessions"] == 60
            assert p["requests"] == 60 + p["clicks_sent"]
            assert p["training"]["clicks"] == p["clicks_sent"] > 0
            assert p["training"]["presentations"] == 60
            assert p["training"]["pairs"] > 0
            assert p["training"]["with_pairs"] == (60 if rule == "fair_pairs" else 0)
        for arm, t in r["test"].items():
            assert t["errors"] == 0 and t["sessions"] == 50
            assert t["interleaving"]["queries"] == 50
            assert t["interleaving"]["clicks"] == t["clicks_sent"]
            assert t["model_sha256_file"] == t["model_sha256_served"]
            assert (t["model"] is None) == (arm == "null")
    first = run["runs"][0]["in_process"]
    assert first == {
        "count_mismatches": 0,
        "max_abs_weight_diff": 0.0,
        "query_win_mismatches": 0,
        "mismatches": 0,
    }
    assert "in_process" not in run["runs"][1]
    assert run["summary"]["errors"] == 0 and run["summary"]["requests"] > 600


def test_the_tiny_run_saves_after_every_phase_and_copies_to_out(tiny_run) -> None:
    phases = [
        (len(s["runs"]), len(s["runs"][-1].get("log", {})) + len(s["runs"][-1].get("test", {})))
        for s in tiny_run["saves"]
        if s["runs"] and s["runs"][-1]
    ]
    # seed 7: 2 logging phases, 3 test arms, then the in-process twin; seed 8 without it
    seed7 = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 5)]
    seed8 = [(2, 1), (2, 2), (2, 3), (2, 4), (2, 5)]
    # and one last save that marks the run done
    assert phases == seed7 + seed8 + [(2, 5)]
    assert tiny_run["saves"][-2]["phase"] == "running" and tiny_run["saves"][-1]["phase"] == "done"
    assert (tiny_run["out"] / "ltr_served_tiny.json").exists()
    assert (tiny_run["out"] / "ltr_served_tiny_raw.json.gz").exists()


def test_training_queries_and_test_queries_stay_apart(tiny_run) -> None:
    run, work, data = tiny_run["run"], tiny_run["work"], tiny_run["data"]
    assert run["data"]["tiny"]["train_test_overlap"] == 0
    assert run["data"]["tiny"]["train_test_shared_ids"] == 0
    lines = (data / "queries.jsonl").read_text().splitlines()
    queries = {json.loads(x)["_id"]: json.loads(x)["text"] for x in lines}
    train = {queries[f"q{i}"] for i in range(12)}
    test = {queries[f"q{i}"] for i in range(12, 20)}
    for rule in ("fair_pairs", "skip_above"):
        logged = {r["query"] for r, _ in ClickLog(work / f"clicks-7-{rule}.jsonl").presentations()}
        assert logged and logged <= train
    for arm in ("null", "fair_pairs", "skip_above"):
        lines = (work / f"clicks-7-test-{arm}.jsonl").read_text().splitlines()
        shown = {json.loads(x)["query"] for x in lines if json.loads(x)["kind"] == "impression"}
        assert shown and shown <= test
        assert ClickLog(work / f"clicks-7-test-{arm}.jsonl").presentations() == []


def test_training_and_its_features_never_read_the_qrels(tiny_run, monkeypatch) -> None:
    """The model is the same with the qrels gone and their loader broken, and
    the logged features are what a server over the same files computes while
    the qrels say something else entirely."""
    import search_engine.beir as beir

    work, data = tiny_run["work"], tiny_run["data"]
    run = tiny_run["run"]["runs"][0]
    saved = {p: p.read_text() for p in (data / "qrels").iterdir()}
    try:
        for p in saved:
            p.unlink()

        def no_qrels(*a, **k):
            raise AssertionError("training read the qrels")

        monkeypatch.setattr(beir, "load_qrels", no_qrels)
        monkeypatch.setattr(beir, "judged_queries", no_qrels)
        for rule in ("fair_pairs", "skip_above"):
            log = work / f"clicks-7-{rule}.jsonl"
            ranker, info = train_from_log(log, rule)
            want = [run["log"][rule]["weights"][f] for f in FEATURES]
            assert ranker.w.tolist() == want
            assert info["pairs"] == run["log"][rule]["training"]["pairs"]
        # poisoned qrels: every query judges a different document relevant
        (data / "qrels").rmdir()
        write_beir(
            data.parent / "poison",
            {},
            [(f"q{i}", f"d{47 - i}") for i in range(12)],
            [(f"q{i}", f"d{47 - i}") for i in range(12, 20)],
            {},
        )
        e = Engine(
            lexical=InvertedIndex.load(str(work / "lexical.idx")),
            lexical_b0=InvertedIndex.load(str(work / "lexical.idx"), 0.9, 0.0),
            docs=DocStore(work / "docs.jsonl"),
            fair_pairs="swap",
            clicks=ClickLog(work / "unused.jsonl"),
        )
        for rec, _ in ClickLog(work / "clicks-7-fair_pairs.jsonl").presentations():
            _, feats = e.ltr_pool(rec["query"])
            assert rec["features"] == [feats[d].tolist() for d in rec["docs"]]
    finally:
        (data / "qrels").mkdir(exist_ok=True)
        for p, text in saved.items():
            p.write_text(text)


def test_the_logged_features_match_an_independent_recompute(tiny_run) -> None:
    """Every logged feature vector, both seeds and both logs, recomputed with
    nothing the harness or the server wrote: the BEIR corpus indexed afresh,
    ltr_sim's ``candidates`` over plain ``search_batch`` lists. A server that
    let anything qrels-derived into a feature would differ here."""
    data, work = tiny_run["data"], tiny_run["work"]
    docs = dict(iter_corpus(data))
    ix, ix0 = InvertedIndex(0.9, 0.4), InvertedIndex(0.9, 0.0)
    for i, t in docs.items():
        ix.add(i, t)
        ix0.add(i, t)
    ix.build()
    ix0.build()
    titles = {}
    with (data / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            titles[row["_id"]] = row.get("title") or ""
    lengths = {i: len(t.split()) for i, t in docs.items()}
    checked = 0
    for seed in (7, 8):
        for rule in ("fair_pairs", "skip_above"):
            recs = ClickLog(work / f"clicks-{seed}-{rule}.jsonl").presentations()
            assert len(recs) == 60
            for rec, _ in recs:
                q = rec["query"]
                (la,), (lb,) = ix.search_batch([q], k=50), ix0.search_batch([q], k=50)
                want = {
                    c.doc_id: c.features.tolist()
                    for c in candidates(q, {"bm25": la, "bm25_b0": lb}, titles, lengths, 50)
                }
                assert rec["docs"] == [d for d, _ in la][: len(rec["docs"])] or rule == "fair_pairs"
                assert rec["features"] == [want[d] for d in rec["docs"]]
                checked += 1
    assert checked == 240


def test_the_harness_writes_only_these_files(tiny_run) -> None:
    """Nothing else lands beside the index and logs (a qrels-derived file in
    the work directory would show here)."""
    work = tiny_run["work"]
    got = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())
    want = sorted(
        ["docs.jsonl", "docs.jsonl.ids", "lexical.idx"]  # .ids: DocStore's offsets
        + [
            f"{kind}-{seed}-{name}.{ext}"
            for seed in (7, 8)
            for kind, name, ext in [
                ("clicks", "fair_pairs", "jsonl"),
                ("clicks", "skip_above", "jsonl"),
                ("clicks", "test-null", "jsonl"),
                ("clicks", "test-fair_pairs", "jsonl"),
                ("clicks", "test-skip_above", "jsonl"),
                ("model", "fair_pairs", "json"),
                ("model", "skip_above", "json"),
            ]
        ]
    )
    assert got == want, (sorted(set(got) - set(want)), sorted(set(want) - set(got)))


def test_a_server_is_never_given_a_qrels_path() -> None:
    world = {"env": {"SE_LEXICAL_INDEX": "/x/lexical.idx"}}
    assert lsv.server_env(world, SE_CLICK_LOG="/x/c.jsonl")["SE_CLICK_LOG"] == "/x/c.jsonl"
    with pytest.raises(ValueError, match="qrels"):
        lsv.server_env(world, SE_DOCS="/data/scifact/qrels/test.tsv")


def test_compare_catches_any_difference_from_in_process() -> None:
    served = {
        "log": {
            r: {"clicks_sent": 5, "training": {"pairs": 2}, "weights": dict.fromkeys(FEATURES, 0.5)}
            for r in lsv.RULES
        }
    }
    wins = {arm: {"q1": [1, 0], "q2": [0, 0]} for arm in lsv.ARMS}
    tw = {
        "log": {r: {"clicks": 5, "pairs": 2, "weights": [0.5] * len(FEATURES)} for r in lsv.RULES},
        "test": copy.deepcopy(wins),
    }
    assert lsv.compare(served, wins, tw)["mismatches"] == 0
    for change in (
        lambda t: t["log"]["fair_pairs"].update(clicks=6),
        lambda t: t["log"]["skip_above"].update(pairs=3),
        lambda t: t["log"]["fair_pairs"]["weights"].__setitem__(3, 0.5 + 1e-15),
        lambda t: t["test"]["null"].update(q1=[0, 1]),
        lambda t: t["test"]["fair_pairs"].update(q3=[0, 0]),
        lambda t: t["test"]["skip_above"].pop("q2"),
    ):
        bad = copy.deepcopy(tw)
        change(bad)
        assert lsv.compare(served, wins, bad)["mismatches"] >= 1, change


def tiny_prediction(tmp_path: Path) -> Path:
    """The frozen prediction with the tiny run's command in place of the two
    jobs (the claims and bounds stay the frozen ones)."""
    pred = json.loads((RESULTS / "ltr_served_prediction.json").read_text())
    pred["run"]["command"] = [
        "uv run --no-sync python -m search_engine.bench.ltr_served tiny --seeds 2 --seed 7 "
        "--train-users 60 --test-users 50 --out ltr_served_tiny"
    ]
    path = tmp_path / "tiny_prediction.json"
    path.write_text(json.dumps(pred))
    return path


def test_the_tiny_run_records_its_commit_options_and_end(tiny_run) -> None:
    from search_engine.bench.util import run_commit

    run = tiny_run["run"]
    want = run_commit()
    assert run["commit"] == want["commit"] and run["commit_source"] == want["commit_source"]
    assert run["commit_dirty"] in (True, False) and run["phase"] == "done"
    assert run["config"] == {
        "datasets": ["tiny"],
        "dense": None,
        "device": "cpu",
        "seeds": 2,
        "seed": 7,
        "twin_seeds": 1,
        "train_users": 60,
        "test_users": 50,
        "p_click": 0.7,
        "p_noise": 0.05,
        "p_stop": 0.5,
        "limit": None,
        "out": "ltr_served_tiny",
    }
    # recorded at setup: the first save already carries it
    assert tiny_run["saves"][0]["commit"] == want["commit"]
    assert tiny_run["saves"][0]["commit_dirty"] == run["commit_dirty"]
    # every save before the end says so
    assert {s["phase"] for s in tiny_run["saves"][:-1]} <= {"setup", "running"}
    assert tiny_run["saves"][-1]["phase"] == "done"


def test_the_scorer_reads_the_tiny_run(tiny_run, tmp_path) -> None:
    pred = tiny_prediction(tmp_path)
    head = tiny_run["run"]["commit"]
    out = lsv.outcome("ltr_served_tiny", pred, tiny_run["results"], head)
    claims = {c["id"]: c for c in out["claims"]}
    assert list(claims) == [c[0] for c in lsv.CLAIMS] and out["of"] == len(lsv.CLAIMS)
    assert out["config_check"] == [] and out["missing"] == []
    # valid exactly when the checkout was clean (in CI it is)
    assert out["counts"] is (tiny_run["run"]["commit_dirty"] is False)
    for cid in ("split_disjoint", "zero_errors", "served_model_is_trained"):
        assert claims[cid]["value"] == 0 and claims[cid]["held"]
    assert claims["served_equals_in_process"]["value"] == 0
    assert claims["served_equals_in_process"]["held"]
    # the tiny dataset has no committed reference and is neither scifact nor nfcorpus
    for cid in ("offline_is_published_bm25", "near_sim_nfcorpus", "near_sim_scifact"):
        assert claims[cid]["value"] is None and claims[cid]["held"] is None
        assert cid in out["not_called"] and cid not in out["missed"]
    # so the row, which reads both near_sim claims, is not called
    assert out["row_decision"]["met"] is None
    for cid in ("null_centred", "null_intervals", "skip_above_reverses", "ndcg_gain"):
        assert claims[cid]["value"] is not None


# --- the harness's own checks ----------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_world(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("world")
    data = base / "beir" / "tiny"
    tiny_dataset(data)
    mp = pytest.MonkeyPatch()
    mp.setattr("search_engine.beir.download", lambda name: data)
    try:
        args = lsv.argparse.Namespace(limit=None, work=str(base / "work"), device="cpu")
        return lsv.prepare("tiny", args)
    finally:
        mp.undo()


CLICK = {"p_click": 0.7, "p_noise": 0.05, "p_stop": 0.5}


def test_a_search_answered_without_a_presentation_is_an_error(tiny_world, monkeypatch) -> None:
    monkeypatch.setitem(lsv.FAIRPAIRS_FLAG, "fair_pairs", "0")  # the server logs nothing
    row = lsv.log_phase(tiny_world, 7, "fair_pairs", 20, CLICK, tiny_world["work"])
    assert row["requests"] == 20 and row["errors"] == 20 and row["clicks_sent"] == 0
    assert row["model_sha256"] is None and row["training"]["presentations"] == 0


def spoil_search_answers(monkeypatch, how: str) -> None:
    """Every /search answer arrives as a 200 without its query_id, or as an
    interleaving of another pair."""
    real = lsv.Client.call

    def call(self, method, path, body=None):
        r = real(self, method, path, body)
        if path.startswith("/search") and r is not None:
            if how == "no_query_id":
                r["query_id"] = None
            else:
                r["interleave"] = ["dense", "bm25"]
        return r

    monkeypatch.setattr(lsv.Client, "call", call)


@pytest.mark.parametrize("how", ["no_query_id", "other_pair"])
@pytest.mark.parametrize("phase", ["log", "test"])
def test_an_answer_that_is_not_the_phases_is_an_error(tiny_world, monkeypatch, phase, how) -> None:
    spoil_search_answers(monkeypatch, how)
    if phase == "log":
        row = lsv.log_phase(tiny_world, 7, "fair_pairs", 20, CLICK, tiny_world["work"])
    else:
        row, wins = lsv.test_phase(tiny_world, 7, "null", 20, CLICK, tiny_world["work"], None)
        assert wins == {}
    assert row["errors"] == 20 and row["clicks_sent"] == 0


def test_the_client_counts_any_answer_but_a_200_as_an_error(tiny_world) -> None:
    env = lsv.server_env(tiny_world)
    with lsv.serve(env) as port:
        c = lsv.Client(port)
        assert c.call("GET", "/search?q=topic1") is not None
        assert c.call("GET", "/search?q=topic1&k=0") is None  # 400
        assert c.call("GET", "/search?q=topic1&mode=nope") is None  # 422
        assert c.call("GET", "/nope") is None  # 404
        assert (c.requests, c.errors) == (4, 3)
        c.close()


def test_the_harness_stops_when_the_server_counts_other_wins(tiny_world, monkeypatch) -> None:
    real = lsv.Client.call

    def call(self, method, path, body=None):
        r = real(self, method, path, body)
        if path.startswith("/interleaving") and r is not None:
            r["wins_a"] += 1
        return r

    monkeypatch.setattr(lsv.Client, "call", call)
    with pytest.raises(RuntimeError, match="the harness counted"):
        lsv.test_phase(tiny_world, 7, "null", 20, CLICK, tiny_world["work"], None)


def test_a_log_that_mixes_feature_sets_is_refused(tmp_path) -> None:
    log = ClickLog(tmp_path / "c.jsonl")
    row = [[0.0] * len(FEATURES)] * 2
    log.log_presentation("a", "bm25", ["d1", "d2"], [(0, 1)], "lexical", row)
    log.log_presentation("b", "bm25", ["d1", "d2"], [(0, 1)], "dense", row)
    with pytest.raises(ValueError, match="mixes feature sets"):
        log_pairs(tmp_path / "c.jsonl")
    bad = ClickLog(tmp_path / "bad.jsonl")
    bad.log_presentation("a", "bm25", ["d1", "d2"], [(0, 1)], "lexical", [[0.0] * 3] * 2)
    with pytest.raises(ValueError, match="features do not match"):
        log_pairs(tmp_path / "bad.jsonl")
