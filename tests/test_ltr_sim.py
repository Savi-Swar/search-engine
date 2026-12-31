"""The click-trained ranker's harness: skip-above pairs reverse the ranker that
wrote the log and FairPairs do not, the null control is the offline ranker
against itself and sits at one half, a seed reproduces, training sees only
train queries, and the scorer reads the summary the way the prediction says."""

import argparse
import copy
import gzip
import json
import math
import random
import statistics
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

import search_engine.bench.ltr_sim as ls
from search_engine.bench.ltr_sim import (
    CLAIMS,
    FEATURE_SETS,
    PAIRS,
    PROSE,
    by_query_interval,
    claim_values,
    exact_top,
    interleave,
    load_split,
    ndcg,
    null_control,
    run_unit,
    score,
    spread,
    stream,
    summary,
    traffic,
    train,
    training_pairs,
    visits_for,
)
from search_engine.ltr import FEATURES, Candidate

RESULTS = Path(__file__).resolve().parents[1] / "results"
CLICK = {"p_click": 0.7, "p_noise": 0.05, "p_stop": 0.5}
F = {name: i for i, name in enumerate(FEATURES)}
# where the one relevant candidate sits in the offline order: first more often
# than not, so the offline order is right and a ranker that reverses it is wrong
RANK_WEIGHTS = (0.45, 0.2, 0.1, 0.07, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.005, 0.005)


def toy_world(train_n: int = 150, test_n: int = 120, seed: int = 0) -> dict:
    """Queries with 12 candidates, the offline ranker showing the first 10 in
    order, one of them relevant. ``lexical`` features follow the offline rank
    only; ``dense`` adds a similarity that is high for the relevant one."""
    rng = random.Random(seed)
    world: dict = {
        "name": "toy",
        "train_q": {},
        "train_rel": {},
        "test_q": {},
        "test_rel": {},
        "offline": {},
        "feats": {"lexical": {}, "dense": {}},
        "info": {},
    }
    for i in range(train_n + test_n):
        q = f"q{i}"
        docs = [f"{q}-d{r}" for r in range(12)]
        rel = rng.choices(range(12), RANK_WEIGHTS)[0]
        part = "train" if i < train_n else "test"
        world[f"{part}_q"][q] = f"query {i}"
        world[f"{part}_rel"][q] = {docs[rel]: 1}
        world["offline"][q] = docs[:10]
        sim = [
            0.8 + rng.uniform(-0.1, 0.1) if r == rel else rng.uniform(0.2, 0.7) for r in range(12)
        ]
        order = sorted(range(12), key=lambda r: -sim[r])
        for fs in ("lexical", "dense"):
            cands = []
            for r, d in enumerate(docs):
                f = np.zeros(len(FEATURES))
                f[F["bm25"]] = 1 - r / 20
                f[F["bm25_rr"]] = f[F["bm25_b0_rr"]] = 1 / (r + 1)
                f[F["log_len"]] = 0.5
                if fs == "dense":
                    f[F["dense"]] = sim[r]
                    f[F["dense_rr"]] = 1 / (order.index(r) + 1)
                cands.append(Candidate(d, f))
            world["feats"][fs][q] = cands
    return world


def toy_args(**over) -> argparse.Namespace:
    base = {"train_users": 3000, "test_users": 3000, "pairs": list(PAIRS), **CLICK}
    return argparse.Namespace(**{**base, **over})


@pytest.fixture(scope="module")
def world() -> dict:
    return toy_world()


def fitted(world: dict, policy: str, features: str, seed: int = 5):
    """The ranker ``policy``'s pairs train on the toy world's train queries,
    and its top 10 on the test queries."""
    train_ids = list(world["train_q"])
    logged = traffic(train_ids, 3000, stream(seed, "toy", "train-traffic"))
    pairs, log = training_pairs(
        policy, world["offline"], world["train_rel"], logged, stream(seed, "toy", policy), CLICK
    )
    cands = world["feats"][features]
    feats = {q: {c.doc_id: c.features for c in cands[q]} for q in train_ids}
    ranker, losses, n = train(pairs, feats)
    assert n == log["pairs"] == sum(len(p) for p in pairs.values()) > 300
    assert losses[-1] < losses[0]
    learned = {q: [d for d, _ in ranker.score(cands[q])[:10]] for q in world["test_q"]}
    return ranker, learned


def offline_run(world: dict) -> dict:
    return {q: world["offline"][q] for q in world["test_q"]}


def keeps_a_right_order(world: dict, policy: str) -> None:
    """Trained on the offline ranker's own log with features that only follow
    its order, a ranker must not come out worse than it: the order was right."""
    ranker, learned = fitted(world, policy, "lexical")
    assert ranker.w[F["bm25_rr"]] > 0, ranker.w
    assert ndcg(learned, world["test_rel"]) >= ndcg(offline_run(world), world["test_rel"]) - 0.02


def test_fair_pairs_keep_an_offline_order_that_is_right(world: dict) -> None:
    keeps_a_right_order(world, "fair_pairs")


def test_skip_above_pairs_reverse_the_ranker_that_wrote_the_log(world: dict) -> None:
    # the bug this harness had: its only pair rule fails the property above
    with pytest.raises(AssertionError):
        keeps_a_right_order(world, "skip_above")
    ranker, learned = fitted(world, "skip_above", "lexical")
    assert ranker.w[F["bm25_rr"]] < 0 and ranker.w[F["bm25"]] < 0
    q = next(iter(world["test_q"]))
    assert learned[q] == [f"{q}-d{r}" for r in range(11, 1, -1)]  # the pool, bottom up
    assert ndcg(learned, world["test_rel"]) < 0.5 * ndcg(offline_run(world), world["test_rel"])


def test_fair_pairs_learn_a_feature_the_offline_ranker_lacks(world: dict) -> None:
    ranker, learned = fitted(world, "fair_pairs", "dense")
    assert ranker.w[F["dense"]] > 0 and ranker.w[F["dense_rr"]] > 0
    assert ndcg(learned, world["test_rel"]) > ndcg(offline_run(world), world["test_rel"]) + 0.1


def test_training_pairs_rejects_an_unknown_rule(world: dict) -> None:
    with pytest.raises(ValueError):
        training_pairs("clicked_first", world["offline"], {}, [], random.Random(0), CLICK)


def test_fair_pairs_log_shows_the_offline_top_10_one_swap_away(world: dict, monkeypatch) -> None:
    seen = []

    def clicks(shown, rel, rng, **click):
        seen.append(list(shown))
        return []

    monkeypatch.setattr(ls, "simulate_clicks", clicks)
    qs = list(world["train_q"])[:40]
    for policy in PAIRS:
        seen.clear()
        _, log = training_pairs(policy, world["offline"], {}, qs, random.Random(1), CLICK)
        assert log == {"sessions": 40, "clicks": 0, "pairs": 0}
        for q, shown in zip(qs, seen, strict=True):
            top = world["offline"][q]
            assert sorted(shown) == sorted(top) and len(shown) == 10
            assert all(abs(shown.index(d) - i) <= 1 for i, d in enumerate(top))
        moved = sum(shown != world["offline"][q] for q, shown in zip(qs, seen, strict=True))
        assert moved == 0 if policy == "skip_above" else moved > 30


# --- interleaving and the null control ---


def test_interleave_credits_team_a_and_counts_decided_impressions_only() -> None:
    good = {"q1": ["rel", "x1", "x2"], "q2": ["rel2", "y1", "y2"]}
    bad = {"q1": ["n1", "n2", "n3"], "q2": ["m1", "m2", "m3"]}
    qrels = {"q1": {"rel": 1}, "q2": {"rel2": 1}}
    visits = ["q1", "q2"] * 200
    click = {"p_click": 0.5, "p_noise": 0.0, "p_stop": 1.0}
    r, wins = interleave(good, bad, qrels, visits, random.Random(0), click, ("a", "b"), "k")
    # about half the impressions have no click: they are ties, not losses
    assert r["queries"] == 400 and 150 < r["decided"] < 250 and r["ties"] == 400 - r["decided"]
    assert r["win_rate_a"] == 1.0 and r["wins_b"] == 0
    assert [sum(w[0] for w in wins.values()), sum(w[1] for w in wins.values())] == [r["wins_a"], 0]
    assert set(wins) == {"q1", "q2"}
    r, wins = interleave(bad, good, qrels, visits, random.Random(0), click, ("a", "b"), "k")
    assert r["win_rate_a"] == 0.0 and r["wins_a"] == 0 and r["wins_b"] == r["decided"]
    assert sum(w[1] for w in wins.values()) == r["decided"]


def test_interleave_fails_when_its_count_and_the_click_logs_differ(monkeypatch) -> None:
    real = ls.ClickLog.evaluate

    def off_by_one(self, *names):
        r = real(self, *names)
        r.wins_a += 1
        return r

    monkeypatch.setattr(ls.ClickLog, "evaluate", off_by_one)
    with pytest.raises(RuntimeError):
        interleave({"q": ["d"]}, {"q": ["e"]}, {}, ["q"], random.Random(0), CLICK, ("a", "b"), "k")


def test_the_null_control_is_the_offline_ranker_against_itself(world: dict, monkeypatch) -> None:
    calls = []

    def spy(run_a, run_b, qrels, queries, rng, click, names, key):
        calls.append((run_a, run_b, qrels, list(queries), names, key))
        return {"win_rate_a": 0.5}, {}

    monkeypatch.setattr(ls, "interleave", spy)
    assert null_control(world, 9, 500, CLICK) == ({"win_rate_a": 0.5}, {})
    ((run_a, run_b, qrels, queries, names, key),) = calls
    assert set(run_a) == set(world["test_q"])
    for q in world["test_q"]:
        assert run_a[q] == run_b[q] == world["offline"][q]
    assert qrels is world["test_rel"]
    assert queries == visits_for(world, 9, 500) and len(queries) == 500
    assert names == ("bm25", "bm25-copy") and key == "9/toy/null"


def test_the_null_control_sits_at_one_half_within_its_interval(world: dict) -> None:
    rates = []
    for seed in range(1, 6):
        r, wins = null_control(world, seed, 3000, CLICK)
        assert r["queries"] == 3000 and r["decided"] > 1500
        # 3.5 standard errors of a fair coin over the decided impressions
        assert abs(r["win_rate_a"] - 0.5) < 3.5 * 0.5 / math.sqrt(r["decided"])
        assert r["ci95_by_query"][0] < 0.5 < r["ci95_by_query"][1]
        assert set(wins) <= set(world["test_q"])
        rates.append(r["win_rate_a"])
    assert len(set(rates)) == 5  # a seed is its own users
    assert abs(statistics.median(rates) - 0.5) < 0.015


def test_a_first_pick_that_is_not_a_coin_moves_the_null_control(world: dict, monkeypatch) -> None:
    # what the null control is for: team draft without the coin favours team a
    class Heads(random.Random):
        def random(self) -> float:
            return 0.0

    real = ls.team_draft
    monkeypatch.setattr(ls, "team_draft", lambda a, b, k, rng: real(a, b, k, Heads()))
    r, _ = null_control(world, 1, 3000, CLICK)
    assert r["win_rate_a"] > 0.57 and r["ci95_low"] > 0.5


def test_by_query_interval_counts_a_query_once_however_often_it_is_visited() -> None:
    # 6 queries always won, 4 always lost, 100 impressions each: over
    # impressions 0.6 looks certain, over queries it does not
    wins = {f"q{i}": [100, 0] if i < 6 else [0, 100] for i in range(10)}
    lo, hi = by_query_interval(wins, "k")
    wald = 1.96 * math.sqrt(0.6 * 0.4 / 1000)
    assert lo < 0.5 < 0.6 < hi and hi - lo > 5 * 2 * wald
    assert by_query_interval(wins, "k") == [lo, hi]  # the key fixes the resamples
    # one visit per query: the two intervals agree
    many = {f"q{i}": [1, 0] if i % 5 < 3 else [0, 1] for i in range(1000)}
    lo, hi = by_query_interval(many, "k")
    assert lo == pytest.approx(0.6 - wald, abs=0.01) and hi == pytest.approx(0.6 + wald, abs=0.01)
    assert by_query_interval(many, "other") != [lo, hi]  # another key, other resamples
    assert by_query_interval({"q": [0, 0]}, "k") is None and by_query_interval({}, "k") is None
    assert by_query_interval({"q": [3, 0], "r": [0, 0]}, "k") == [1.0, 1.0]


# --- seeds and the split ---


def test_streams_differ_by_seed_and_role_and_repeat() -> None:
    def draw(*a):
        return [stream(*a).random() for _ in range(3)]

    assert draw(1, "toy", "null") == draw(1, "toy", "null")
    others = [draw(2, "toy", "null"), draw(1, "toy", "test"), draw(1, "other", "null")]
    assert all(o != draw(1, "toy", "null") for o in others)
    assert draw(1, "toy", "train", "fair_pairs") != draw(1, "toy", "test", "fair_pairs")
    assert draw(11, "toy") != draw(1, "1", "toy")


@pytest.fixture(scope="module")
def unit(world: dict) -> dict:
    """One seed of the toy world, both feature sets, with its null control."""
    null, _ = null_control(world, 5, 3000, CLICK)
    out = {"null": null}
    for fs in FEATURE_SETS:
        out[fs] = run_unit(world, fs, 5, toy_args(), null)
    return out


def strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_a_unit_is_a_row_per_pair_rule_with_everything_a_claim_reads(unit: dict) -> None:
    for fs in FEATURE_SETS:
        rows, raw = unit[fs]
        assert [(r["dataset"], r["features"], r["pairs"], r["seed"]) for r in rows] == [
            ("toy", fs, p, 5) for p in PAIRS
        ]
        assert list(raw) == [f"toy/{fs}/{p}/5" for p in PAIRS]
        for r in rows:
            i = r["interleaving"]
            assert i["queries"] == 3000 == r["training"]["sessions"]
            assert i["decided"] == i["wins_a"] + i["wins_b"] and i["ties"] == 3000 - i["decided"]
            assert i["win_rate_a"] == i["wins_a"] / i["decided"]
            assert i["ci95_low"] < i["win_rate_a"] < i["ci95_high"]
            assert i["ci95_by_query"][0] < i["win_rate_a"] < i["ci95_by_query"][1]
            assert r["train_pairs"] == r["training"]["pairs"] > 300
            assert list(r["weights"]) == list(FEATURES)
            assert r["null"] is unit["null"]
            wins = raw[f"toy/{fs}/{r['pairs']}/5"]
            assert sum(w[0] for w in wins.values()) == i["wins_a"]
            assert set(r["ndcg@10_test"]) == {"offline_bm25", "click_trained"}
    lexical = {r["pairs"]: r for r in unit["lexical"][0]}
    dense = {r["pairs"]: r for r in unit["dense"][0]}
    # the lexical set leaves the dense features at zero weight
    assert (
        lexical["fair_pairs"]["weights"]["dense"]
        == 0
        == lexical["skip_above"]["weights"]["dense_rr"]
    )
    # the verdicts: dense features win, skip-above loses, and nDCG agrees
    assert dense["fair_pairs"]["interleaving"]["win_rate_a"] > 0.6
    assert dense["fair_pairs"]["interleaving"]["ci95_by_query"][0] > 0.5
    n = dense["fair_pairs"]["ndcg@10_test"]
    assert n["click_trained"] > n["offline_bm25"] + 0.1
    assert lexical["skip_above"]["interleaving"]["win_rate_a"] < 0.25
    n = lexical["skip_above"]["ndcg@10_test"]
    assert n["click_trained"] < 0.5 * n["offline_bm25"]
    assert dense["fair_pairs"]["ndcg@10_test"]["offline_bm25"] == n["offline_bm25"]


def test_a_seed_reproduces_and_another_seed_differs(world: dict, unit: dict) -> None:
    again = run_unit(world, "dense", 5, toy_args(), unit["null"])
    assert strip(again[0]) == strip(unit["dense"][0]) and again[1] == unit["dense"][1]
    other = run_unit(world, "dense", 6, toy_args(), unit["null"])
    assert other[0][0]["interleaving"] != unit["dense"][0][0]["interleaving"]
    assert other[0][0]["weights"] != unit["dense"][0][0]["weights"]


def test_dropping_an_arm_changes_no_other_arm(world: dict, unit: dict) -> None:
    rows, raw = run_unit(world, "dense", 5, toy_args(pairs=["fair_pairs"]), unit["null"])
    assert strip(rows) == strip(unit["dense"][0][:1])
    assert raw == {"toy/dense/fair_pairs/5": unit["dense"][1]["toy/dense/fair_pairs/5"]}


def test_training_sees_train_queries_and_the_test_sees_test_queries(
    world: dict, monkeypatch
) -> None:
    seen: dict = {"logged": [], "tested": []}
    real_pairs, real_interleave = ls.training_pairs, ls.interleave

    def pairs(policy, offline_top, qrels, queries, rng, click):
        seen["logged"].append((list(queries), qrels))
        return real_pairs(policy, offline_top, qrels, queries, rng, click)

    def inter(run_a, run_b, qrels, queries, rng, click, names, key):
        seen["tested"].append((list(queries), qrels, set(run_a), set(run_b), names))
        return real_interleave(run_a, run_b, qrels, queries, rng, click, names, key)

    monkeypatch.setattr(ls, "training_pairs", pairs)
    monkeypatch.setattr(ls, "interleave", inter)
    run_unit(world, "lexical", 3, toy_args(train_users=200, test_users=150), {})
    assert len(seen["logged"]) == len(seen["tested"]) == len(PAIRS)
    for queries, qrels in seen["logged"]:
        assert len(queries) == 200 and set(queries) <= set(world["train_q"])
        assert qrels is world["train_rel"]
    for queries, qrels, a, b, names in seen["tested"]:
        assert len(queries) == 150 and set(queries) <= set(world["test_q"])
        assert qrels is world["test_rel"] and a == b == set(world["test_q"])
        assert names == ("click_trained", "bm25")
        assert queries == visits_for(world, 3, 150)  # the null control's traffic
    # both rules log the same sessions' queries, and not the test traffic's
    assert seen["logged"][0][0] == seen["logged"][1][0]
    assert not set(world["train_q"]) & set(world["test_q"])


def write_beir(d: Path, queries: dict[str, str], train: list, test: list, docs: dict) -> None:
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


def test_load_split_keeps_train_and_test_apart_and_drops_shared_text(tmp_path: Path) -> None:
    queries = {
        "a": "what is a shard",
        "b": "Replica  Lag explained",
        "c": "merge segments",
        "x": "replica lag explained",
        "y": "tombstones",
    }
    write_beir(
        tmp_path, queries, [("a", "d1"), ("b", "d2"), ("c", "d3")], [("x", "d2"), ("y", "d4")], {}
    )
    s = load_split(tmp_path)
    # "b" is the test query "x" up to case and spacing: out of training
    assert list(s["train_q"]) == ["a", "c"] and list(s["test_q"]) == ["x", "y"]
    assert s["train_dropped"] == 1 and s["overlap"] == 0
    assert s["train_rel"]["a"] == {"d1": 1} and s["test_rel"]["y"] == {"d4": 1}
    assert set(s["test_rel"]) == {"x", "y"} and "x" not in s["train_rel"]
    limited = load_split(tmp_path, limit=1)
    assert list(limited["train_q"]) == ["a"] and list(limited["test_q"]) == ["x"]


def test_exact_top_is_the_brute_force_order_with_ties_by_row() -> None:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(40, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    emb[7] = emb[3]  # a tie: the lower row first
    q = rng.normal(size=(5, 8)).astype(np.float32)
    q[0] = emb[3]
    tops = exact_top(emb, q, 6, chunk=2)
    assert len(tops) == 5
    for row, top in zip(q @ emb.T, tops, strict=True):
        want = sorted(range(40), key=lambda j: (-row[j], j))[:6]
        assert [j for j, _ in top] == want
        assert [s for _, s in top] == pytest.approx([float(row[j]) for j in want])
    assert [j for j, _ in tops[0][:2]] == [3, 7]
    # a tie across the cut keeps the lower row
    assert [j for j, _ in exact_top(emb, q[:1], 1)[0]] == [3]
    flat = np.ones((9, 2), dtype=np.float32)
    assert [j for j, _ in exact_top(flat, flat[:1], 4)[0]] == [0, 1, 2, 3]
    assert [len(t) for t in exact_top(emb[:4], q, 10)] == [4] * 5


# --- the command, end to end on a tiny dataset ---


class FakeEncoder:
    """Bag-of-words vectors, so the dense lists mean something without a model."""

    def encode(self, texts, batch_size: int = 128, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % 32] += 1.0
            out[i] /= np.linalg.norm(out[i]) or 1.0
        return out


def tiny_dataset(d: Path) -> None:
    docs = {
        f"d{i}": (
            f"topic{i % 6} note",
            f"topic{i % 6} word{i} shard replica segment {'pad ' * (i % 4)}",
        )
        for i in range(48)
    }
    queries = {f"q{i}": f"topic{i % 6} word{i}" for i in range(20)}
    queries["q20"] = "TOPIC1  word1"  # a train query with a test query's text
    train = [(f"q{i}", f"d{i}") for i in range(12)] + [("q20", "d1")]
    test = [(f"q{i}", f"d{i}") for i in range(12, 20)] + [("q1", "d1")]
    train.remove(("q1", "d1"))
    write_beir(d, queries, train, test, docs)


def run_main(tmp_path: Path, monkeypatch, *argv: str) -> tuple[dict, list[int]]:
    data = tmp_path / "beir" / "tiny"
    if not data.exists():
        tiny_dataset(data)
    results = tmp_path / "results"
    monkeypatch.setattr("search_engine.beir.download", lambda name: data)
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", results)
    monkeypatch.setattr(ls, "EMBEDDINGS", tmp_path / "embeddings")
    monkeypatch.setattr(ls, "make_encoder", lambda device: FakeEncoder())
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    rows_at_each_save = []
    real = ls.persist

    def persist(name, payload, raw):
        path = real(name, payload, raw)
        rows_at_each_save.append(len(json.loads(path.read_text())["runs"]))
        return path

    monkeypatch.setattr(ls, "persist", persist)
    monkeypatch.setattr(sys, "argv", ["ltr_sim", "tiny", *argv])
    ls.main()
    return json.loads((results / "ltr_sim_tiny.json").read_text()), rows_at_each_save


def test_the_command_saves_after_every_unit_and_copies_to_out(tmp_path: Path, monkeypatch) -> None:
    users = ("--train-users", "150", "--test-users", "120", "--seeds", "2", "--out", "ltr_sim_tiny")
    run, saves = run_main(tmp_path, monkeypatch, "--dense", *users)
    # 2 seeds x 2 feature sets, a row per pair rule, saved after each unit
    assert saves == [2, 4, 6, 8] and len(run["runs"]) == 8
    assert [(r["seed"], r["features"], r["pairs"]) for r in run["runs"]] == [
        (s, f, p) for s in (17, 18) for f in FEATURE_SETS for p in PAIRS
    ]
    assert run["machine"]["extension_build"] in ("release", "debug", "unknown")
    assert run["scope"] == "simulated users on BEIR qrels, not real traffic"
    assert run["seeds"] == [17, 18] and run["dense_datasets"] == ["tiny"]
    assert run["encoder"]["device"] == "cpu" and "exact" in run["encoder"]["search"]
    info = run["data"]["tiny"]
    # q20 repeats the test query q1's text: dropped, and nothing is shared after
    assert (info["train_queries"], info["test_queries"]) == (11, 9)
    assert info["train_dropped_as_test_text"] == 1 and info["train_test_overlap"] == 0
    assert info["docs"] == 48 and info["dense"]["corpus_from_cache"] is False
    assert run["summary"] == summary(run)
    assert {(a["features"], a["pairs"], a["seeds"]) for a in run["summary"]["arms"]} == {
        (f, p, 2) for f in FEATURE_SETS for p in PAIRS
    }
    assert [(n["dataset"], n["runs"]) for n in run["summary"]["null"]] == [("tiny", 2)]
    # one null control per seed, stored with each of that seed's rows
    by_seed = {s: [r["null"] for r in run["runs"] if r["seed"] == s] for s in (17, 18)}
    assert all(n == by_seed[s][0] for s in by_seed for n in by_seed[s])
    assert by_seed[17][0] != by_seed[18][0]
    for r in run["runs"]:
        assert r["interleaving"]["queries"] == 120 == r["null"]["queries"]
        assert r["weights"]["dense"] == 0 or r["features"] == "dense"
    for name in ("ltr_sim_tiny.json", "ltr_sim_tiny_raw.json.gz"):
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / "results" / name).read_bytes()
    with gzip.open(tmp_path / "results" / "ltr_sim_tiny_raw.json.gz", "rt") as f:
        raw = json.load(f)["wins_by_query"]
    assert set(raw) == {f"tiny/null/{s}" for s in (17, 18)} | {
        f"tiny/{f}/{p}/{s}" for s in (17, 18) for f in FEATURE_SETS for p in PAIRS
    }
    for r in run["runs"]:
        wins = raw[f"tiny/{r['features']}/{r['pairs']}/{r['seed']}"]
        assert sum(w[0] for w in wins.values()) == r["interleaving"]["wins_a"]
        assert set(wins) <= {f"q{i}" for i in range(12, 20)} | {"q1"}
    # the same command again: the same rows
    again, _ = run_main(tmp_path, monkeypatch, "--dense", *users)
    assert strip(again["runs"]) == strip(run["runs"])
    assert again["data"]["tiny"]["dense"]["corpus_from_cache"] is True


def test_the_command_runs_lexical_only_with_a_limit(tmp_path: Path, monkeypatch) -> None:
    run, saves = run_main(
        tmp_path,
        monkeypatch,
        *("--limit", "6", "--train-users", "60", "--test-users", "60", "--seeds", "1"),
        *("--pairs", "fair_pairs", "--out", "ltr_sim_tiny"),
    )
    assert saves == [1] and run["limit"] == 6 and run["encoder"] is None
    assert run["dense_datasets"] == [] and list(run["pairs"]) == ["fair_pairs"]
    info = run["data"]["tiny"]
    assert info["test_queries"] == 6 and info["train_queries"] <= 6 and "dense" not in info
    assert [r["features"] for r in run["runs"]] == ["lexical"]
    # the offline ranker's nDCG@10 is over the test queries that ran
    assert run["runs"][0]["ndcg@10_test"]["offline_bm25"] > 0.9


def test_the_offline_ranker_of_the_log_is_the_one_of_the_test(tmp_path: Path, monkeypatch) -> None:
    from search_engine import InvertedIndex
    from search_engine.beir import iter_corpus

    data = tmp_path / "tiny"
    tiny_dataset(data)
    monkeypatch.setattr("search_engine.beir.download", lambda name: data)
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ls, "EMBEDDINGS", tmp_path / "embeddings")
    args = argparse.Namespace(limit=None, pool=20, device="cpu")
    w = ls.prepare("tiny", args, FakeEncoder())
    ix = InvertedIndex(0.9, 0.4)
    for i, t in iter_corpus(data):
        ix.add(i, t)
    ix.build()
    queries = {**w["train_q"], **w["test_q"]}
    assert len(queries) == 20 and set(w["offline"]) == set(queries)
    for q, text in queries.items():  # one BM25 for the train log and for the test
        assert w["offline"][q] == [d for d, _ in ix.search(text, 10)]
    assert set(w["feats"]) == {"lexical", "dense"}
    q = next(iter(w["test_q"]))
    lexical = {c.doc_id: c.features for c in w["feats"]["lexical"][q]}
    dense = {c.doc_id: c.features for c in w["feats"]["dense"][q]}
    assert set(lexical) <= set(dense) and set(w["offline"][q]) <= set(lexical)
    assert all(f[F["dense"]] == 0 == f[F["dense_rr"]] for f in lexical.values())
    assert any(f[F["dense_rr"]] == 1.0 for f in dense.values())
    assert all((dense[d][:3] == lexical[d][:3]).all() for d in lexical)
    assert set(ls.prepare("tiny", args)["feats"]) == {"lexical"}


# --- the scorer ---

BASE_NDCG = {"scifact": 0.68, "nfcorpus": 0.32, "fiqa": 0.24}
JITTER = (-0.01, -0.004, 0.0, 0.003, 0.01)


def fake_inter(rate: float, decided: int = 3000) -> dict:
    half = 1.96 * math.sqrt(rate * (1 - rate) / decided)
    return {
        "queries": 5000,
        "decided": decided,
        "wins_a": round(rate * decided),
        "wins_b": decided - round(rate * decided),
        "ties": 5000 - decided,
        "clicks": 4000,
        "win_rate_a": rate,
        "ci95_low": rate - half,
        "ci95_high": rate + half,
        "ci95_by_query": [rate - 0.04, rate + 0.04],
    }


def fake_run(**over) -> dict:
    """A run of the prediction's shape: three datasets, two of them with dense
    features, both pair rules, five seeds. ``rates`` and ``gains`` are each
    arm's median win rate and nDCG@10 gain, by (features, pairs) and, when a
    dataset needs its own, by (dataset, features, pairs)."""
    rates = {
        ("dense", "fair_pairs"): 0.58,
        ("nfcorpus", "dense", "fair_pairs"): 0.62,
        ("lexical", "fair_pairs"): 0.50,
        ("lexical", "skip_above"): 0.10,
        ("dense", "skip_above"): 0.40,
        **over.get("rates", {}),
    }
    gains = {
        ("dense", "fair_pairs"): 0.05,
        ("lexical", "fair_pairs"): -0.001,
        ("lexical", "skip_above"): -0.3,
        ("dense", "skip_above"): -0.02,
        **over.get("gains", {}),
    }
    null = over.get("null", {})
    runs = []
    for dataset, base in BASE_NDCG.items():
        for i, seed in enumerate(range(17, 22)):
            n = fake_inter(null.get((dataset, seed), 0.5 + JITTER[i] / 2))
            for features in ("lexical", "dense"):
                if features == "dense" and dataset == "fiqa":
                    continue
                for pairs in PAIRS:
                    key = (features, pairs)
                    rate = rates.get((dataset, *key), rates[key]) + JITTER[i]
                    gain = gains.get((dataset, *key), gains[key])
                    runs.append(
                        {
                            "dataset": dataset,
                            "features": features,
                            "pairs": pairs,
                            "seed": seed,
                            "train_pairs": 1500 + i,
                            "weights": dict.fromkeys(FEATURES, 0.0),
                            "ndcg@10_test": {"offline_bm25": base, "click_trained": base + gain},
                            "interleaving": fake_inter(rate),
                            "null": n,
                        }
                    )
    return {
        "machine": {"cpu": "test", "extension_build": "release"},
        "data": {
            d: {
                "train_test_overlap": 0,
                "bm25_reference_ndcg@10": base + over.get("reference_off", 0.0),
                "rrf_reference_ndcg@10": base + 0.045,
            }
            for d, base in BASE_NDCG.items()
        },
        "runs": runs,
    }


def held(run: dict) -> dict[str, bool]:
    return {c["id"]: c["held"] for c in score(run)}


def test_the_scorer_holds_a_run_that_meets_every_bound() -> None:
    claims = score(fake_run())
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]
    v = {c["id"]: c["value"] for c in claims}
    assert v["win55_dense_scifact"] == pytest.approx(0.58)
    assert v["win55_dense_nfcorpus"] == v["win60_dense"] == pytest.approx(0.62)
    assert v["dense_beats_offline"] == 1.0
    assert v["lexical_under_55"] == v["lexical_near_half"] == pytest.approx(0.50)
    assert v["dense_over_lexical"] == pytest.approx(0.08)  # scifact's, the lower
    assert v["skip_above_reverses"] == pytest.approx(0.10)
    assert v["fair_over_skip_dense"] == pytest.approx(0.18)
    assert v["ndcg_gain_dense"] == pytest.approx(0.05)
    assert v["reaches_rrf"] == pytest.approx(0.005)
    assert v["seed_spread"] == pytest.approx(0.02)
    assert v["null_centred"] == pytest.approx(0.0) and v["null_intervals"] == 0
    assert v["split_disjoint"] == 0 and v["offline_is_published_bm25"] == pytest.approx(0.0)
    assert v["ndcg_agrees"] == 0


@pytest.mark.parametrize(
    ("over", "missed"),
    [
        ({"rates": {("scifact", "dense", "fair_pairs"): 0.545}}, {"win55_dense_scifact"}),
        (
            {"rates": {("nfcorpus", "dense", "fair_pairs"): 0.545}},
            {"win55_dense_nfcorpus", "win60_dense"},
        ),
        ({"rates": {("nfcorpus", "dense", "fair_pairs"): 0.59}}, {"win60_dense"}),
        (
            {
                "rates": {("fiqa", "lexical", "fair_pairs"): 0.56},
                "gains": {("lexical", "fair_pairs"): 0.001},
            },
            {"lexical_under_55"},
        ),
        ({"rates": {("fiqa", "lexical", "fair_pairs"): 0.44}}, {"lexical_near_half"}),
        (
            {"rates": {("scifact", "lexical", "fair_pairs"): 0.555}},
            {"lexical_under_55", "dense_over_lexical", "ndcg_agrees"},
        ),
        ({"rates": {("fiqa", "lexical", "skip_above"): 0.36}}, {"skip_above_reverses"}),
        (
            {"rates": {("nfcorpus", "dense", "skip_above"): 0.58}},
            {"fair_over_skip_dense", "ndcg_agrees"},
        ),
        (
            {"gains": {("nfcorpus", "dense", "fair_pairs"): 0.019}},
            {"ndcg_gain_dense", "reaches_rrf"},
        ),
        ({"gains": {("scifact", "dense", "fair_pairs"): 0.044}}, {"reaches_rrf"}),
        (
            {"gains": {("dense", "fair_pairs"): -0.01}},
            {"ndcg_agrees", "ndcg_gain_dense", "reaches_rrf"},
        ),
        ({"reference_off": 0.001}, {"offline_is_published_bm25"}),
        ({"null": {("fiqa", s): 0.52 for s in (17, 18, 19)}}, {"null_centred", "null_intervals"}),
    ],
)
def test_the_scorer_misses_exactly_what_falls_short(over: dict, missed: set[str]) -> None:
    assert {cid for cid, ok in held(fake_run(**over)).items() if not ok} == missed


def test_the_headline_reads_each_datasets_own_dense_fair_pairs_median() -> None:
    v = claim_values(fake_run(rates={("scifact", "dense", "fair_pairs"): 0.51}))
    assert v["win55_dense_scifact"] == pytest.approx(0.51)
    assert v["win55_dense_nfcorpus"] == pytest.approx(0.62)
    # no other arm stands in for it: skip-above and lexical are far away
    run = fake_run()
    for r in run["runs"]:
        if (r["features"], r["pairs"]) != ("dense", "fair_pairs"):
            r["interleaving"] = fake_inter(0.9)
    v = claim_values(run)
    assert v["win55_dense_scifact"] == pytest.approx(0.58)
    assert v["win60_dense"] == pytest.approx(0.62)


def test_the_summary_is_the_median_over_seeds_with_min_and_max() -> None:
    run = fake_run()
    rates = [0.50, 0.52, 0.60, 0.61, 0.90]  # mean 0.626, median 0.60
    gains = [0.01, 0.02, 0.03, 0.10, -0.2]
    rows = [
        r
        for r in run["runs"]
        if (r["dataset"], r["features"], r["pairs"]) == ("scifact", "dense", "fair_pairs")
    ]
    for r, rate, gain in zip(rows, rates, gains, strict=True):
        r["interleaving"] = fake_inter(rate)
        r["ndcg@10_test"]["click_trained"] = 0.68 + gain
    s = summary(run)
    assert [(a["dataset"], a["features"], a["pairs"]) for a in s["arms"]] == list(
        dict.fromkeys((r["dataset"], r["features"], r["pairs"]) for r in run["runs"])
    )
    arm = next(
        a
        for a in s["arms"]
        if (a["dataset"], a["features"], a["pairs"]) == ("scifact", "dense", "fair_pairs")
    )
    assert arm["seeds"] == 5
    assert arm["win_rate"] == {"median": 0.60, "min": 0.50, "max": 0.90}
    assert arm["ndcg@10_gain"]["median"] == pytest.approx(0.02)
    assert arm["ndcg@10_gain"]["min"] == pytest.approx(-0.2)
    assert arm["ndcg@10_click_trained"]["median"] == pytest.approx(0.70)
    assert arm["ndcg@10_offline"] == {"median": 0.68, "min": 0.68, "max": 0.68}
    assert arm["train_pairs"] == {"median": 1502, "min": 1500, "max": 1504}
    assert arm["decided"]["median"] == 3000
    # intervals are rate +- 0.04 here: above one half from 0.60 up, never below
    assert arm["by_query_interval_above_half"] == 3 and arm["by_query_interval_below_half"] == 0
    v = claim_values(run)
    assert v["win55_dense_scifact"] == 0.60 and v["seed_spread"] == pytest.approx(0.40)
    assert v["dense_beats_offline"] == pytest.approx(0.8)  # 8 of the 10 dense fair-pairs runs
    assert spread([]) is None and spread([0.5, None]) is None
    assert spread([3, 1, 2, 10]) == {"median": 2.5, "min": 1, "max": 10}


def test_the_null_control_counts_once_per_dataset_and_seed() -> None:
    # scifact's seed-17 null control excludes one half; it is stored with four rows
    run = fake_run(null={("scifact", 17): 0.53})
    s = summary(run)
    assert [(n["dataset"], n["runs"]) for n in s["null"]] == [(d, 5) for d in BASE_NDCG]
    scifact = s["null"][0]
    assert scifact["interval_excludes_half"] == 1
    assert scifact["win_rate"]["max"] == 0.53 and scifact["win_rate"]["median"] == pytest.approx(
        0.5015
    )
    v = claim_values(run)
    assert v["null_intervals"] == 1 and v["null_centred"] == pytest.approx(0.0015)
    # three runs outside are one too many, wherever they are
    run = fake_run(null={("scifact", 17): 0.53, ("nfcorpus", 18): 0.47, ("fiqa", 21): 0.53})
    assert claim_values(run)["null_intervals"] == 3 and not held(run)["null_intervals"]
    # a median off centre in one dataset is enough for null_centred
    run = fake_run(null={("nfcorpus", s): 0.48 for s in (17, 18, 19)})
    assert claim_values(run)["null_centred"] == pytest.approx(0.02)


def test_ndcg_agrees_counts_runs_whose_interval_and_ndcg_disagree() -> None:
    run = fake_run()
    a, b, c = [r for r in run["runs"] if r["dataset"] == "scifact" and r["seed"] == 17][:3]
    a["interleaving"]["ci95_by_query"] = [0.51, 0.60]  # wins, nDCG says worse
    a["ndcg@10_test"]["click_trained"] = 0.60
    b["interleaving"]["ci95_by_query"] = [0.30, 0.49]  # loses, nDCG says better
    b["ndcg@10_test"]["click_trained"] = 0.70
    c["interleaving"]["ci95_by_query"] = [0.45, 0.55]  # undecided: never counted
    c["ndcg@10_test"]["click_trained"] = 0.10
    assert claim_values(run)["ndcg_agrees"] == 2 and not held(run)["ndcg_agrees"]
    a["interleaving"]["ci95_by_query"] = [0.5, 0.60]  # touching one half is not above it
    assert claim_values(run)["ndcg_agrees"] == 1


def test_a_missing_arm_or_reference_never_holds() -> None:
    run = fake_run()
    run["runs"] = [r for r in run["runs"] if r["features"] == "lexical"]
    by = {c["id"]: c for c in score(run)}
    for cid in (
        "win55_dense_scifact",
        "win55_dense_nfcorpus",
        "win60_dense",
        "dense_beats_offline",
    ):
        assert by[cid]["value"] is None and not by[cid]["held"]
    for cid in ("dense_over_lexical", "fair_over_skip_dense", "ndcg_gain_dense", "reaches_rrf"):
        assert by[cid]["value"] is None and not by[cid]["held"]
    assert by["lexical_under_55"]["held"] and by["skip_above_reverses"]["held"]
    run = fake_run()
    run["data"]["fiqa"]["bm25_reference_ndcg@10"] = None
    run["data"]["nfcorpus"]["rrf_reference_ndcg@10"] = None
    by = {c["id"]: c for c in score(run)}
    assert by["offline_is_published_bm25"]["value"] is None
    assert not by["offline_is_published_bm25"]["held"] and not by["reaches_rrf"]["held"]
    run = fake_run()
    run["data"]["nfcorpus"]["train_test_overlap"] = 2
    assert claim_values(run)["split_disjoint"] == 2 and not held(run)["split_disjoint"]


def test_a_value_on_its_bound_holds_and_one_past_it_misses(monkeypatch) -> None:
    on = {cid: bound for cid, _, _, bound in CLAIMS}
    monkeypatch.setattr(ls, "claim_values", lambda run: on)
    assert all(c["held"] for c in score({}))
    step = {"ge": -1e-9, "le": 1e-9, "eq": 1}
    past = {cid: bound + step[op] for cid, _, op, bound in CLAIMS}
    monkeypatch.setattr(ls, "claim_values", lambda run: past)
    claims = score({})
    assert not any(c["held"] for c in claims)
    assert [c["op"] for c in claims] == [op for _, _, op, _ in CLAIMS]
    assert {op for _, _, op, _ in CLAIMS} == {"eq", "ge", "le"}


def test_a_run_exactly_on_the_headline_bound_holds() -> None:
    # through summary and claim_values, not a patched value: medians of 0.55
    run = fake_run(rates={("dense", "fair_pairs"): 0.55, ("nfcorpus", "dense", "fair_pairs"): 0.55})
    by = {c["id"]: c for c in score(run)}
    assert by["win55_dense_scifact"]["value"] == 0.55 and by["win55_dense_scifact"]["held"]
    assert by["win55_dense_nfcorpus"]["held"] and not by["win60_dense"]["held"]
    run = fake_run(rates={("lexical", "fair_pairs"): 0.55})
    by = {c["id"]: c for c in score(run)}
    assert by["lexical_under_55"]["value"] == 0.55 and by["lexical_under_55"]["held"]


def rescore(tmp_path: Path, want: str) -> dict:
    """Run ``ltr_sim outcome`` as a script over the files in ``tmp_path`` (code
    below the main guard would fail here) and read what it wrote."""
    done = subprocess.run(
        [sys.executable, "-m", "search_engine.bench.ltr_sim", "outcome", "ltr_sim", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert want in done.stdout, done.stdout
    return json.loads((tmp_path / "ltr_sim_outcome.json").read_text())


def test_the_outcome_command_scores_a_run_and_keeps_the_prose(tmp_path: Path) -> None:
    run = fake_run()
    (tmp_path / "ltr_sim.json").write_text(json.dumps(run))
    n = len(CLAIMS)
    o = rescore(tmp_path, f"{n} of {n} held; missed []")
    assert list(o) == ["claims", "held", "of", "missed", "summary", "cpu", "extension_build"]
    assert o["claims"] == score(run) and o["summary"] == summary(run)
    assert (o["held"], o["of"], o["cpu"], o["extension_build"]) == (n, n, "test", "release")
    # prose written by hand survives a rescore; computed keys are rewritten
    prose = {k: [f"{k} sentence"] for k in PROSE}
    path = tmp_path / "ltr_sim_outcome.json"
    path.write_text(json.dumps({**o, "held": 0, "missed": ["stale"], **prose}))
    worse = fake_run(rates={("scifact", "dense", "fair_pairs"): 0.545})
    (tmp_path / "ltr_sim.json").write_text(json.dumps(worse))
    o2 = rescore(tmp_path, f"{n - 1} of {n} held; missed ['win55_dense_scifact']")
    assert {k: o2[k] for k in PROSE} == prose
    assert o2["held"] == n - 1 and o2["missed"] == ["win55_dense_scifact"]
    assert o2["claims"] == score(worse)
    assert path.read_text().endswith("}\n")


def test_claims_have_unique_ids_and_known_comparisons() -> None:
    ids = [c[0] for c in CLAIMS]
    assert len(set(ids)) == len(ids) and set(claim_values(fake_run())) == set(ids)
    assert copy.deepcopy(CLAIMS) == CLAIMS


# --- the prediction ---


def prediction() -> dict:
    return json.loads((RESULTS / "ltr_sim_prediction.json").read_text())


def test_the_predictions_claims_are_the_ones_the_scorer_checks() -> None:
    pred = prediction()
    assert [c["id"] for c in pred["claims"]] == [c[0] for c in CLAIMS]
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        assert (c["id"], c["op"], c["bound"]) == (cid, op, bound)
        assert set(c) == {"id", "op", "bound", "claim", "p"} and 0 < c["p"] < 1
    # some claims are bets against: the file is not a list of sure things
    assert sum(c["p"] < 0.5 for c in pred["claims"]) >= 3
    model = json.loads((RESULTS / "coord_workers_nq_prediction.json").read_text())
    assert set(pred) == set(model) - {"order"}
    assert pred["written_at"] == "2026-12-17"
    assert "ltr_sim outcome ltr_sim" in pred["scored_by"]


def test_the_prediction_says_simulated_users_and_leaves_the_roadmap_number_unclaimed() -> None:
    pred = prediction()
    assert "simulated users on BEIR qrels, not real traffic" in pred["change"]
    assert "real clicks and stays unclaimed" in pred["change"]
    assert pred["limits"][0].startswith("Simulated users, not real traffic.")
    assert any("is not claimed" in d for d in pred["decisions"])
    assert "No number here comes from running the harness" in pred["written_before"]


def test_the_predictions_command_is_the_run_its_claims_describe() -> None:
    pred = prediction()
    argv = pred["command"].split("search_engine.bench.ltr_sim ")[1].split()
    assert argv[:3] == ["scifact", "nfcorpus", "fiqa"]
    assert argv[3:6] == ["--dense", "scifact", "nfcorpus"]
    opts = dict(zip(argv[6::2], argv[7::2], strict=True))
    assert opts == {
        "--seeds": "5",
        "--seed": "17",
        "--train-users": "5000",
        "--test-users": "5000",
        "--out": "ltr_sim",
    }
    # 3 datasets x 5 seeds of null control; 2 dense datasets x 5 seeds
    by = {c["id"]: c["claim"] for c in pred["claims"]}
    assert "2 of the 15 runs" in by["null_intervals"]
    assert "8 of the 10 runs" in by["dense_beats_offline"]
    text = " ".join(pred["definitions"])
    for said in ("probability 0.7", "probability 0.05", "probability one half", "17 to 21"):
        assert said in text
    assert "5,000 users each issue a BEIR train query" in text
    assert "200 epochs of gradient descent at rate 0.5 with L2 0.001" in text


def basis_fragments() -> list[str]:
    """Every number in the prediction's basis, rebuilt from the committed file
    it cites."""
    sim = json.loads((RESULTS / "interleaving_sim.json").read_text())
    a, b = sim["ranker_a"]["ndcg@10"], sim["ranker_b"]["ndcg@10"]
    last = sim["curve"][-1]
    gap = 100 * (a - b)
    per_point = (last["win_rate_a"] - 0.5) / gap
    assert sim["dataset"] == "scifact" and "p_click_nonrelevant" not in sim["click_model"]
    frags = [
        f"{last['queries']:,} simulated users who never misclick",
        f"nDCG@10 {a:.4f} against {b:.4f}, a gap of {gap:.2f} points",
        f"a win rate of {last['win_rate_a']:.3f} over {last['decided']:,} decided impressions",
        f"(95% interval {last['ci95_low']:.3f} to {last['ci95_high']:.3f})",
        f"That is {per_point:.4f} of win rate per nDCG point",
        f"At {per_point:.4f} of win rate per point",
        f"(b = 0 is {gap:.2f} points worse on SciFact)",
    ]
    hybrid = {
        r["dataset"]: r["ndcg@10"]
        for r in json.loads((RESULTS / "beir_hybrid.json").read_text())["results"]
    }
    names = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
    for d, name in names.items():
        n = hybrid[d]
        frags.append(f"{name} {n['bm25']:.4f}, {n['dense']:.4f}, {n['rrf']:.4f}")
    gaps = {
        d: (100 * (n["dense"] - n["bm25"]), 100 * (n["rrf"] - n["bm25"])) for d, n in hybrid.items()
    }
    lo, hi = gaps["scifact"]
    frags.append(f"{lo:.2f} points (bi-encoder) and {hi:.2f} (RRF) on SciFact")
    frags.append(f"{0.5 + per_point * lo:.3f} to {0.5 + per_point * hi:.3f} on SciFact")
    lo, hi = gaps["nfcorpus"]
    frags.append(f"{lo:.2f} and {hi:.2f} on NFCorpus")
    frags.append(f"{0.5 + per_point * lo:.3f} to {0.5 + per_point * hi:.3f} on NFCorpus")
    # the values the prediction was frozen from: the analyzer before 2026-12-31
    # (beir_bm25 --quality-only keeps them under before_quality_run)
    bm25 = {
        r["dataset"]: {**r, **r.get("before_quality_run", {})}
        for r in json.loads((RESULTS / "beir_bm25.json").read_text())["results"]
    }
    s, n, f = (bm25[d] for d in names)
    frags += [
        f"nDCG@10 {s['ndcg@10']:.4f} on SciFact ({s['num_docs']:,} documents, "
        f"{s['num_queries']} test queries)",
        f"{n['ndcg@10']:.4f} on NFCorpus ({n['num_docs']:,}, {n['num_queries']})",
        f"{f['ndcg@10']:.4f} on FiQA ({f['num_docs']:,}, {f['num_queries']})",
        "5,000 test users are "
        + ", ".join(f"{5000 / r['num_queries']:.1f}" for r in (s, n))
        + f" and {5000 / f['num_queries']:.1f} visits a test query",
        f"FiQA's BM25 nDCG@10 of {f['ndcg@10']:.4f}",
    ]
    for d in names:  # the offline ranker of both files is one BM25
        assert bm25[d]["ndcg@10"] == hybrid[d]["bm25"]
    se = 0.5 / math.sqrt(last["decided"])
    within = sum(math.comb(15, k) * 0.05**k * 0.95 ** (15 - k) for k in range(3))
    frags += [
        f"a fair coin over {last['decided']:,} decided impressions has a standard error of "
        f"{se:.4f} (95% half-width {1.96 * se:.4f})",
        f"0.015 is {0.015 / se:.1f} standard errors of one run",
        f"with probability {within:.3f} when the harness is fair",
    ]
    enc = json.loads((RESULTS / "onnx_encoder_quality.json").read_text())
    rate = enc["documents"] / enc["encode_corpus_torch_s"]
    both = s["num_docs"] + n["num_docs"]
    assert enc["machine"]["cores"] == 4 and enc["model"] == "BAAI/bge-small-en-v1.5"
    frags += [
        f"torch encoding {enc['documents']:,} documents in {enc['encode_corpus_torch_s']:,.0f} s "
        f"on a 4-vCPU runner ({rate:.1f} a second)",
        f"SciFact and NFCorpus together ({both:,} documents) take {both / rate:.0f} s",
        f"FiQA's {f['num_docs']:,} take {f['num_docs'] / rate / 60:.0f} minutes",
    ]
    return frags


def test_the_predictions_basis_follows_from_the_committed_results() -> None:
    pred = prediction()
    basis = " ".join(pred["basis"])
    frags = basis_fragments()
    for frag in frags:
        assert frag in basis, frag
    # the limits repeat two of them
    limits = " ".join(pred["limits"])
    bm25 = {
        r["dataset"]: r for r in json.loads((RESULTS / "beir_bm25.json").read_text())["results"]
    }
    q = [bm25[d]["num_queries"] for d in ("scifact", "nfcorpus", "fiqa")]
    assert f"({q[0]}, {q[1]} and {q[2]} of them)" in limits
    minutes = next(f for f in frags if f.startswith("FiQA's") and f.endswith("minutes"))
    assert f"about {minutes.split(' take ')[1]} to encode" in limits
    # every file the basis names is committed
    for name in ("interleaving_sim", "beir_hybrid", "beir_bm25", "onnx_encoder_quality"):
        assert f"results/{name}.json" in basis and (RESULTS / f"{name}.json").is_file()


def test_every_number_in_the_basis_is_one_the_test_rebuilds() -> None:
    import re

    basis = " ".join(prediction()["basis"])
    rebuilt = " ".join(basis_fragments())
    # the click model's settings, the bounds and the run's shape are stated, not measured
    stated = {"0", "2", "3", "5", "10", "15", "0.05", "0.015", "0.35", "0.55", "95", "4"}
    for number in re.findall(r"\d[\d,]*\.?\d*", basis):
        number = number.rstrip(".,")
        assert number in rebuilt or number in stated, number


# -- The run: offload 49965593254 at 8eac1b3, scored into results/ltr_sim_outcome.json --

NAMES = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """Every number in the outcome's prose, rebuilt from its computed keys and
    the run file (keyed so the prose can be written from the same strings)."""
    v = {c["id"]: c["value"] for c in o["claims"]}
    arms = {(a["dataset"], a["features"], a["pairs"]): a for a in o["summary"]["arms"]}
    nulls = {n["dataset"]: n for n in o["summary"]["null"]}
    data = run["data"]
    basis_rate = 0.0245  # win rate per nDCG point, the prediction's basis

    def rate(d: str, f: str = "dense", p: str = "fair_pairs") -> str:
        w = arms[(d, f, p)]["win_rate"]
        return f"{w['median']:.3f} ({w['min']:.3f} to {w['max']:.3f})"

    def med(d: str, key: str, f: str = "dense", p: str = "fair_pairs") -> float:
        return arms[(d, f, p)][key]["median"]

    def points(d: str, f: str = "dense", p: str = "fair_pairs") -> str:
        return f"{med(d, 'ndcg@10_gain', f, p) * 100:+.2f}"

    lexical = [med(d, "win_rate", "lexical") for d in ("scifact", "nfcorpus", "fiqa")]
    skip = [med(d, "win_rate", "lexical", "skip_above") for d in ("scifact", "nfcorpus", "fiqa")]
    near_half = sum(
        any(abs(e - 0.5) <= 0.003 for e in r["interleaving"]["ci95_by_query"]) for r in run["runs"]
    )
    above = {
        d: arms[(d, "dense", "fair_pairs")]["by_query_interval_above_half"]
        for d in ("scifact", "nfcorpus")
    }
    return {
        "machine": f"({o['cpu']}, {run['cpus']} vCPUs)",
        "held": f"{o['held']} of {o['of']} claims held",
        "dropped": f"{data['scifact']['train_dropped_as_test_text']} SciFact and "
        f"{data['nfcorpus']['train_dropped_as_test_text']} NFCorpus training queries",
        "encode": f"{data['scifact']['dense']['encode_seconds']:.0f} s and "
        f"{data['nfcorpus']['dense']['encode_seconds']:.0f} s",
        "null": "medians "
        + ", ".join(f"{nulls[d]['win_rate']['median']:.3f}" for d in NAMES)
        + f", none more than {math.ceil(v['null_centred'] * 1000) / 1000:.3f} from one half",
        "null_intervals": f"{v['null_intervals']} of the 15 null runs",
        "nfcorpus": f"NFCorpus {rate('nfcorpus')}",
        "scifact": f"SciFact {rate('scifact')}",
        "above": f"in {above['scifact']} of 5 SciFact seeds and {above['nfcorpus']} of 5 "
        "NFCorpus seeds",
        "ndcg": f"{med('scifact', 'ndcg@10_click_trained'):.4f} against "
        f"{med('scifact', 'ndcg@10_offline'):.4f} on SciFact ({points('scifact')} points) and "
        f"{med('nfcorpus', 'ndcg@10_click_trained'):.4f} against "
        f"{med('nfcorpus', 'ndcg@10_offline'):.4f} on NFCorpus ({points('nfcorpus')})",
        "rrf": f"RRF's {data['scifact']['rrf_reference_ndcg@10']:.4f} and "
        f"{data['nfcorpus']['rrf_reference_ndcg@10']:.4f}",
        "lexical": "lexical features alone: " + ", ".join(f"{x:.3f}" for x in lexical),
        "lexical_points": ", ".join(
            f"{points(d, 'lexical')}" for d in ("scifact", "nfcorpus", "fiqa")
        ),
        "dense_over_lexical": f"by {math.floor(v['dense_over_lexical'] * 1000) / 1000:.3f} or more",
        "skip": "skip-above pairs: " + ", ".join(f"{x:.3f}" for x in skip),
        "skip_ndcg": ", ".join(
            f"{med(d, 'ndcg@10_click_trained', 'lexical', 'skip_above'):.4f}"
            for d in ("scifact", "nfcorpus", "fiqa")
        ),
        "fair_over_skip": f"by {math.floor(v['fair_over_skip_dense'] * 100) / 100:.2f} or more",
        "spread": "each FairPairs arm's seeds were at most "
        f"{math.ceil(v['seed_spread'] * 1000) / 1000:.3f} apart",
        "borderline": f"{near_half} of the {len(run['runs'])} runs have a by-query interval "
        "with an end within 0.003 of 0.5",
        "expected": f"{0.5 + basis_rate * med('scifact', 'ndcg@10_gain') * 100:.3f} on SciFact "
        f"and {0.5 + basis_rate * med('nfcorpus', 'ndcg@10_gain') * 100:.3f} on NFCorpus",
    }


def run_and_outcome() -> tuple[dict, dict]:
    run = json.loads((RESULTS / "ltr_sim.json").read_text())
    return json.loads((RESULTS / "ltr_sim_outcome.json").read_text()), run


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o, run = run_and_outcome()
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for key, frag in outcome_fragments(o, run).items():
        assert frag in prose, (key, frag)
    assert "0.0245 of win rate per nDCG point" in " ".join(prediction()["basis"])
    # the headline as the decisions read it: one dataset clears 0.55 in every seed, one in none
    v = {c["id"]: c for c in o["claims"]}
    assert v["win55_dense_nfcorpus"]["held"] and not v["win55_dense_scifact"]["held"]
    assert o["missed"] == ["win55_dense_scifact", "win60_dense"]
    assert "does not say the bar is met" in " ".join(o["decisions"])


def test_the_committed_run_is_the_predictions_command_on_a_release_build() -> None:
    o, run = run_and_outcome()
    pred = prediction()
    assert run["machine"]["extension_build"] == "release" == o["extension_build"]
    assert run["datasets"] == ["scifact", "nfcorpus", "fiqa"]
    assert run["dense_datasets"] == ["nfcorpus", "scifact"]
    assert run["seeds"] == [17, 18, 19, 20, 21] and run["limit"] is None
    assert (run["train_users"], run["test_users"]) == (5000, 5000)
    assert "--seeds 5 --seed 17 --train-users 5000 --test-users 5000" in pred["command"]
    assert len(run["runs"]) == 5 * (2 * 2 + 2 * 2 + 1 * 2)


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "ltr_sim_outcome.json").read_text())
    (tmp_path / "ltr_sim.json").write_text((RESULTS / "ltr_sim.json").read_text())
    want = f"{committed['held']} of {committed['of']} held; missed {committed['missed']}"
    assert rescore(tmp_path, want) == {k: v for k, v in committed.items() if k not in PROSE}
    (tmp_path / "ltr_sim_outcome.json").write_text((RESULTS / "ltr_sim_outcome.json").read_text())
    assert rescore(tmp_path, want) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "ltr_sim_outcome.json").read_text()
    assert written == (RESULTS / "ltr_sim_outcome.json").read_text()
