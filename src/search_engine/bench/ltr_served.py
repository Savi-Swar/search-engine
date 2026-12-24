"""The click-trained ranker served: FairPairs logging, training and
interleaving over HTTP, with simulated users.

    uv run --group bench python -m search_engine.bench.ltr_served scifact \\
        --dense scifact --seeds 5 --out ltr_served_scifact     # one runner job
    uv run --group bench python -m search_engine.bench.ltr_served nfcorpus \\
        --dense nfcorpus --seeds 5 --out ltr_served_nfcorpus   # another
    uv run python -m search_engine.bench.ltr_served merge ltr_served \\
        ltr_served_scifact ltr_served_nfcorpus
    uv run python -m search_engine.bench.ltr_served outcome ltr_served \
        --cleared-head SHA                                   # score it

Simulated users, not real traffic: the users' clicks come from the BEIR qrels
through ``ltr_sim``'s cascade model (``ltr_sim.simulate_clicks``: a relevant
result is clicked with probability ``--p-click``, any other with
``--p-noise``, and the user stops after a click with probability
``--p-stop``). The qrels stay on the users' side of the HTTP boundary: the
server is started with the index, the documents and a click log, never the
qrels, and the ranker is trained from that click log alone
(``ltr.train_from_log``), so its features and its training inputs come only
from what the server showed and what was clicked. Per dataset and seed:

1. **Logging** (one server per pair rule). ``serve`` starts on a free port
   with ``SE_FAIRPAIRS=1`` (the ``fair_pairs`` rule) or
   ``SE_FAIRPAIRS=unswapped`` (``skip_above``, the negative arm) and its own
   click log. Simulated users issue BEIR *train* queries (the same draws as
   ``ltr_sim``: ``stream(seed, name, "train-traffic")``) to ``/search``, see
   the offline top 10 as the server shows it and click through ``POST
   /click``. The server's coin is seeded (``SE_RANDOM_SEED``) and requests go
   one at a time, so the run reproduces.
2. **Training.** ``ltr.train_from_log`` reads the server's log and writes the
   model JSON (``ltr.save_model``); its sha256 is recorded.
3. **Test** (one server per arm). ``serve`` restarts with ``SE_LTR_MODEL``
   and new simulated users issue the held-out *test* queries (``ltr_sim``'s
   ``visits_for``) to ``/search?interleave=ltr,bm25`` and click. The win rate
   is read from the server's ``/interleaving`` and checked against the
   harness's own count; ``ltr_sim.by_query_interval`` gives the by-query
   interval. Arms: ``fair_pairs`` and ``skip_above`` (their models) and the
   null control ``bm25,bm25`` (the offline ranker against itself). Each
   model's served sha256 (``/health``) must equal the file's, and the
   served ``mode=ltr`` and ``mode=bm25`` lists give nDCG@10 on the test qrels.
4. **In process** (``--twin-seeds``, the first seed by default): the same
   sequence with the same seeds and the same ``Engine`` built from the same
   environment, no HTTP and no log: votes kept in memory, weights fitted to
   them, interleaving through ``Engine.interleave_lists``. It must match the
   served run exactly (clicks, votes, weights, every query's wins); the only
   difference is the HTTP path and the log round trip.

Against ``ltr_sim`` the agreement is in distribution, not draw for draw: the
server's coin (the swaps and the team draft) is its own stream here, where
``ltr_sim`` drew it from the users' stream; the dense list is
``Hnsw.brute_force_batch`` over float32 rows with the query encoded alone
rather than a batched numpy product; and the interleaved offline list is a
top-10 search rather than the top-50 prefix. The click model, the features,
the pair rules, the training settings, the query split and the traffic are
the same. The results file is rewritten after every phase, and records the
commit it ran at (``util.run_commit``: ``git rev-parse HEAD`` and whether a
tracked file differed from it) and its own options (``config``).

``outcome`` scores a merged run against the frozen
``results/ltr_served_prediction.json`` (with its dated addendum): every
claim's value and whether it held. A claim with no value (a planned dataset,
seed or phase that is missing makes every claim reading that dataset
valueless) is not called: ``held`` None, listed in ``not_called``, never in
``missed``; ``row_decision.met`` is None when a row claim is not called or the
file does not count. Then ``config_check`` (differences from the frozen
commands, read by this harness's own parser), and ``validity``: the file is
the scored run only with no config difference, every planned dataset and
seed there, and every job at the cleared head (``--cleared-head``, a full
40-character SHA) from a clean checkout; ``counts`` repeats it.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.bench.ltr_sim import (
    by_query_interval,
    load_split,
    ndcg,
    reference,
    simulate_clicks,
    stream,
    traffic,
    visits_for,
)
from search_engine.ltr import (
    FEATURES,
    LtrModel,
    fair_pair_votes,
    fit_rows,
    save_model,
    skip_above_pairs,
    train_from_log,
)

SHOWN = 10
RULES = ("fair_pairs", "skip_above")
ARMS = ("null", "fair_pairs", "skip_above")
PAIR = {"null": ("bm25", "bm25"), "fair_pairs": ("ltr", "bm25"), "skip_above": ("ltr", "bm25")}
FAIRPAIRS_FLAG = {"fair_pairs": "1", "skip_above": "unswapped"}
EMBEDDINGS = Path(__file__).resolve().parents[3] / "data" / "embeddings"


# --- one server ----------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def reap(p: subprocess.Popen) -> None:
    """TERM, 2 s, KILL to the process group of a server this run started."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(2)


class Client:
    """One keep-alive connection; counts requests and errors (any answer but
    a 200, or none)."""

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.port, self.timeout = port, timeout
        self.conn: http.client.HTTPConnection | None = None
        self.requests = self.errors = 0

    def call(self, method: str, path: str, body: Any = None) -> Any:
        """The JSON answer of a 200, else None (counted as an error)."""
        self.requests += 1
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        try:
            if self.conn is None:
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            self.conn.request(method, path, data, headers)
            r = self.conn.getresponse()
            raw = r.read()
            if r.status == 200:
                return json.loads(raw)
        except (OSError, http.client.HTTPException, ValueError):
            if self.conn is not None:
                self.conn.close()
            self.conn = None
        self.errors += 1
        return None

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()


SERVER_ENV_DROP = (
    "SE_PUBLIC",
    "SE_LIVE_INDEX",
    "SE_LIVE_BASE",
    "SE_CRAWL_INTERVAL",
    "SE_INTERLEAVE",
    "SE_FAIRPAIRS",
    "SE_LTR_MODEL",
    "SE_LTR_FEATURES",
    "SE_RANDOM_SEED",
    "SE_DENSE_INDEX",
    "SE_DENSE_IDS",
    "SE_DENSE_MODEL",
    "SE_DENSE_DEVICE",
    "SE_DENSE_ONNX",
    "SE_SPELLER",
    "SE_AUTOCOMPLETE",
    "SE_HANDLER_THREADS",
    "SE_REFRESH_INTERVAL",
    "SE_MERGE_POLICY",
)


def server_env(world: dict, **extra: str) -> dict[str, str]:
    """The environment of one server: the dataset's files plus ``extra``.
    Never a qrels path: the server cannot see the users' relevance labels."""
    env = {**world["env"], **extra}
    if any("qrels" in v for v in env.values()):
        raise ValueError(f"a server setting names qrels: {env}")
    return env


@contextlib.contextmanager
def serve(env: Mapping[str, str], timeout: float = 600.0) -> Iterator[int]:
    """A ``serve`` process (one uvicorn worker) on a free port with ``env``."""
    port = free_port()
    full = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROP}
    full.update(env)
    full["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-B", "-m", "uvicorn", "search_engine.serve:app"]
    cmd += ["--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"]
    cmd += ["--no-access-log"]
    p = subprocess.Popen(cmd, env=full, start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"serve exited with {p.returncode} at start")
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    c.close()
                    break
                c.close()
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("serve did not answer /health in time")
            time.sleep(0.2)
        yield port
    finally:
        reap(p)


def search_path(text: str, **params: str) -> str:
    return "/search?" + urllib.parse.urlencode({"q": text, "k": str(SHOWN), **params})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the phases ----------------------------------------------------------------


def log_phase(
    world: dict, seed: int, rule: str, users: int, click: Mapping[str, float], work: Path
) -> dict:
    """Simulated users on the train queries against a FairPairs-logging
    server; then the model trained from its log."""
    name = world["name"]
    log = work / f"clicks-{seed}-{rule}.jsonl"
    log.unlink(missing_ok=True)
    env = server_env(
        world,
        SE_CLICK_LOG=str(log),
        SE_FAIRPAIRS=FAIRPAIRS_FLAG[rule],
        SE_RANDOM_SEED=f"{seed}/{name}/present/{rule}",
    )
    visits = traffic(list(world["train_q"]), users, stream(seed, name, "train-traffic"))
    rng = stream(seed, name, "train", rule)
    clicks = 0
    t0 = time.perf_counter()
    with serve(env) as port:
        c = Client(port)
        for q in visits:
            r = c.call("GET", search_path(world["train_q"][q]))
            if r is None or not r.get("query_id") or r.get("interleave") is not None:
                if r is not None:
                    c.errors += 1  # answered, but not as a FairPairs presentation
                continue
            shown = [h["doc_id"] for h in r["hits"]]
            for rank in simulate_clicks(shown, world["train_rel"].get(q, {}), rng, **click):
                c.call("POST", "/click", {"query_id": r["query_id"], "doc_id": shown[rank - 1]})
                clicks += 1
        c.close()
    model = work / f"model-{seed}-{rule}.json"
    ranker, info = train_from_log(log, rule)
    sha = save_model(model, ranker, info) if info["feature_set"] else None
    return {
        "rule": rule,
        "sessions": len(visits),
        "requests": c.requests,
        "errors": c.errors,
        "clicks_sent": clicks,
        "training": info,
        "weights": dict(zip(FEATURES, map(float, ranker.w), strict=True)),
        "model": str(model),
        "model_sha256": sha,
        "seconds": time.perf_counter() - t0,
    }


def test_phase(
    world: dict,
    seed: int,
    arm: str,
    users: int,
    click: Mapping[str, float],
    work: Path,
    model: str | None,
) -> tuple[dict, dict[str, list[int]]]:
    """Simulated users on the test queries against an interleaving server."""
    name = world["name"]
    log = work / f"clicks-{seed}-test-{arm}.jsonl"
    log.unlink(missing_ok=True)
    extra = {"SE_CLICK_LOG": str(log), "SE_RANDOM_SEED": f"{seed}/{name}/test/{arm}"}
    if model is not None:
        extra["SE_LTR_MODEL"] = model
    env = server_env(world, **extra)
    pair = PAIR[arm]
    visits = visits_for(world, seed, users)
    rng = stream(seed, name, "test-clicks", arm)
    wins: dict[str, list[int]] = {}
    clicks = 0
    t0 = time.perf_counter()
    with serve(env) as port:
        c = Client(port)
        health = c.call("GET", "/health") or {}
        for q in visits:
            r = c.call("GET", search_path(world["test_q"][q], interleave=",".join(pair)))
            if r is None or not r.get("query_id") or r.get("interleave") != list(pair):
                if r is not None:
                    c.errors += 1  # answered, but not as this arm's interleaving
                continue
            shown = [h["doc_id"] for h in r["hits"]]
            teams = [h["team"] for h in r["hits"]]
            credit = {"a": 0, "b": 0}
            for rank in simulate_clicks(shown, world["test_rel"].get(q, {}), rng, **click):
                c.call("POST", "/click", {"query_id": r["query_id"], "doc_id": shown[rank - 1]})
                credit[teams[rank - 1]] += 1
                clicks += 1
            w = wins.setdefault(q, [0, 0])
            if credit["a"] > credit["b"]:
                w[0] += 1
            elif credit["b"] > credit["a"]:
                w[1] += 1
        result = c.call(
            "GET",
            "/interleaving?" + urllib.parse.urlencode({"ranker_a": pair[0], "ranker_b": pair[1]}),
        )
        served: dict[str, list[str]] = {}
        mode = pair[0]
        for q, text in world["test_q"].items():
            r = c.call("GET", search_path(text, mode=mode))
            served[q] = [h["doc_id"] for h in r["hits"]] if r else []
        c.close()
    own = [sum(w[0] for w in wins.values()), sum(w[1] for w in wins.values())]
    if result is None or own != [result["wins_a"], result["wins_b"]]:
        raise RuntimeError(
            f"{name} seed {seed} {arm}: the harness counted {own}, the server {result}"
        )
    result["ci95_by_query"] = by_query_interval(wins, f"{seed}/{name}/served/{arm}")
    ltr = (health.get("ltr") or {}).get("model_sha256")
    row = {
        "arm": arm,
        "pair": list(pair),
        "sessions": len(visits),
        "requests": c.requests,
        "errors": c.errors,
        "clicks_sent": clicks,
        "interleaving": result,
        "model": model,
        "model_sha256_file": sha256(Path(model)) if model else None,
        "model_sha256_served": ltr,
        f"ndcg@10_test_{mode}": ndcg(served, world["test_rel"]),
        "seconds": time.perf_counter() - t0,
    }
    return row, wins


# --- the same sequence in process ------------------------------------------------


@contextlib.contextmanager
def environ(env: Mapping[str, str]) -> Iterator[None]:
    """``os.environ`` with ``SERVER_ENV_DROP`` removed and ``env`` set."""
    saved = dict(os.environ)
    try:
        for k in SERVER_ENV_DROP:
            os.environ.pop(k, None)
        os.environ.update(env)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def engine_for(env: Mapping[str, str]):
    """The ``Engine`` a server with ``env`` builds (``Engine.from_env``)."""
    from search_engine.serve import Engine

    with environ(env):
        return Engine.from_env()


def twin(
    world: dict,
    seed: int,
    users_train: int,
    users_test: int,
    click: Mapping[str, float],
    work: Path,
) -> dict:
    """The served sequence of one seed in process: no HTTP, no click log for
    training (votes in memory) and no model file (weights in memory)."""
    name = world["name"]
    out: dict = {"log": {}, "test": {}}
    weights: dict[str, np.ndarray] = {}
    visits = traffic(list(world["train_q"]), users_train, stream(seed, name, "train-traffic"))
    for rule in RULES:
        e = engine_for(
            server_env(
                world,
                SE_CLICK_LOG=str(work / "twin-unused.jsonl"),
                SE_FAIRPAIRS=FAIRPAIRS_FLAG[rule],
                SE_RANDOM_SEED=f"{seed}/{name}/present/{rule}",
            )
        )
        rng = stream(seed, name, "train", rule)
        rows: list[np.ndarray] = []
        clicks = 0
        for q in visits:
            shown_scored, pairs, feats = e.fair_pairs_presentation(world["train_q"][q], SHOWN)
            shown = [d for d, _ in shown_scored]
            ranks = simulate_clicks(shown, world["train_rel"].get(q, {}), rng, **click)
            clicks += len(ranks)
            clicked = {shown[r - 1] for r in ranks}
            if rule == "fair_pairs":
                votes = fair_pair_votes(shown, pairs, clicked)
            else:
                votes = skip_above_pairs(shown, clicked)
            by_doc = {d: np.asarray(f, dtype=np.float64) for d, f in zip(shown, feats, strict=True)}
            rows.extend(by_doc[a] - by_doc[b] for a, b in votes)
        diffs = np.array(rows) if rows else np.zeros((0, len(FEATURES)))
        ranker, _ = fit_rows(diffs)
        weights[rule] = ranker.w
        out["log"][rule] = {"clicks": clicks, "pairs": len(rows), "weights": ranker.w.tolist()}
    visits_t = visits_for(world, seed, users_test)
    for arm in ARMS:
        extra = {
            "SE_CLICK_LOG": str(work / "twin-unused.jsonl"),
            "SE_RANDOM_SEED": f"{seed}/{name}/test/{arm}",
        }
        if arm != "null":
            # built as the served arm's server is, then given the weights
            # fitted here in memory in place of the served file's
            extra["SE_LTR_MODEL"] = str(work / f"model-{seed}-{arm}.json")
        e = engine_for(server_env(world, **extra))
        if arm != "null":
            assert e.ltr_feature_set is not None
            e.ltr = LtrModel(tuple(map(float, weights[arm])), e.ltr_feature_set, "in-process")
        rng = stream(seed, name, "test-clicks", arm)
        wins: dict[str, list[int]] = {}
        for q in visits_t:
            shown, teams = e.interleave_lists(world["test_q"][q], PAIR[arm], SHOWN)
            credit = {"a": 0, "b": 0}
            for rank in simulate_clicks(shown, world["test_rel"].get(q, {}), rng, **click):
                credit[teams[rank - 1]] += 1
            w = wins.setdefault(q, [0, 0])
            if credit["a"] > credit["b"]:
                w[0] += 1
            elif credit["b"] > credit["a"]:
                w[1] += 1
        out["test"][arm] = wins
    return out


def compare(served: dict, wins: dict[str, dict], tw: dict) -> dict:
    """Where the served run and the in-process one differ (all zero when
    they agree)."""
    weight_diff = 0.0
    count_diffs = 0
    for rule in RULES:
        s, t = served["log"][rule], tw["log"][rule]
        count_diffs += (s["clicks_sent"] != t["clicks"]) + (s["training"]["pairs"] != t["pairs"])
        sw = np.array([s["weights"][f] for f in FEATURES])
        weight_diff = max(weight_diff, float(np.max(np.abs(sw - np.array(t["weights"])))))
    queries = sum(
        q_wins != tw["test"][arm].get(q) for arm in ARMS for q, q_wins in wins[arm].items()
    ) + sum(q not in wins[arm] for arm in ARMS for q in tw["test"][arm])
    return {
        "count_mismatches": int(count_diffs),
        "max_abs_weight_diff": weight_diff,
        "query_win_mismatches": int(queries),
        "mismatches": int(count_diffs + queries + (weight_diff != 0.0)),
    }


# --- datasets ------------------------------------------------------------------


def make_encoder(device: str):
    from search_engine.bench.ltr_sim import make_encoder as ltr_sim_encoder

    return ltr_sim_encoder(device)


def prepare(name: str, args: argparse.Namespace, encoder=None) -> dict:
    """A dataset's split (``ltr_sim.load_split``) and the files a server
    loads: the BM25 index, the documents and, with ``encoder``, the corpus
    vectors in an ``Hnsw`` file (the server's dense features search it
    exactly) and the encoder's name."""
    from search_engine import Hnsw, InvertedIndex
    from search_engine.beir import download, iter_corpus

    t0 = time.perf_counter()
    d = download(name)
    split = load_split(d, args.limit)
    work = Path(args.work) / name
    work.mkdir(parents=True, exist_ok=True)
    docs_path = work / "docs.jsonl"
    shutil.copyfile(d / "corpus.jsonl", docs_path)
    docs = dict(iter_corpus(d))
    ix = InvertedIndex(0.9, 0.4)
    for i, t in docs.items():
        ix.add(i, t)
    ix.build()
    ix.save(str(work / "lexical.idx"))
    env = {
        "SE_LEXICAL_INDEX": str(work / "lexical.idx"),
        "SE_DOCS": str(docs_path),
        "SE_EAGER_ENGINE": "1",
        "SE_LTR_FEATURES": "lexical",
    }
    info: dict = {
        "docs": len(docs),
        "train_queries": len(split["train_q"]),
        "test_queries": len(split["test_q"]),
        "train_dropped_as_test_text": split["train_dropped"],
        "train_test_overlap": split["overlap"],
        "train_test_shared_ids": len(set(split["train_q"]) & set(split["test_q"])),
        "bm25_reference_ndcg@10": reference(name, "beir_bm25.json", lambda r: r["ndcg@10"]),
    }
    if encoder is not None:
        from search_engine.dense import DEFAULT_MODEL, encode_corpus_cached

        cache = EMBEDDINGS / f"{name}.{DEFAULT_MODEL.replace('/', '_')}.npy"
        cached = cache.exists()
        t1 = time.perf_counter()
        emb = encode_corpus_cached(encoder, docs, cache)
        info["dense"] = {"corpus_from_cache": cached, "encode_seconds": time.perf_counter() - t1}
        Hnsw(np.ascontiguousarray(emb, dtype=np.float32)).save(str(work / "dense.hnsw"))
        (work / "dense_ids.json").write_text(json.dumps(list(docs)))
        env.update(
            {
                "SE_DENSE_INDEX": str(work / "dense.hnsw"),
                "SE_DENSE_IDS": str(work / "dense_ids.json"),
                "SE_DENSE_MODEL": DEFAULT_MODEL,
                "SE_DENSE_DEVICE": args.device,
                "SE_LTR_FEATURES": "dense",
            }
        )
    info["prepare_seconds"] = time.perf_counter() - t0
    return {
        "name": name,
        **{k: split[k] for k in ("train_q", "train_rel", "test_q", "test_rel")},
        "env": env,
        "features": env["SE_LTR_FEATURES"],
        "work": work,
        "info": info,
    }


def run_seed(world: dict, seed: int, args: argparse.Namespace, save) -> tuple[dict, dict]:
    """Every phase of one dataset and seed, saving after each."""
    click = {"p_click": args.p_click, "p_noise": args.p_noise, "p_stop": args.p_stop}
    row: dict = {
        "dataset": world["name"],
        "features": world["features"],
        "seed": seed,
        "log": {},
        "test": {},
    }
    raw: dict = {}
    for rule in RULES:
        row["log"][rule] = log_phase(world, seed, rule, args.train_users, click, world["work"])
        save(row, raw)
    wins = {}
    for arm in ARMS:
        model = None if arm == "null" else row["log"][arm]["model"]
        row["test"][arm], wins[arm] = test_phase(
            world, seed, arm, args.test_users, click, world["work"], model
        )
        raw[f"{world['name']}/{arm}/{seed}"] = wins[arm]
        save(row, raw)
    if seed in args.twin:
        tw = twin(world, seed, args.train_users, args.test_users, click, world["work"])
        row["in_process"] = compare(row, wins, tw)
        save(row, raw)
    return row, raw


# --- summary and claims -----------------------------------------------------------


def spread(values: Sequence[float | None]) -> dict | None:
    if not values or any(v is None for v in values):
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summary(payload: dict) -> dict:
    """Per dataset and arm: median, min and max over seeds of the win rate,
    decided impressions, how many seeds' by-query interval lies above or below
    one half and how many seeds' normal interval excludes it; nDCG@10 of the
    served lists; and the run's request and error totals."""
    by: dict[tuple[str, str], list[dict]] = {}
    for r in payload["runs"]:
        for arm, t in r["test"].items():
            by.setdefault((r["dataset"], arm), []).append({**t, "_row": r})
    arms = []
    for (dataset, arm), ts in by.items():
        inter = [t["interleaving"] for t in ts]
        by_q = [i["ci95_by_query"] for i in inter if i.get("ci95_by_query")]
        known = [i for i in inter if i["win_rate_a"] is not None]
        key = "ndcg@10_test_bm25" if arm == "null" else "ndcg@10_test_ltr"
        arms.append(
            {
                "dataset": dataset,
                "arm": arm,
                "seeds": len(ts),
                "win_rate": spread([i["win_rate_a"] for i in inter]),
                "decided": spread([i["decided"] for i in inter]),
                "by_query_interval_above_half": sum(lo > 0.5 for lo, _ in by_q),
                "by_query_interval_below_half": sum(hi < 0.5 for _, hi in by_q),
                "interval_excludes_half": sum(
                    i["ci95_low"] > 0.5 or i["ci95_high"] < 0.5 for i in known
                ),
                "ndcg@10": spread([t.get(key) for t in ts]),
            }
        )
    requests = errors = 0
    for r in payload["runs"]:
        for phase in (*r["log"].values(), *r["test"].values()):
            requests += phase["requests"]
            errors += phase["errors"]
    return {"arms": arms, "requests": requests, "errors": errors}


# The frozen claims (results/ltr_served_prediction.json), as (id, what,
# comparison, bound): see ``claim_values``. Bounds come from ltr_sim's
# committed outcome (pinned in tests/test_ltr_served_outcome.py), never from a run of
# this harness. "Median" is over seeds.
CLAIMS = (
    ("split_disjoint", "test queries sharing an id or text with a training query", "eq", 0),
    ("zero_errors", "requests answered with anything but a 200, or not at all", "eq", 0),
    ("served_model_is_trained", "test arms whose served sha256 differs from the file's", "eq", 0),
    ("served_equals_in_process", "differences from the in-process run at the twin seeds", "eq", 0),
    (
        "offline_is_published_bm25",
        "served offline nDCG@10 against results/beir_bm25.json, largest gap",
        "le",
        0.0005,
    ),
    ("null_centred", "null control: median win rate off 0.5, largest over datasets", "le", 0.015),
    ("null_intervals", "null control: runs whose 95% interval excludes 0.5", "le", 2),
    (
        "near_sim_nfcorpus",
        "nfcorpus, fair pairs: served median minus ltr_sim's, absolute",
        "le",
        0.0326,
    ),
    (
        "near_sim_scifact",
        "scifact, fair pairs: served median minus ltr_sim's, absolute",
        "le",
        0.0159,
    ),
    (
        "served_beats_offline",
        "fair pairs: share of runs whose by-query interval lies above 0.5",
        "ge",
        0.8,
    ),
    ("win55_nfcorpus", "nfcorpus, fair pairs: median win rate", "ge", 0.55),
    ("scifact_under_55", "scifact, fair pairs: median win rate", "lt", 0.55),
    ("skip_above_reverses", "skip-above: highest median win rate of a dataset", "le", 0.35),
    (
        "fair_over_skip",
        "fair pairs minus skip-above median win rate, lowest over datasets",
        "ge",
        0.05,
    ),
    (
        "ndcg_gain",
        "fair pairs: served ltr median nDCG@10 minus the served offline's, lowest",
        "ge",
        0.02,
    ),
)

# ltr_sim's committed dense fair-pairs medians (results/ltr_sim_outcome.json),
# the reference of the near_sim claims; pinned in tests/test_ltr_served_outcome.py.
SIM_MEDIANS = {"nfcorpus": 0.5945704057279236, "scifact": 0.5407775504238527}


def claim_values(run: dict) -> dict[str, float | None]:
    """The value each claim compares with its bound (None: the run has no such
    arm, which never holds)."""
    s = summary(run)
    arms = {(a["dataset"], a["arm"]): a for a in s["arms"]}
    datasets = list(dict.fromkeys(a["dataset"] for a in s["arms"]))

    def med(dataset: str, arm: str, key: str = "win_rate") -> float | None:
        v = arms.get((dataset, arm), {}).get(key)
        return None if v is None else v["median"]

    def over(fn, values: Sequence[float | None]) -> float | None:
        return None if not values or any(v is None for v in values) else fn(values)

    def near(dataset: str) -> float | None:
        m = med(dataset, "fair_pairs")
        return None if m is None else abs(m - SIM_MEDIANS[dataset])

    data = run["data"]
    runs = run["runs"]
    fair = [r["test"]["fair_pairs"] for r in runs if "fair_pairs" in r["test"]]
    twins = [r["in_process"] for r in runs if "in_process" in r]
    gaps = []
    for d in datasets:
        ref = data[d].get("bm25_reference_ndcg@10")
        m = med(d, "null", "ndcg@10")
        gaps.append(None if ref is None or m is None else abs(m - ref))
    return {
        "split_disjoint": sum(
            data[d]["train_test_overlap"] + data[d]["train_test_shared_ids"] for d in datasets
        ),
        "zero_errors": s["errors"],
        "served_model_is_trained": sum(
            t["model_sha256_file"] != t["model_sha256_served"]
            for r in runs
            for arm, t in r["test"].items()
            if arm != "null"
        ),
        "served_equals_in_process": sum(t["mismatches"] for t in twins) if twins else None,
        "offline_is_published_bm25": over(max, gaps),
        "null_centred": over(
            max, [None if med(d, "null") is None else abs(med(d, "null") - 0.5) for d in datasets]
        ),
        "null_intervals": sum(arms[(d, "null")]["interval_excludes_half"] for d in datasets)
        if all((d, "null") in arms for d in datasets) and datasets
        else None,
        "near_sim_nfcorpus": near("nfcorpus"),
        "near_sim_scifact": near("scifact"),
        "served_beats_offline": None
        if not fair
        else sum(
            bool(t["interleaving"]["ci95_by_query"]) and t["interleaving"]["ci95_by_query"][0] > 0.5
            for t in fair
        )
        / len(fair),
        "win55_nfcorpus": med("nfcorpus", "fair_pairs"),
        "scifact_under_55": med("scifact", "fair_pairs"),
        "skip_above_reverses": over(max, [med(d, "skip_above") for d in datasets]),
        "fair_over_skip": over(
            min,
            [
                None
                if med(d, "fair_pairs") is None or med(d, "skip_above") is None
                else med(d, "fair_pairs") - med(d, "skip_above")
                for d in datasets
            ],
        ),
        "ndcg_gain": over(
            min,
            [
                None
                if med(d, "fair_pairs", "ndcg@10") is None or med(d, "null", "ndcg@10") is None
                else med(d, "fair_pairs", "ndcg@10") - med(d, "null", "ndcg@10")
                for d in datasets
            ],
        ),
    }


PREDICTION = "ltr_served_prediction"  # frozen once pushed

# The frozen row decision: the served loop reproduces ltr_sim's simulated
# result. No outcome meets the roadmap row, whose 55% is about real users.
ROW = [
    "split_disjoint",
    "zero_errors",
    "served_model_is_trained",
    "served_equals_in_process",
    "null_centred",
    "near_sim_nfcorpus",
    "near_sim_scifact",
    "served_beats_offline",
]
# claims that read one dataset; every other claim reads all planned datasets
DATASET_OF = {
    "near_sim_nfcorpus": "nfcorpus",
    "win55_nfcorpus": "nfcorpus",
    "near_sim_scifact": "scifact",
    "scifact_under_55": "scifact",
}
OPS = {
    "eq": lambda a, b: a == b,
    "ge": lambda a, b: a >= b,
    "le": lambda a, b: a <= b,
    "lt": lambda a, b: a < b,
}
# the harness options a job's config records and config_check compares
CONFIG_KEYS = (
    "datasets",
    "dense",
    "device",
    "seeds",
    "seed",
    "twin_seeds",
    "train_users",
    "test_users",
    "p_click",
    "p_noise",
    "p_stop",
    "limit",
    "out",
)
# what merge keeps of each job, by part name
PART_KEYS = ("config", "phase", "commit", "commit_source", "commit_dirty")
LOG_KEYS = ("requests", "errors")
TEST_KEYS = ("requests", "errors", "interleaving", "model_sha256_file", "model_sha256_served")
INTERLEAVING_KEYS = ("win_rate_a", "decided", "ci95_low", "ci95_high", "ci95_by_query")
DATA_KEYS = ("train_test_overlap", "train_test_shared_ids", "bm25_reference_ndcg@10")


def check_claims(prediction: dict) -> None:
    """The prediction's claims are ``CLAIMS`` (ids, comparisons and bounds)
    and its row decision is ``ROW``; anything else is a scorer that does not
    match the frozen file."""
    mine = [(c[0], c[2], c[3]) for c in CLAIMS]
    theirs = [(c.get("id"), c.get("op"), c.get("bound")) for c in prediction.get("claims", [])]
    if mine != theirs:
        raise ValueError(f"prediction claims {theirs} differ from the scorer's {mine}")
    if prediction.get("row_decision", {}).get("met_if_all_hold") != ROW:
        raise ValueError("prediction row decision differs from the scorer's")


def command_args(command: str) -> dict[str, Any]:
    """One frozen command line's harness options, parsed by this harness's
    own parser (the last ``&&`` step runs the module)."""
    words = shlex.split(command.split("&&")[-1])
    i = words.index("search_engine.bench.ltr_served")
    args = vars(parser().parse_args(words[i + 1 :]))
    return {k: args[k] for k in CONFIG_KEYS}


def planned(prediction: dict) -> dict[str, dict[str, Any]]:
    """The frozen commands' options by their ``--out`` (one job each)."""
    jobs = [command_args(c) for c in prediction["run"]["command"]]
    return {a["out"]: a for a in jobs}


def plan_cells(prediction: dict) -> list[tuple[str, int, bool]]:
    """Every (dataset, seed, in-process twin?) the frozen commands run."""
    out = []
    for a in planned(prediction).values():
        seeds = [a["seed"] + i for i in range(a["seeds"])]
        for d in a["datasets"]:
            out += [(d, s, s in seeds[: a["twin_seeds"]]) for s in seeds]
    return out


def part_records(run: dict) -> dict[Any, dict]:
    """Each job's config, phase and commit by part name: a merged file keeps
    them under ``part_records``; a job's own file is one part."""
    if "part_records" in run:
        return run["part_records"]
    return {(run.get("config") or {}).get("out"): {k: run.get(k) for k in PART_KEYS}}


def missing_cells(run: dict, prediction: dict) -> list[str]:
    """What the plan needs that the run lacks: a dataset's data, a seed's row,
    a phase of it, or a key a claim reads. A row repeated for one dataset and
    seed is refused (not the planned design)."""
    return [text for _, text in gaps_by_dataset(run, prediction)]


def gaps_by_dataset(run: dict, prediction: dict) -> list[tuple[str, str]]:
    """``missing_cells`` with the dataset each gap belongs to."""
    seen = [(r.get("dataset"), r.get("seed")) for r in run.get("runs", [])]
    dup = sorted({x for x in seen if seen.count(x) > 1}, key=str)
    if dup:
        raise ValueError(f"run file repeats a dataset and seed: {dup}")
    rows = dict(zip(seen, run.get("runs", []), strict=True))
    out = []
    for d in dict.fromkeys(c[0] for c in plan_cells(prediction)):
        data = run.get("data", {}).get(d)
        if data is None or any(k not in data for k in DATA_KEYS):
            out.append((d, f"{d}: data missing"))
    for d, seed, twin_seed in plan_cells(prediction):
        r = rows.get((d, seed))
        if r is None:
            out.append((d, f"{d} seed {seed}: missing"))
            continue
        for rule in RULES:
            ph = r.get("log", {}).get(rule)
            if ph is None or any(k not in ph for k in LOG_KEYS):
                out.append((d, f"{d} seed {seed}: log {rule} missing"))
        for arm in ARMS:
            t = r.get("test", {}).get(arm)
            key = "ndcg@10_test_bm25" if arm == "null" else "ndcg@10_test_ltr"
            if (
                t is None
                or any(k not in t for k in (*TEST_KEYS, key))
                or any(k not in t["interleaving"] for k in INTERLEAVING_KEYS)
            ):
                out.append((d, f"{d} seed {seed}: test {arm} missing"))
        if twin_seed and "mismatches" not in (r.get("in_process") or {}):
            out.append((d, f"{d} seed {seed}: in-process twin missing"))
    return out


def readable(run: dict, prediction: dict) -> tuple[dict, set[str]]:
    """The run cut to what the scorer reads: planned rows of datasets with
    nothing missing, and the datasets that have a gap."""
    cells = {(d, s) for d, s, _ in plan_cells(prediction)}
    bad = {d for d, _ in gaps_by_dataset(run, prediction)}
    names = {d for d, _ in cells} - bad
    kept = {
        **run,
        "runs": [
            r
            for r in run.get("runs", [])
            if (r.get("dataset"), r.get("seed")) in cells and r.get("dataset") in names
        ],
        "data": {d: v for d, v in run.get("data", {}).items() if d in names},
    }
    return kept, bad


def claim_list(run: dict, prediction: dict) -> list[dict]:
    """Every claim's value, bound and whether it held. Only planned rows are
    read; a dataset with anything missing (``missing_cells``) leaves every
    claim that reads it without a value, and a claim without a value is not
    called: ``held`` is None, neither held nor missed."""
    check_claims(prediction)
    cells = {(d, s) for d, s, _ in plan_cells(prediction)}
    kept, bad = readable(run, prediction)
    values = claim_values(kept)
    bounds = {c["id"]: c for c in prediction["claims"]}
    out = []
    for cid, what, op, bound in CLAIMS:
        reads = {DATASET_OF[cid]} if cid in DATASET_OF else {c[0] for c in cells}
        v = None if reads & bad else values[cid]
        held = None if v is None else OPS[op](v, bound)
        out.append(
            {
                "id": cid,
                "what": bounds[cid].get("what", what),
                "value": v,
                "op": op,
                "bound": bound,
                "held": held,
            }
        )
    return out


def config_check(run: dict, prediction: dict) -> list[str]:
    """Where the run's jobs differ from the frozen commands (options as this
    harness's parser reads them, an unfinished job, a job no command names).
    Reported, never a claim; any entry makes the run not count."""
    want = planned(prediction)
    parts = part_records(run)
    out = []
    for name, args in want.items():
        rec = parts.get(name)
        if rec is None:
            out.append(f"{name}: no job file from the frozen command")
            continue
        c = rec.get("config") or {}
        for k in CONFIG_KEYS:
            if k not in c or c[k] != args[k]:
                out.append(f"{name}.{k}: run {c.get(k, '(missing)')!r}, predicted {args[k]!r}")
        if rec.get("phase") != "done":
            out.append(f"{name}: phase {rec.get('phase')!r}, not 'done'")
    out += [f"{n}: a job no frozen command names" for n in parts if n not in want]
    return out


HEAD = re.compile(r"[0-9a-f]{40}")
VALIDITY = (
    "The result counts only if config_check is empty (every job from its frozen command, "
    "finished), every planned dataset, seed and phase is there, and every job file was "
    "written at the cleared head (a full 40-character lowercase SHA, --cleared-head) from a "
    "clean checkout (commit_dirty false: no tracked file differed from the commit, staged "
    "or not; untracked files do not count); both jobs therefore share one commit."
)


def validity(
    run: dict, issues: list[str], gaps: list[str], cleared_head: str | None
) -> dict[str, Any]:
    """Whether this file is the scored run: ``VALIDITY`` in code."""
    reasons = list(issues) + [f"missing: {g}" for g in gaps]
    if cleared_head is None:
        reasons.append("no cleared head given (--cleared-head)")
    elif not HEAD.fullmatch(cleared_head):
        reasons.append(f"cleared head {cleared_head!r} is not a full 40-character SHA")
    parts = part_records(run)
    commits = {name: rec.get("commit") for name, rec in parts.items()}
    if len(set(commits.values())) > 1:
        reasons.append(f"the jobs ran at different commits: {commits}")
    records = {"run": run}
    if "part_records" in run:
        records |= {f"part {n}": r for n, r in parts.items()}
    for name, rec in records.items():
        head_ok = cleared_head is not None and HEAD.fullmatch(cleared_head)
        if head_ok and rec.get("commit") != cleared_head:
            reasons.append(
                f"{name}: commit {rec.get('commit')!r} is not the cleared head {cleared_head!r}"
            )
        dirty = rec.get("commit_dirty")
        if dirty is not False:
            reasons.append(
                f"{name}: checkout dirty at the start (a tracked file differed from the commit)"
                if dirty is True
                else f"{name}: commit_dirty is {dirty!r}, not false"
            )
    return {
        "valid": not reasons,
        "rule": VALIDITY,
        "commit": run.get("commit"),
        "commit_source": run.get("commit_source"),
        "commit_dirty": run.get("commit_dirty"),
        "part_commits": commits,
        "cleared_head": cleared_head,
        "reasons": reasons,
    }


def row_met(by: Mapping[str, dict], counts: bool) -> bool | None:
    """The row decision: None (not called) when the file does not count or
    any row claim has no value, else whether every row claim held."""
    if not counts or any(by[c]["held"] is None for c in ROW):
        return None
    return all(by[c]["held"] is True for c in ROW)


def score(run: dict, prediction: dict, cleared_head: str | None = None) -> dict[str, Any]:
    claims = claim_list(run, prediction)
    by = {c["id"]: c for c in claims}
    gaps = missing_cells(run, prediction)
    issues = config_check(run, prediction)
    valid = validity(run, issues, gaps, cleared_head)
    return {
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        # no value: a planned dataset, seed or phase is missing (see missing)
        "not_called": [c["id"] for c in claims if c["held"] is None],
        "row_decision": {"met_if_all_hold": ROW, "met": row_met(by, valid["valid"])},
        # whether this file is the scored run at all (validity.valid)
        "counts": valid["valid"],
        "missing": gaps,
        "config_check": issues,
        "validity": valid,
        # over the rows the claims read (planned, complete datasets)
        "summary": summary(readable(run, prediction)[0]),
        "cpu": run.get("machine", {}).get("cpu"),
        "extension_build": run.get("machine", {}).get("extension_build"),
    }


def outcome(
    name: str = "ltr_served",
    prediction: Path | None = None,
    results: Path | None = None,
    cleared_head: str | None = None,
) -> dict:
    """Score ``<results>/<name>.json`` against the frozen prediction into
    ``<results>/<name>_outcome.json``, keeping any prose keys already there."""
    from search_engine.bench.util import RESULTS_DIR, write_atomic

    res = results or RESULTS_DIR
    pred_path = prediction or RESULTS_DIR / f"{PREDICTION}.json"
    pred = json.loads(pred_path.read_text())
    run = json.loads((res / f"{name}.json").read_text())
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {"prediction": pred_path.name, **score(run, pred, cleared_head)}
    out.update({k: old[k] for k in PROSE if k in old})
    write_atomic(path, (json.dumps(out, indent=2) + "\n").encode())
    return out


PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")


# --- the command ------------------------------------------------------------------


def persist(name: str, payload: dict, raw: dict) -> Path:
    """Save the run and each arm's wins by test query (``<name>_raw.json.gz``);
    copy both to ``SE_KEEP_DIR`` (or ``OUT``) when set."""
    from search_engine.bench.util import RESULTS_DIR, save, write_atomic

    path = save(name, payload)
    raw_path = write_atomic(RESULTS_DIR / f"{name}_raw.json.gz", raw_bytes(raw))
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        for p in (path, raw_path):
            write_atomic(Path(keep) / p.name, p.read_bytes())
    return path


def raw_bytes(raw: dict) -> bytes:
    """The raw file's bytes: each arm's wins by test query, gzipped with no
    name or time in the header, so the same wins give the same bytes."""
    data = json.dumps({"wins_by_query": raw, "columns": ["team_a", "team_b"]}).encode()
    return gzip.compress(data, mtime=0)


# settings every part of a merged run must share
SHARED = ("scope", "offline_ranker", "click_model", "features", "shown", "train_users")
SHARED += ("test_users", "seeds", "twin_seeds", "limit")


def merge(out: str, parts: Sequence[str], results: Path | None = None) -> Path:
    """Join the per-dataset runs (one runner job each) into ``<out>.json``:
    the same settings in every part, no dataset twice; each part's machine is
    kept under ``machines``, and the summary is recomputed. The raw files are
    joined the same way."""
    from search_engine.bench.util import RESULTS_DIR, write_atomic

    res = results or RESULTS_DIR
    runs = [json.loads((res / f"{n}.json").read_text()) for n in parts]
    if not runs:
        raise ValueError("nothing to merge")
    if missing := [k for k in SHARED if k not in runs[0]]:
        raise ValueError(f"{parts[0]} lacks {missing}")
    for n, r in zip(parts, runs, strict=True):
        differ = [k for k in SHARED if k not in r or r[k] != runs[0].get(k)]
        if differ:
            raise ValueError(f"{n} differs from {parts[0]} in {differ}")
    commits = {n: r.get("commit") for n, r in zip(parts, runs, strict=True)}
    if len(set(commits.values())) != 1:
        raise ValueError(f"the parts ran at different commits: {commits}")
    seen: dict[str, str] = {}
    for n, r in zip(parts, runs, strict=True):
        for d in r["datasets"]:
            if d in seen:
                raise ValueError(f"{d} is in both {seen[d]} and {n}")
            seen[d] = n
    merged = {k: runs[0][k] for k in SHARED}
    merged.update(
        {
            "parts": list(parts),
            "machine": runs[0]["machine"],
            "machines": {n: r["machine"] for n, r in zip(parts, runs, strict=True)},
            "where": [r.get("where") for r in runs],
            "datasets": [d for r in runs for d in r["datasets"]],
            "dense_datasets": sorted(d for r in runs for d in r["dense_datasets"]),
            "encoder": next((r["encoder"] for r in runs if r.get("encoder")), None),
            "data": {d: v for r in runs for d, v in r["data"].items()},
            "runs": [row for r in runs for row in r["runs"]],
            # each job's options, phase and commit, by its own --out
            "part_records": {
                (r.get("config") or {}).get("out", n): {k: r.get(k) for k in PART_KEYS}
                for n, r in zip(parts, runs, strict=True)
            },
            "commit": runs[0].get("commit"),
            "commit_source": runs[0].get("commit_source"),
            # clean only if every job was clean; unknown if any is unknown
            "commit_dirty": True
            if any(r.get("commit_dirty") is True for r in runs)
            else (False if all(r.get("commit_dirty") is False for r in runs) else None),
            "phase": "done" if all(r.get("phase") == "done" for r in runs) else "incomplete",
        }
    )
    merged["summary"] = summary(merged)
    path = write_atomic(res / f"{out}.json", (json.dumps(merged, indent=2) + "\n").encode())
    raw: dict = {}
    for n in parts:
        rp = res / f"{n}_raw.json.gz"
        if rp.exists():
            with gzip.open(rp, "rt") as f:
                raw.update(json.load(f)["wins_by_query"])
    write_atomic(res / f"{out}_raw.json.gz", raw_bytes(raw))
    return path


def parser() -> argparse.ArgumentParser:
    """The harness's options (also what ``outcome`` reads a frozen command
    with)."""
    ap = argparse.ArgumentParser(prog="python -m search_engine.bench.ltr_served")
    ap.add_argument("datasets", nargs="*", default=["scifact"])
    ap.add_argument("--dense", nargs="*", default=None, help="datasets with the bi-encoder")
    ap.add_argument("--device", default="cpu", help="torch device of the bi-encoder")
    ap.add_argument("--seeds", type=int, default=5, help="seeds --seed, --seed + 1, ...")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--twin-seeds", type=int, default=1, help="first N seeds also in process")
    ap.add_argument("--train-users", type=int, default=5000)
    ap.add_argument("--test-users", type=int, default=5000)
    ap.add_argument("--p-click", type=float, default=0.7)
    ap.add_argument("--p-noise", type=float, default=0.05)
    ap.add_argument("--p-stop", type=float, default=0.5)
    ap.add_argument("--limit", type=int, help="first N train and N test queries (a smoke run)")
    ap.add_argument("--work", default=None, help="directory for indexes, logs and models")
    ap.add_argument("--out", default="ltr_served")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["merge"]:
        if len(argv) < 3:
            raise SystemExit("usage: ltr_served merge OUT PART [PART ...]")
        print(f"wrote {merge(argv[1], argv[2:])}")
        return
    if argv[:1] == ["outcome"]:
        o = argparse.ArgumentParser(prog="python -m search_engine.bench.ltr_served outcome")
        o.add_argument("name", nargs="?", default="ltr_served")
        o.add_argument("--prediction", type=Path, default=None, help="default: the frozen file")
        o.add_argument("--results-dir", type=Path, default=None)
        o.add_argument(
            "--cleared-head", default=None, help="the reviewed commit the run must be at (full SHA)"
        )
        a = o.parse_args(argv[1:])
        out = outcome(a.name, a.prediction, a.results_dir, a.cleared_head)
        print(
            f"{out['held']} of {out['of']} held; missed {out['missed']}; "
            f"not called {out['not_called']}; "
            f"row met {out['row_decision']['met']}; counts {out['counts']}"
        )
        return
    ap = parser()
    args = ap.parse_args(argv)
    from search_engine.bench.util import machine, run_commit

    config = {k: getattr(args, k) for k in CONFIG_KEYS}
    commit = run_commit()  # at setup, before any file is written
    phase = "setup"

    dense = set(args.datasets if args.dense == [] else args.dense or [])
    if dense - set(args.datasets):
        ap.error(f"--dense names datasets that do not run: {sorted(dense - set(args.datasets))}")
    seeds = [args.seed + i for i in range(args.seeds)]
    args.twin = set(seeds[: args.twin_seeds])
    tmp = None
    if args.work is None:
        tmp = tempfile.TemporaryDirectory(prefix="ltr-served-")
        args.work = tmp.name
    box = machine()
    runs: list[dict] = []
    raw: dict = {}
    data: dict = {}
    enc = make_encoder(args.device) if dense else None

    def payload() -> dict:
        from search_engine.dense import DEFAULT_MODEL

        p = {
            **commit,
            "config": config,
            "phase": phase,
            "machine": box,
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "simulated users on BEIR qrels over HTTP, not real traffic",
            "datasets": args.datasets,
            "dense_datasets": sorted(dense),
            "encoder": {"model": DEFAULT_MODEL, "device": args.device, "search": "exact"}
            if dense
            else None,
            "offline_ranker": "our BM25, k1 = 0.9, b = 0.4, top 10",
            "click_model": {
                "cascade": True,
                "p_click_relevant": args.p_click,
                "p_click_nonrelevant": args.p_noise,
                "p_stop": args.p_stop,
                "relevance": "BEIR qrels, read by the simulated users only",
            },
            "server": "serve under uvicorn, one worker, one request at a time",
            "features": list(FEATURES),
            "shown": SHOWN,
            "train_users": args.train_users,
            "test_users": args.test_users,
            "seeds": seeds,
            "twin_seeds": sorted(args.twin),
            "limit": args.limit,
            "data": data,
            "runs": runs,
        }
        p["summary"] = summary(p)
        return p

    path = None
    try:
        for name in args.datasets:
            phase = "running"
            world = prepare(name, args, enc if name in dense else None)
            data[name] = world["info"]
            path = persist(args.out, payload(), raw)
            print(f"{name}: {json.dumps(world['info'])}", flush=True)
            for seed in seeds:
                runs.append({})

                def save(row: dict, new_raw: dict) -> None:
                    nonlocal path
                    runs[-1] = row
                    raw.update(new_raw)
                    path = persist(args.out, payload(), raw)

                row, _ = run_seed(world, seed, args, save)
                t = row["test"]
                print(
                    f"  {name} seed {seed}: fair {t['fair_pairs']['interleaving']['win_rate_a']} "
                    f"skip {t['skip_above']['interleaving']['win_rate_a']} "
                    f"null {t['null']['interleaving']['win_rate_a']} "
                    f"in-process {row.get('in_process')}",
                    flush=True,
                )
        phase = "done"
        path = persist(args.out, payload(), raw)
    finally:
        if tmp is not None:
            tmp.cleanup()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
