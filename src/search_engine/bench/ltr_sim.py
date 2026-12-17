"""Train a ranker from simulated clicks and test it by interleaving.

    uv run --group bench python -m search_engine.bench.ltr_sim scifact nfcorpus fiqa \\
        --dense scifact nfcorpus --seeds 5 --out ltr_sim
    uv run python -m search_engine.bench.ltr_sim outcome ltr_sim [DIR]

Simulated users, not real traffic. Per dataset, feature set and seed:

1. **Logging.** Simulated users issue the BEIR *train* queries and see the
   offline ranker's top 10 (our BM25, k1 = 0.9, b = 0.4). They follow a cascade
   model on the qrels: scanning from the top, a relevant result is clicked with
   probability ``--p-click``, a non-relevant one with ``--p-noise`` (people
   misclick), and the user stops after a click with probability ``--p-stop``.
2. **Training.** Preference pairs from those sessions train a linear ranker
   over features of a candidate pool (BM25, BM25 without length normalisation
   and, in the ``dense`` feature set, the bi-encoder of ``beir_hybrid.py``).
   Two pair rules run side by side (``PAIRS``): ``fair_pairs``, where the log
   shows the top 10 in FairPairs order and a vote is a click on the lower
   result of a pair whose upper result was not clicked; and ``skip_above``,
   the rule this harness started with, on the unperturbed top 10. Every
   skip-above pair prefers the lower result, so it trains a ranker that
   reverses the offline one: it is kept as the negative arm.
3. **Test.** On the held-out *test* queries, new simulated users see a
   team-draft interleaving of the click-trained ranker (team a) and the
   offline ranker (team b), logged and scored through
   :class:`~search_engine.clicks.ClickLog` as in serving. Reported: the
   click-trained ranker's win rate among decided impressions with two 95%
   intervals (``ci95_low``/``ci95_high``: the normal approximation over
   impressions that serving reports, which treats repeat visits to one query as
   independent; ``ci95_by_query``: a bootstrap over test queries), and both
   rankers' nDCG@10 on the test qrels. The roadmap's target is a win rate of
   55% or more.
4. **Null control.** The same test traffic sees the offline ranker interleaved
   with itself. Its win rate is 0.5 up to noise: that is the harness's noise
   floor, and it is stored with every run of its dataset and seed.

Train and test queries are disjoint by id; a train query whose text equals a
test query's is dropped. Every (dataset, seed, role) has its own random stream
(``stream``), the test traffic (which query each user issues) is the same for
every arm and the null control of a dataset and seed, and the dense lists come
from an exact search, so a seed reproduces. The results file is rewritten after
every (dataset, feature set, seed) and copied to ``$SE_KEEP_DIR`` or ``$OUT``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import statistics
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from search_engine.clicks import ClickLog, team_draft
from search_engine.ltr import (
    FEATURES,
    LinearRanker,
    candidates,
    fair_pair_votes,
    fair_pairs_order,
    pair_diffs,
    skip_above_pairs,
)

PAIRS = {
    "fair_pairs": "the log shows the offline top 10 in FairPairs order; a vote is a click on "
    "the lower result of a pair whose upper result was not clicked",
    "skip_above": "the log shows the offline top 10 as ranked; a clicked result is preferred "
    "to every unclicked result above it (negative arm: every pair prefers the lower result)",
}
FEATURE_SETS = {
    "lexical": ("bm25", "bm25_b0"),
    "dense": ("bm25", "bm25_b0", "dense"),
}
SHOWN = 10
EMBEDDINGS = Path(__file__).resolve().parents[3] / "data" / "embeddings"
Run = dict[str, list[str]]


def simulate_clicks(
    shown: list[str],
    rel: Mapping[str, int],
    rng: random.Random,
    p_click: float,
    p_noise: float,
    p_stop: float,
) -> list[int]:
    """Ranks (1-based) clicked by one cascade user."""
    clicks = []
    for rank, doc in enumerate(shown, 1):
        p = p_click if rel.get(doc, 0) > 0 else p_noise
        if rng.random() < p:
            clicks.append(rank)
            if rng.random() < p_stop:
                break
    return clicks


def stream(seed: int, *role: str) -> random.Random:
    """The random stream of one role of one seed. Roles do not share a stream,
    so the training users, the test traffic, each arm's test users and the null
    control's are independent, and adding an arm changes no other arm."""
    return random.Random("/".join([str(seed), *role]))


def traffic(ids: Sequence[str], users: int, rng: random.Random) -> list[str]:
    """Which query each of ``users`` users issues: uniform, with replacement."""
    return [rng.choice(ids) for _ in range(users)]


def visits_for(world: dict, seed: int, users: int) -> list[str]:
    """The test queries a seed's users issue: one list per dataset and seed,
    shared by every arm and the null control."""
    return traffic(list(world["test_q"]), users, stream(seed, world["name"], "test-traffic"))


def training_pairs(
    policy: str,
    offline_top: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    queries: Sequence[str],
    rng: random.Random,
    click: Mapping[str, float],
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    """One logged session per entry of ``queries``: the user is shown the
    offline ranker's list for that query (as ``policy`` presents it) and the
    session's (preferred, other) pairs are kept under its query."""
    if policy not in PAIRS:
        raise ValueError(f"pairs must be one of {tuple(PAIRS)}, not {policy!r}")
    pairs: dict[str, list[tuple[str, str]]] = {}
    n_clicks = n_pairs = 0
    for q in queries:
        ranked = list(offline_top[q])
        if policy == "fair_pairs":
            shown, paired = fair_pairs_order(ranked, rng)
        else:
            shown, paired = ranked, []
        ranks = simulate_clicks(shown, qrels.get(q, {}), rng, **click)
        clicked = {shown[r - 1] for r in ranks}
        if policy == "fair_pairs":
            new = fair_pair_votes(shown, paired, clicked)
        else:
            new = skip_above_pairs(shown, clicked)
        pairs.setdefault(q, []).extend(new)
        n_clicks += len(ranks)
        n_pairs += len(new)
    return pairs, {"sessions": len(queries), "clicks": n_clicks, "pairs": n_pairs}


def train(
    pairs: Mapping[str, Sequence[tuple[str, str]]], feats: Mapping[str, Mapping[str, np.ndarray]]
) -> tuple[LinearRanker, list[float], int]:
    """A linear ranker fitted to ``pairs`` (by query) over ``feats`` (query ->
    document -> features). Returns it with its loss per epoch and the number of
    pairs it was fitted to."""
    diffs = np.concatenate(
        [pair_diffs(p, feats[q]) for q, p in pairs.items() if p] or [np.zeros((0, len(FEATURES)))]
    )
    ranker = LinearRanker()
    return ranker, ranker.fit(diffs), len(diffs)


def by_query_interval(
    wins: Mapping[str, Sequence[int]], key: str, resamples: int = 1000
) -> list[float] | None:
    """95% interval of the win rate from a bootstrap over queries: each
    resample draws the queries with replacement and takes every impression of a
    drawn query with it, so repeat visits to one query count as one draw."""
    qs = sorted(wins)
    a = np.array([wins[q][0] for q in qs], dtype=np.float64)
    b = np.array([wins[q][1] for q in qs], dtype=np.float64)
    if not qs or a.sum() + b.sum() == 0:
        return None
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    idx = np.random.default_rng(seed).integers(0, len(qs), size=(resamples, len(qs)))
    sa, sb = a[idx].sum(axis=1), b[idx].sum(axis=1)
    decided = sa + sb > 0
    rates = sa[decided] / (sa[decided] + sb[decided])
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return [float(lo), float(hi)]


def interleave(
    run_a: Mapping[str, Sequence[str]],
    run_b: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    queries: Sequence[str],
    rng: random.Random,
    click: Mapping[str, float],
    names: tuple[str, str],
    key: str,
) -> tuple[dict, dict[str, list[int]]]:
    """One team-draft impression of ``run_a`` (team a) against ``run_b`` per
    entry of ``queries``, clicked by a cascade user, logged and scored through
    ``ClickLog``. Returns the log's evaluation (with the by-query interval
    added) and each query's [impressions won by a, won by b]."""
    wins: dict[str, list[int]] = {}
    with tempfile.TemporaryDirectory(prefix="ltr-") as tmp:
        log = ClickLog(Path(tmp) / "clicks.jsonl")
        for q in queries:
            shown, teams = team_draft(list(run_a[q]), list(run_b[q]), SHOWN, rng)
            qid = log.log_impression(q, names[0], names[1], shown, teams)
            credit = {"a": 0, "b": 0}
            for r in simulate_clicks(shown, qrels.get(q, {}), rng, **click):
                log.log_click(qid, shown[r - 1], r)
                credit[teams[r - 1]] += 1
            w = wins.setdefault(q, [0, 0])
            if credit["a"] > credit["b"]:
                w[0] += 1
            elif credit["b"] > credit["a"]:
                w[1] += 1
        result = log.evaluate(*names).to_json()
    own = [sum(w[0] for w in wins.values()), sum(w[1] for w in wins.values())]
    if own != [result["wins_a"], result["wins_b"]]:
        raise RuntimeError(f"the harness counted {own}, the click log {result}")
    result["ci95_by_query"] = by_query_interval(wins, key)
    return result, wins


def exact_top(emb: np.ndarray, qemb: np.ndarray, k: int, chunk: int = 256) -> list[list]:
    """For each query row its ``k`` highest inner products as (document row,
    score), best first, ties by row (also at the cut): an exact search, so a
    rerun gives the same lists (an HNSW built in parallel does not)."""
    out: list[list] = []
    k = min(k, len(emb))
    for i in range(0, len(qemb), chunk):
        scores = qemb[i : i + chunk] @ emb.T
        for row in scores:
            kth = np.partition(row, len(row) - k)[len(row) - k]
            top = sorted(np.flatnonzero(row >= kth).tolist(), key=lambda j: (-row[j], j))[:k]
            out.append([(j, float(row[j])) for j in top])
    return out


def load_split(d: Path, limit: int | None = None) -> dict:
    """The train and test queries of a BEIR directory with their qrels. A
    train query whose id or text is also a test query's is dropped."""
    from search_engine.beir import judged_queries

    train_q, train_rel = judged_queries(d, "train")
    test_q, test_rel = judged_queries(d, "test")
    if limit:
        train_q = dict(list(train_q.items())[:limit])
        test_q = dict(list(test_q.items())[:limit])

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    test_text = {norm(t) for t in test_q.values()}
    dropped = [q for q, t in train_q.items() if q in test_q or norm(t) in test_text]
    for q in dropped:
        del train_q[q]
    left = sum(q in test_q or norm(t) in test_text for q, t in train_q.items())
    return {
        "train_q": train_q,
        "train_rel": train_rel,
        "test_q": test_q,
        "test_rel": test_rel,
        "train_dropped": len(dropped),
        "overlap": left,
    }


def reference(name: str, file: str, pick) -> float | None:
    """A committed nDCG@10 for ``name`` out of ``results/<file>``."""
    from search_engine.bench.util import RESULTS_DIR

    try:
        rows = json.loads((RESULTS_DIR / file).read_text())["results"]
        return float(pick(next(r for r in rows if r["dataset"] == name)))
    except (OSError, KeyError, StopIteration, ValueError):
        return None


def make_encoder(device: str):
    """The bi-encoder of ``beir_hybrid.py`` (bge-small through torch) on
    ``device``."""
    from search_engine.dense import DEFAULT_MODEL, Encoder

    return Encoder(DEFAULT_MODEL, device=device)


def prepare(name: str, args: argparse.Namespace, encoder=None) -> dict:
    """Everything of a dataset that no seed changes: the split, the offline
    ranker's lists, the candidate pools and their features per feature set
    (the ``dense`` set only with an ``encoder``)."""
    from search_engine import InvertedIndex
    from search_engine.beir import download, iter_corpus

    t0 = time.perf_counter()
    d = download(name)
    docs = dict(iter_corpus(d))
    titles = {}
    with (d / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            titles[row["_id"]] = row.get("title") or ""
    lengths = {i: len(t.split()) for i, t in docs.items()}
    split = load_split(d, args.limit)
    queries = {**split["train_q"], **split["test_q"]}
    qids = list(queries)
    texts = [queries[q] for q in qids]

    ix, ix_b0 = InvertedIndex(0.9, 0.4), InvertedIndex(0.9, 0.0)
    for i, t in docs.items():
        ix.add(i, t)
        ix_b0.add(i, t)
    ix.build()
    ix_b0.build()
    lists = {
        q: {"bm25": a, "bm25_b0": b}
        for q, a, b in zip(
            qids,
            ix.search_batch(texts, k=args.pool),
            ix_b0.search_batch(texts, k=args.pool),
            strict=True,
        )
    }
    info: dict = {
        "docs": len(docs),
        "train_queries": len(split["train_q"]),
        "test_queries": len(split["test_q"]),
        "train_dropped_as_test_text": split["train_dropped"],
        "train_test_overlap": split["overlap"],
        "bm25_reference_ndcg@10": reference(name, "beir_bm25.json", lambda r: r["ndcg@10"]),
        "rrf_reference_ndcg@10": reference(name, "beir_hybrid.json", lambda r: r["ndcg@10"]["rrf"]),
    }
    if encoder is not None:
        from search_engine.dense import DEFAULT_MODEL, encode_corpus_cached

        enc = encoder
        cache = EMBEDDINGS / f"{name}.{DEFAULT_MODEL.replace('/', '_')}.npy"
        cached = cache.exists()
        t1 = time.perf_counter()
        emb = encode_corpus_cached(enc, docs, cache)
        info["dense"] = {"corpus_from_cache": cached, "encode_seconds": time.perf_counter() - t1}
        ids = list(docs)
        tops = exact_top(emb, enc.encode(texts, query=True), args.pool)
        for q, top in zip(qids, tops, strict=True):
            lists[q]["dense"] = [(ids[j], s) for j, s in top]

    feats = {}
    for fs, keys in FEATURE_SETS.items():
        if fs == "dense" and encoder is None:
            continue
        feats[fs] = {
            q: candidates(queries[q], {k: lists[q][k] for k in keys}, titles, lengths, args.pool)
            for q in qids
        }
    info["prepare_seconds"] = time.perf_counter() - t0
    return {
        "name": name,
        **{k: split[k] for k in ("train_q", "train_rel", "test_q", "test_rel")},
        "offline": {q: [x for x, _ in lists[q]["bm25"][:SHOWN]] for q in qids},
        "feats": feats,
        "info": info,
    }


def ndcg(run: Mapping[str, Sequence[str]], qrels) -> float:
    """nDCG@10 of ranked document ids (scores only order them)."""
    from search_engine.evaluation import ndcg_at_k

    scored = {q: [(d, float(-i)) for i, d in enumerate(docs)] for q, docs in run.items()}
    return ndcg_at_k(scored, {q: qrels[q] for q in run if q in qrels}, 10)


def null_control(world: dict, seed: int, users: int, click: Mapping[str, float]):
    """The offline ranker interleaved with itself over the same test traffic."""
    name = world["name"]
    visits = visits_for(world, seed, users)
    offline = {q: world["offline"][q] for q in world["test_q"]}
    return interleave(
        offline,
        offline,
        world["test_rel"],
        visits,
        stream(seed, name, "null"),
        click,
        ("bm25", "bm25-copy"),
        f"{seed}/{name}/null",
    )


def run_unit(
    world: dict, features: str, seed: int, args: argparse.Namespace, null: dict
) -> tuple[list[dict], dict]:
    """One (dataset, feature set, seed): a row per pair rule, and each row's
    wins by test query for the raw file."""
    name = world["name"]
    click = {"p_click": args.p_click, "p_noise": args.p_noise, "p_stop": args.p_stop}
    train_ids, test_ids = list(world["train_q"]), list(world["test_q"])
    cands = world["feats"][features]
    feats = {q: {c.doc_id: c.features for c in cands[q]} for q in train_ids}
    offline = {q: world["offline"][q] for q in test_ids}
    logged = traffic(train_ids, args.train_users, stream(seed, name, "train-traffic"))
    visits = visits_for(world, seed, args.test_users)
    rows, raw = [], {}
    for policy in args.pairs:
        t0 = time.perf_counter()
        pairs, log = training_pairs(
            policy,
            world["offline"],
            world["train_rel"],
            logged,
            stream(seed, name, "train", policy),
            click,
        )
        ranker, losses, n_pairs = train(pairs, feats)
        learned = {q: [d for d, _ in ranker.score(cands[q])[:SHOWN]] for q in test_ids}
        result, wins = interleave(
            learned,
            offline,
            world["test_rel"],
            visits,
            stream(seed, name, "test", features, policy),
            click,
            ("click_trained", "bm25"),
            f"{seed}/{name}/{features}/{policy}",
        )
        rows.append(
            {
                "dataset": name,
                "features": features,
                "pairs": policy,
                "seed": seed,
                "training": log,
                "train_pairs": n_pairs,
                "weights": dict(zip(FEATURES, map(float, ranker.w), strict=True)),
                "train_loss_first_last": [losses[0], losses[-1]] if losses else None,
                "ndcg@10_test": {
                    "offline_bm25": ndcg(offline, world["test_rel"]),
                    "click_trained": ndcg(learned, world["test_rel"]),
                },
                "interleaving": result,
                "null": null,
                "seconds": time.perf_counter() - t0,
            }
        )
        raw[f"{name}/{features}/{policy}/{seed}"] = wins
    return rows, raw


def spread(values: Sequence[float | None]) -> dict | None:
    """Median, min and max over seeds (None when any seed has no value)."""
    if not values or any(v is None for v in values):
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summary(payload: dict) -> dict:
    """Per dataset, feature set and pair rule: the median, min and max over
    seeds of the win rate and of nDCG@10, and how many seeds' by-query interval
    lies above or below 0.5. Per dataset: the same for the null control, one
    run per seed, with how many runs' 95% interval excludes 0.5."""
    cells: dict[tuple, list[dict]] = {}
    nulls: dict[str, dict[int, dict]] = {}
    for r in payload["runs"]:
        cells.setdefault((r["dataset"], r["features"], r["pairs"]), []).append(r)
        nulls.setdefault(r["dataset"], {})[r["seed"]] = r["null"]
    arms = []
    for (dataset, features, pairs), rows in cells.items():
        inter = [r["interleaving"] for r in rows]
        by_q = [i["ci95_by_query"] for i in inter if i["ci95_by_query"]]
        nd = [r["ndcg@10_test"] for r in rows]
        arms.append(
            {
                "dataset": dataset,
                "features": features,
                "pairs": pairs,
                "seeds": len(rows),
                "win_rate": spread([i["win_rate_a"] for i in inter]),
                "decided": spread([i["decided"] for i in inter]),
                "by_query_interval_above_half": sum(lo > 0.5 for lo, _ in by_q),
                "by_query_interval_below_half": sum(hi < 0.5 for _, hi in by_q),
                "ndcg@10_offline": spread([n["offline_bm25"] for n in nd]),
                "ndcg@10_click_trained": spread([n["click_trained"] for n in nd]),
                "ndcg@10_gain": spread([n["click_trained"] - n["offline_bm25"] for n in nd]),
                "train_pairs": spread([r["train_pairs"] for r in rows]),
            }
        )
    null = []
    for dataset, by_seed in nulls.items():
        runs = list(by_seed.values())
        known = [n for n in runs if n["win_rate_a"] is not None]
        null.append(
            {
                "dataset": dataset,
                "runs": len(runs),
                "win_rate": spread([n["win_rate_a"] for n in runs]),
                "decided": spread([n["decided"] for n in runs]),
                "interval_excludes_half": sum(
                    n["ci95_low"] > 0.5 or n["ci95_high"] < 0.5 for n in known
                ),
            }
        )
    return {"arms": arms, "null": null}


def persist(name: str, payload: dict, raw: dict) -> Path:
    """Save the run and, next to it, each run's wins by test query
    (``<name>_raw.json.gz``); copy both to ``SE_KEEP_DIR`` (or ``OUT``, which
    the offload runner uploads) when set. Called after every (dataset, feature
    set, seed), so a job that dies later still leaves its rows."""
    from search_engine.bench.util import RESULTS_DIR, save

    path = save(name, payload)
    raw_path = RESULTS_DIR / f"{name}_raw.json.gz"
    with gzip.open(raw_path, "wt") as f:
        json.dump({"wins_by_query": raw, "columns": ["click_trained", "bm25"]}, f)
    keep = os.environ.get("SE_KEEP_DIR") or os.environ.get("OUT")
    if keep:
        Path(keep).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, Path(keep) / path.name)
        shutil.copy2(raw_path, Path(keep) / raw_path.name)
    return path


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        rest = sys.argv[2:]
        o = outcome(rest[0] if rest else "ltr_sim", Path(rest[1]) if len(rest) > 1 else None)
        print(f"{o['held']} of {o['of']} held; missed {o['missed']}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=["scifact"])
    ap.add_argument(
        "--dense",
        nargs="*",
        default=None,
        help="datasets that also run with the bi-encoder features (no name: every dataset)",
    )
    ap.add_argument("--device", default="cpu", help="torch device of the bi-encoder")
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    ap.add_argument("--seeds", type=int, default=5, help="seeds --seed, --seed + 1, ...")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--train-users", type=int, default=5000)
    ap.add_argument("--test-users", type=int, default=5000)
    ap.add_argument("--p-click", type=float, default=0.7)
    ap.add_argument("--p-noise", type=float, default=0.05)
    ap.add_argument("--p-stop", type=float, default=0.5)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--limit", type=int, help="first N train and N test queries (a smoke run)")
    ap.add_argument("--out", default="ltr_sim")
    args = ap.parse_args()
    from search_engine.bench.util import machine

    dense = set(args.datasets if args.dense == [] else args.dense or [])
    if dense - set(args.datasets):
        ap.error(f"--dense names datasets that do not run: {sorted(dense - set(args.datasets))}")
    seeds = [args.seed + i for i in range(args.seeds)]
    click = {"p_click": args.p_click, "p_noise": args.p_noise, "p_stop": args.p_stop}
    runs: list[dict] = []
    raw: dict = {}
    data: dict = {}
    box = machine()
    encoder = enc = None
    if dense:
        from search_engine.dense import DEFAULT_MODEL

        enc = make_encoder(args.device)
        encoder = {
            "model": DEFAULT_MODEL,
            "runtime": "torch (sentence-transformers)",
            "device": args.device,
            "max_seq_length": 256,
            "search": "exact inner product over the whole corpus",
        }

    def payload() -> dict:
        p = {
            "machine": box,
            "cpus": os.cpu_count(),
            "where": os.environ.get("SE_WHERE", "local"),
            "scope": "simulated users on BEIR qrels, not real traffic",
            "datasets": args.datasets,
            "dense_datasets": sorted(dense),
            "encoder": encoder,
            "offline_ranker": "our BM25, k1 = 0.9, b = 0.4, top 10",
            "click_model": {
                "cascade": True,
                "p_click_relevant": args.p_click,
                "p_click_nonrelevant": args.p_noise,
                "p_stop": args.p_stop,
            },
            "features": list(FEATURES),
            "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
            "pairs": {k: PAIRS[k] for k in args.pairs},
            "pool": args.pool,
            "shown": SHOWN,
            "train_users": args.train_users,
            "test_users": args.test_users,
            "seeds": seeds,
            "limit": args.limit,
            "data": data,
            "runs": runs,
        }
        p["summary"] = summary(p)
        return p

    for name in args.datasets:
        world = prepare(name, args, enc if name in dense else None)
        data[name] = world["info"]
        print(f"{name}: {json.dumps(world['info'])}", flush=True)
        for seed in seeds:
            null, null_wins = null_control(world, seed, args.test_users, click)
            raw[f"{name}/null/{seed}"] = null_wins
            for features in world["feats"]:
                rows, wins = run_unit(world, features, seed, args, null)
                runs.extend(rows)
                raw.update(wins)
                path = persist(args.out, payload(), raw)
                for r in rows:
                    i, n = r["interleaving"], r["ndcg@10_test"]
                    print(
                        f"  {name} {features} {r['pairs']} seed {seed}: win rate "
                        f"{i['win_rate_a']} of {i['decided']} decided, by query "
                        f"{i['ci95_by_query']}; nDCG@10 {n['click_trained']:.4f} against "
                        f"{n['offline_bm25']:.4f}; null {null['win_rate_a']}",
                        flush=True,
                    )
    print(f"wrote {path}")


def outcome(name: str, results: Path | None = None) -> dict:
    """Score ``<results>/<name>.json`` into ``<results>/<name>_outcome.json``
    (``results/`` by default), keeping any prose keys already there."""
    from search_engine.bench.util import RESULTS_DIR

    res = results or RESULTS_DIR
    run = json.loads((res / f"{name}.json").read_text())
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(run)
    out = {
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "summary": summary(run),
        "cpu": run["machine"].get("cpu"),
        "extension_build": run["machine"].get("extension_build"),
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


PROSE = ("order_of_events", "reading", "against_my_expectations", "decisions", "limits")

# The prediction's claims (results/ltr_sim_prediction.json), as
# (id, what, comparison, bound): see ``score``. "Median" is over seeds; the
# win rate is the click-trained ranker's among decided impressions.
CLAIMS = (
    ("split_disjoint", "training queries whose id or text is a test query's", "eq", 0),
    (
        "offline_is_published_bm25",
        "offline ranker's test nDCG@10 against results/beir_bm25.json, largest gap",
        "le",
        0.0005,
    ),
    ("null_centred", "null control: median win rate off 0.5, largest over datasets", "le", 0.015),
    ("null_intervals", "null control: runs whose 95% interval excludes 0.5", "le", 2),
    ("win55_dense_scifact", "scifact, dense, fair pairs: median win rate", "ge", 0.55),
    ("win55_dense_nfcorpus", "nfcorpus, dense, fair pairs: median win rate", "ge", 0.55),
    ("win60_dense", "dense, fair pairs: the higher dataset's median win rate", "ge", 0.60),
    (
        "dense_beats_offline",
        "dense, fair pairs: share of runs whose by-query interval lies above 0.5",
        "ge",
        0.8,
    ),
    ("lexical_under_55", "lexical, fair pairs: highest median win rate of a dataset", "le", 0.55),
    ("lexical_near_half", "lexical, fair pairs: lowest median win rate of a dataset", "ge", 0.45),
    (
        "dense_over_lexical",
        "fair pairs: dense minus lexical median win rate, lowest over dense datasets",
        "ge",
        0.03,
    ),
    (
        "skip_above_reverses",
        "lexical, skip-above: highest median win rate of a dataset",
        "le",
        0.35,
    ),
    (
        "fair_over_skip_dense",
        "dense: fair pairs minus skip-above median win rate, lowest over dense datasets",
        "ge",
        0.05,
    ),
    (
        "ndcg_agrees",
        "runs whose by-query interval excludes 0.5 against the order of the nDCG@10s",
        "eq",
        0,
    ),
    (
        "ndcg_gain_dense",
        "dense, fair pairs: median nDCG@10 gain over offline, lowest over dense datasets",
        "ge",
        0.02,
    ),
    (
        "reaches_rrf",
        "dense, fair pairs: median nDCG@10 minus RRF's in results/beir_hybrid.json, lowest",
        "ge",
        0.0,
    ),
    ("seed_spread", "fair pairs: widest max minus min win rate over seeds", "le", 0.06),
)


def claim_values(run: dict) -> dict[str, float | None]:
    """The value each claim compares with its bound (None: the run has no such
    arm, which never holds)."""
    s = summary(run)
    arms = {(a["dataset"], a["features"], a["pairs"]): a for a in s["arms"]}
    datasets = list(dict.fromkeys(a["dataset"] for a in s["arms"]))
    dense = [d for d in datasets if (d, "dense", "fair_pairs") in arms]

    def med(dataset: str, features: str, pairs: str, key: str = "win_rate") -> float | None:
        v = arms.get((dataset, features, pairs), {}).get(key)
        return None if v is None else v["median"]

    def over(fn, values: Sequence[float | None]) -> float | None:
        return None if not values or any(v is None for v in values) else fn(values)

    def minus(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    data = run["data"]
    ref_gap = [
        minus(med(d, f, p, "ndcg@10_offline"), data[d]["bm25_reference_ndcg@10"])
        for d, f, p in arms
    ]
    nulls = {n["dataset"]: n for n in s["null"]}
    wrong = 0
    fair_dense = [r for r in run["runs"] if (r["features"], r["pairs"]) == ("dense", "fair_pairs")]
    for r in run["runs"]:
        ci, n = r["interleaving"]["ci95_by_query"], r["ndcg@10_test"]
        gain = n["click_trained"] - n["offline_bm25"]
        if ci and ((ci[0] > 0.5 and gain < 0) or (ci[1] < 0.5 and gain > 0)):
            wrong += 1
    fair = [a for k, a in arms.items() if k[2] == "fair_pairs"]
    return {
        "split_disjoint": sum(data[d]["train_test_overlap"] for d in datasets),
        "offline_is_published_bm25": over(max, [None if g is None else abs(g) for g in ref_gap]),
        "null_centred": over(
            max,
            [
                None if n["win_rate"] is None else abs(n["win_rate"]["median"] - 0.5)
                for n in nulls.values()
            ],
        ),
        "null_intervals": sum(n["interval_excludes_half"] for n in nulls.values()),
        "win55_dense_scifact": med("scifact", "dense", "fair_pairs"),
        "win55_dense_nfcorpus": med("nfcorpus", "dense", "fair_pairs"),
        "win60_dense": over(max, [med(d, "dense", "fair_pairs") for d in dense]),
        "dense_beats_offline": None
        if not fair_dense
        else sum(
            bool(r["interleaving"]["ci95_by_query"]) and r["interleaving"]["ci95_by_query"][0] > 0.5
            for r in fair_dense
        )
        / len(fair_dense),
        "lexical_under_55": over(max, [med(d, "lexical", "fair_pairs") for d in datasets]),
        "lexical_near_half": over(min, [med(d, "lexical", "fair_pairs") for d in datasets]),
        "dense_over_lexical": over(
            min,
            [minus(med(d, "dense", "fair_pairs"), med(d, "lexical", "fair_pairs")) for d in dense],
        ),
        "skip_above_reverses": over(max, [med(d, "lexical", "skip_above") for d in datasets]),
        "fair_over_skip_dense": over(
            min,
            [minus(med(d, "dense", "fair_pairs"), med(d, "dense", "skip_above")) for d in dense],
        ),
        "ndcg_agrees": wrong,
        "ndcg_gain_dense": over(
            min, [med(d, "dense", "fair_pairs", "ndcg@10_gain") for d in dense]
        ),
        "reaches_rrf": over(
            min,
            [
                minus(
                    med(d, "dense", "fair_pairs", "ndcg@10_click_trained"),
                    data[d]["rrf_reference_ndcg@10"],
                )
                for d in dense
            ],
        ),
        "seed_spread": over(
            max,
            [
                None if a["win_rate"] is None else a["win_rate"]["max"] - a["win_rate"]["min"]
                for a in fair
            ],
        ),
    }


def score(run: dict) -> list[dict]:
    values = claim_values(run)
    out = []
    for cid, what, op, bound in CLAIMS:
        v = values[cid]
        held = v is not None and {"eq": v == bound, "ge": v >= bound, "le": v <= bound}[op]
        out.append({"id": cid, "what": what, "value": v, "op": op, "bound": bound, "held": held})
    return out


if __name__ == "__main__":
    main()
