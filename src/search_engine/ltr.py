"""Learning to rank from clicks.

Clicks are biased: people click what is shown high, whatever it is. The
classic position-robust pairs (Joachims, 2002) prefer a clicked result to
every unclicked result shown *above* it ("skip-above"), since the user saw and
passed over those. On a log written by one deterministic ranker they have a
flaw of their own: every such pair prefers the lower-ranked document, so any
feature that follows the logging ranker's order (its score, its reciprocal
rank) has a negative difference in every pair and the fitted ranker reverses
the ranker that wrote the log (Radlinski and Joachims, 2006; pinned in
``tests/test_ltr.py``). ``skip_above_pairs`` is kept as that negative arm.

The pairs to train on are FairPairs (the same paper): the logging side shows
its list with adjacent results paired off from a random offset and each pair
flipped with probability one half (``fair_pairs_order``), and a click on the
lower result of a pair whose upper result was not clicked is a vote for the
lower one (``fair_pair_votes``). Either document of a pair is equally likely
to be the upper one, so a vote cannot be explained by position.

A linear model over per-(query, document) features is fitted to the pairs with
logistic loss on feature differences (a RankNet with no hidden layer), by plain
gradient descent in numpy.

Features are computed for a candidate pool (the union of several first-stage
rankers' top lists), so the learned ranker reorders candidates the offline
ranker may not have shown first: that is how it can beat the ranker whose
results produced the clicks.

Served (``serve.py``): with ``SE_FAIRPAIRS`` the server logs each FairPairs
presentation with its shown documents' features (``ClickLog.log_presentation``),
``python -m search_engine.ltr train LOG --out MODEL`` fits the ranker from that
log alone (:func:`train_from_log`: the presentations, their clicks and the
logged features; no relevance judgements, no index) and writes a small JSON
model (:func:`save_model`), and ``SE_LTR_MODEL`` serves it as the ``ltr`` mode
(:class:`LtrModel`). The clicks in this project's measurements come from
simulated users; nothing here has seen real traffic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURES = (
    "bm25",  # score, divided by the query's top score
    "bm25_rr",  # 1 / rank in the BM25 list (0 if absent)
    "bm25_b0_rr",  # 1 / rank with no length normalisation
    "dense",  # cosine similarity (0 if no dense ranker)
    "dense_rr",  # 1 / rank in the dense list
    "title_overlap",  # fraction of query terms in the title
    "log_len",  # log(1 + document length in words) / 10
)


@dataclass
class Candidate:
    doc_id: str
    features: np.ndarray


def reciprocal_ranks(ranked: Sequence[tuple[str, float]]) -> dict[str, float]:
    return {d: 1.0 / r for r, (d, _) in enumerate(ranked, 1)}


def candidates(
    query: str,
    lists: Mapping[str, Sequence[tuple[str, float]]],
    titles: Mapping[str, str],
    lengths: Mapping[str, int],
    pool: int = 50,
) -> list[Candidate]:
    """Feature vectors for the union of the top-``pool`` of every list in
    ``lists`` (keys ``bm25``, ``bm25_b0``, optionally ``dense``)."""
    bm25 = list(lists.get("bm25", []))[:pool]
    b0 = list(lists.get("bm25_b0", []))[:pool]
    dense = list(lists.get("dense", []))[:pool]
    top = bm25[0][1] if bm25 and bm25[0][1] > 0 else 1.0
    bm25_score = dict(bm25)
    dense_score = dict(dense)
    rr = {
        "bm25": reciprocal_ranks(bm25),
        "bm25_b0": reciprocal_ranks(b0),
        "dense": reciprocal_ranks(dense),
    }
    q_terms = {t for t in query.lower().split() if len(t) > 2}
    ids = list(dict.fromkeys([d for d, _ in bm25] + [d for d, _ in b0] + [d for d, _ in dense]))
    out = []
    for d in ids:
        t_terms = set(titles.get(d, "").lower().split())
        overlap = len(q_terms & t_terms) / len(q_terms) if q_terms else 0.0
        f = np.array(
            [
                bm25_score.get(d, 0.0) / top,
                rr["bm25"].get(d, 0.0),
                rr["bm25_b0"].get(d, 0.0),
                dense_score.get(d, 0.0),
                rr["dense"].get(d, 0.0),
                overlap,
                math.log1p(lengths.get(d, 0)) / 10,
            ],
            dtype=np.float64,
        )
        out.append(Candidate(d, f))
    return out


def skip_above_pairs(shown: Sequence[str], clicked: set[str]) -> list[tuple[str, str]]:
    """(preferred, other) pairs: each clicked result over every unclicked
    result ranked above it. Every pair prefers the lower result: on the log of
    one deterministic ranker this trains a ranker that reverses it."""
    pairs = []
    for i, d in enumerate(shown):
        if d in clicked:
            pairs.extend((d, above) for above in shown[:i] if above not in clicked)
    return pairs


def fair_pairs_order(
    ranked: Sequence[str], rng: random.Random
) -> tuple[list[str], list[tuple[int, int]]]:
    """FairPairs presentation of ``ranked``: positions are paired off from an
    offset of 0 or 1 (a coin), and each pair is flipped with probability one
    half. Returns the list to show and the paired positions ``(upper, lower)``
    in it. A result moves by at most one position."""
    shown = list(ranked)
    pairs = []
    for i in range(rng.randrange(2), len(shown) - 1, 2):
        if rng.random() < 0.5:
            shown[i], shown[i + 1] = shown[i + 1], shown[i]
        pairs.append((i, i + 1))
    return shown, pairs


def fair_pair_votes(
    shown: Sequence[str], pairs: Sequence[tuple[int, int]], clicked: set[str]
) -> list[tuple[str, str]]:
    """(preferred, other) pairs: the lower result of a FairPair when it was
    clicked and the upper one was not. Nothing else is a vote: not a click on
    the upper result, and not a click against a result of another pair."""
    return [
        (shown[lo], shown[up])
        for up, lo in pairs
        if shown[lo] in clicked and shown[up] not in clicked
    ]


class LinearRanker:
    def __init__(self, weights: np.ndarray | None = None) -> None:
        self.w = np.zeros(len(FEATURES)) if weights is None else np.asarray(weights, float)

    def score(self, cands: Sequence[Candidate]) -> list[tuple[str, float]]:
        ranked = [(c.doc_id, float(c.features @ self.w)) for c in cands]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked

    def fit(
        self,
        diffs: np.ndarray,
        epochs: int = 200,
        lr: float = 0.5,
        l2: float = 1e-3,
    ) -> list[float]:
        """Logistic loss on ``diffs`` (rows: preferred minus other features).
        Returns the loss per epoch; with no pairs the weights stay as they are
        and no loss is returned."""
        losses: list[float] = []
        if len(diffs) == 0:
            return losses
        n = len(diffs)
        for _ in range(epochs):
            margin = diffs @ self.w
            p = 1.0 / (1.0 + np.exp(-margin))
            loss = float(np.mean(np.logaddexp(0.0, -margin)) + l2 * self.w @ self.w)
            grad = -(diffs.T @ (1.0 - p)) / n + 2 * l2 * self.w
            self.w -= lr * grad
            losses.append(loss)
        return losses


def pair_diffs(pairs: Sequence[tuple[str, str]], feats: Mapping[str, np.ndarray]) -> np.ndarray:
    rows = [feats[a] - feats[b] for a, b in pairs if a in feats and b in feats]
    return np.array(rows) if rows else np.zeros((0, len(FEATURES)))


# --- served: training from a server's click log, and the model file ---------

MODEL_FORMAT = "se-ltr-linear/1"
POOL = 50  # candidates per query: the union of each list's top POOL
FEATURE_SETS = {"lexical": ("bm25", "bm25_b0"), "dense": ("bm25", "bm25_b0", "dense")}
PAIR_RULES = ("fair_pairs", "skip_above")
FIT = {"epochs": 200, "lr": 0.5, "l2": 1e-3}


def log_pairs(path: str | Path, rule: str = "fair_pairs") -> tuple[np.ndarray, dict]:
    """Feature differences (preferred minus other) of every vote in a click
    log's presentations, in log order, and counts. ``fair_pairs`` votes need
    the logged swaps; ``skip_above`` reads every presentation as ranked (its
    negative arm is a log written with ``SE_FAIRPAIRS=unswapped``). Only the
    log is read: the shown lists, the clicks on them and the logged features."""
    from search_engine.clicks import ClickLog

    if rule not in PAIR_RULES:
        raise ValueError(f"pairs must be one of {PAIR_RULES}, not {rule!r}")
    rows: list[np.ndarray] = []
    sets: set[str] = set()
    n = clicks = swapped = 0
    for rec, clicked_ids in ClickLog(path).presentations():
        docs = rec["docs"]
        feats = rec["features"]
        if len(feats) != len(docs) or any(len(f) != len(FEATURES) for f in feats):
            raise ValueError(f"presentation {rec['query_id']}: features do not match {FEATURES}")
        sets.add(rec["feature_set"])
        n += 1
        clicks += len(clicked_ids)
        clicked = set(clicked_ids)
        pairs = [(int(u), int(lo)) for u, lo in rec["pairs"]]
        swapped += bool(pairs)
        if rule == "fair_pairs":
            votes = fair_pair_votes(docs, pairs, clicked)
        else:
            votes = skip_above_pairs(docs, clicked)
        by_doc = {d: np.asarray(f, dtype=np.float64) for d, f in zip(docs, feats, strict=True)}
        rows.extend(by_doc[a] - by_doc[b] for a, b in votes)
    if len(sets) > 1:
        raise ValueError(f"the log mixes feature sets {sorted(sets)}")
    diffs = np.array(rows) if rows else np.zeros((0, len(FEATURES)))
    info = {
        "presentations": n,
        "with_pairs": swapped,
        "clicks": clicks,
        "pairs": len(rows),
        "feature_set": next(iter(sets)) if sets else None,
    }
    return diffs, info


def fit_rows(diffs: np.ndarray) -> tuple[LinearRanker, list[float]]:
    """A ranker fitted from zero weights with the fixed settings ``FIT``."""
    ranker = LinearRanker()
    return ranker, ranker.fit(diffs, **FIT)


def train_from_log(path: str | Path, rule: str = "fair_pairs") -> tuple[LinearRanker, dict]:
    """The ranker fitted to a click log's votes, with what it was fitted to."""
    p = Path(path)
    diffs, info = log_pairs(p, rule)
    ranker, losses = fit_rows(diffs)
    info.update(
        {
            "rule": rule,
            "log_sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,
            "loss_first_last": [losses[0], losses[-1]] if losses else None,
        }
    )
    return ranker, info


def save_model(path: str | Path, ranker: LinearRanker, info: dict) -> str:
    """Write the model JSON (via a temporary file and a rename, so a server
    reloading it never reads half a file) and return its sha256."""
    if info.get("feature_set") not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {info.get('feature_set')!r}")
    body = {
        "format": MODEL_FORMAT,
        "features": list(FEATURES),
        "weights": [float(w) for w in ranker.w],
        "feature_set": info["feature_set"],
        "pool": POOL,
        "fit": FIT,
        "trained_from": {k: v for k, v in info.items() if k != "feature_set"},
    }
    data = (json.dumps(body, indent=1) + "\n").encode()
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class LtrModel:
    """A served linear ranker: weights over ``FEATURES`` for one feature set."""

    weights: tuple[float, ...]
    feature_set: str
    sha256: str
    meta: dict = field(default_factory=dict, compare=False)

    @classmethod
    def load(cls, path: str | Path) -> LtrModel:
        data = Path(path).read_bytes()
        try:
            body = json.loads(data)
        except ValueError as exc:
            raise ValueError(f"{path}: not JSON ({exc})") from None
        if not isinstance(body, dict) or body.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: not a {MODEL_FORMAT} model")
        if body.get("features") != list(FEATURES):
            raise ValueError(f"{path}: features {body.get('features')} are not {list(FEATURES)}")
        if body.get("feature_set") not in FEATURE_SETS:
            raise ValueError(f"{path}: unknown feature set {body.get('feature_set')!r}")
        if body.get("pool") != POOL:
            raise ValueError(f"{path}: pool {body.get('pool')} is not {POOL}")
        w = body.get("weights")
        if (
            not isinstance(w, list)
            or len(w) != len(FEATURES)
            or not all(isinstance(x, int | float) and math.isfinite(x) for x in w)
        ):
            raise ValueError(f"{path}: weights must be {len(FEATURES)} finite numbers")
        return cls(
            tuple(float(x) for x in w),
            body["feature_set"],
            hashlib.sha256(data).hexdigest(),
            {"trained_from": body.get("trained_from")},
        )

    def ranker(self) -> LinearRanker:
        return LinearRanker(np.array(self.weights))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m search_engine.ltr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fit the ranker from a server's click log")
    t.add_argument("log", help="the SE_CLICK_LOG file of a server with SE_FAIRPAIRS on")
    t.add_argument("--out", required=True, help="model JSON to write (SE_LTR_MODEL)")
    t.add_argument("--pairs", choices=PAIR_RULES, default="fair_pairs")
    args = ap.parse_args(argv)
    ranker, info = train_from_log(args.log, args.pairs)
    if info["feature_set"] is None:
        raise SystemExit(f"{args.log}: no presentations to train from")
    sha = save_model(args.out, ranker, info)
    print(json.dumps({"out": args.out, "sha256": sha, **info}))


if __name__ == "__main__":
    main()
