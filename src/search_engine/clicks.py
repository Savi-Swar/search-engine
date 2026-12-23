"""Click logging and team-draft interleaving.

Interleaving compares two rankers on live traffic: for each query both rankers
produce a list, the lists are merged by *team draft* (Radlinski, Kurup and
Joachims, 2008) so that each shown document belongs to one team, and a click on
a document is a point for its team. A query is won by the team with more
credited clicks; ties count for neither. The win rate of ranker A over the
queries with a winner, with a normal-approximation 95% confidence interval, is
the comparison. The roadmap's online learning-to-rank target is that a
click-trained ranker wins 55% or more of such pairwise comparisons.

:class:`ClickLog` is an append-only JSONL file with two record kinds:
``impression`` (query id, query, the two ranker names, the interleaved document
ids and their teams) and ``click`` (query id, document id, rank). Clicks that do
not match an impression's query id are ignored by the evaluation. Nothing here
identifies a user.

A third kind, ``presentation``, is what the server writes with FairPairs
logging on (``SE_FAIRPAIRS``): one ranker's list as shown (possibly with
neighbours swapped), the swapped pairs' positions, and each shown document's
ranking features, so a ranker can be trained from the log alone
(:func:`search_engine.ltr.train_from_log`). The evaluation ignores it.
"""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


def team_draft(
    a: list[str], b: list[str], k: int, rng: random.Random
) -> tuple[list[str], list[str]]:
    """Interleave rankings ``a`` and ``b`` into ``k`` documents. Returns the
    merged list and, for each position, the team (``"a"`` or ``"b"``) that
    contributed it. Each round both teams pick their best not-yet-shown document;
    a coin decides who picks first."""
    out: list[str] = []
    teams: list[str] = []
    seen: set[str] = set()
    ia = ib = 0

    def pick(ranking: list[str], i: int) -> tuple[str | None, int]:
        while i < len(ranking) and ranking[i] in seen:
            i += 1
        if i < len(ranking):
            return ranking[i], i + 1
        return None, i

    while len(out) < k:
        first_a = rng.random() < 0.5
        order = ("a", "b") if first_a else ("b", "a")
        progressed = False
        for team in order:
            if len(out) >= k:
                break
            if team == "a":
                doc, ia = pick(a, ia)
            else:
                doc, ib = pick(b, ib)
            if doc is None:
                continue
            seen.add(doc)
            out.append(doc)
            teams.append(team)
            progressed = True
        if not progressed:
            break
    return out, teams


@dataclass
class InterleavingResult:
    queries: int
    decided: int
    wins_a: int
    wins_b: int
    ties: int
    clicks: int
    win_rate_a: float | None
    ci95_low: float | None
    ci95_high: float | None

    def to_json(self) -> dict:
        return self.__dict__.copy()


class ClickLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def log_impression(
        self, query: str, ranker_a: str, ranker_b: str, docs: list[str], teams: list[str]
    ) -> str:
        qid = uuid.uuid4().hex
        self._append(
            {
                "kind": "impression",
                "query_id": qid,
                "ts": time.time(),
                "query": query,
                "ranker_a": ranker_a,
                "ranker_b": ranker_b,
                "docs": docs,
                "teams": teams,
            }
        )
        return qid

    def log_presentation(
        self,
        query: str,
        ranker: str,
        docs: list[str],
        pairs: list[tuple[int, int]],
        feature_set: str,
        features: list[list[float]],
    ) -> str:
        """One ranker's list as shown, for training from clicks: ``pairs`` are
        the FairPairs positions ``(upper, lower)`` in ``docs`` (empty when the
        list is shown as ranked) and ``features`` one row per shown document."""
        qid = uuid.uuid4().hex
        self._append(
            {
                "kind": "presentation",
                "query_id": qid,
                "ts": time.time(),
                "query": query,
                "ranker": ranker,
                "docs": docs,
                "pairs": [list(p) for p in pairs],
                "feature_set": feature_set,
                "features": features,
            }
        )
        return qid

    def size(self) -> int:
        """Bytes in the log (0 before the first record)."""
        return self.path.stat().st_size if self.path.exists() else 0

    def presentations(self) -> list[tuple[dict, list[str]]]:
        """Every presentation in log order with the document ids clicked on it
        (in click order; clicks on other query ids are left out)."""
        shown: list[dict] = []
        clicks: dict[str, list[str]] = {}
        if self.path.exists():
            with self.path.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["kind"] == "presentation":
                        shown.append(r)
                    elif r["kind"] == "click":
                        clicks.setdefault(r["query_id"], []).append(r["doc_id"])
        return [(r, clicks.get(r["query_id"], [])) for r in shown]

    def log_click(self, query_id: str, doc_id: str, rank: int | None = None) -> None:
        self._append(
            {
                "kind": "click",
                "query_id": query_id,
                "ts": time.time(),
                "doc_id": doc_id,
                "rank": rank,
            }
        )

    def evaluate(
        self, ranker_a: str | None = None, ranker_b: str | None = None
    ) -> InterleavingResult:
        """Team-draft outcome over all impressions (optionally only those of the
        named ranker pair)."""
        impressions: dict[str, dict] = {}
        clicks: dict[str, list[str]] = {}
        if self.path.exists():
            with self.path.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["kind"] == "impression":
                        if ranker_a and r["ranker_a"] != ranker_a:
                            continue
                        if ranker_b and r["ranker_b"] != ranker_b:
                            continue
                        impressions[r["query_id"]] = r
                    elif r["kind"] == "click":
                        clicks.setdefault(r["query_id"], []).append(r["doc_id"])
        wins_a = wins_b = ties = n_clicks = 0
        for qid, imp in impressions.items():
            team_of = dict(zip(imp["docs"], imp["teams"], strict=True))
            ca = cb = 0
            for d in clicks.get(qid, []):
                t = team_of.get(d)
                if t == "a":
                    ca += 1
                elif t == "b":
                    cb += 1
            n_clicks += ca + cb
            if ca > cb:
                wins_a += 1
            elif cb > ca:
                wins_b += 1
            else:
                ties += 1
        decided = wins_a + wins_b
        if decided:
            p = wins_a / decided
            half = 1.96 * math.sqrt(p * (1 - p) / decided)
            rate, lo, hi = p, max(0.0, p - half), min(1.0, p + half)
        else:
            rate = lo = hi = None
        return InterleavingResult(
            len(impressions), decided, wins_a, wins_b, ties, n_clicks, rate, lo, hi
        )
