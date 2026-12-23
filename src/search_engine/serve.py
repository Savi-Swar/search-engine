"""HTTP serving layer: FastAPI over the Rust indexes.

    uv run uvicorn search_engine.serve:app --port 8000

Configuration by environment: ``SE_LEXICAL_INDEX`` (path from
``InvertedIndex.save``), ``SE_DENSE_INDEX`` (path from ``Hnsw.save``) with
``SE_DENSE_IDS`` (row -> document id: a JSON list, or a ``.npy`` from
``rowids.save_row_ids``, which is memory-mapped), ``SE_DENSE_WILLNEED=1`` (ask
the kernel to read the mapped vectors in at startup), ``SE_DENSE_MODEL``
(bi-encoder name) and ``SE_DENSE_DEVICE`` (torch device for it, e.g. ``cpu``;
default: the Apple GPU when there is one), ``SE_DENSE_ONNX`` (a directory from
``search_engine.onnx_encoder``: encode queries with ONNX Runtime instead of
torch, ``SE_DENSE_ONNX_VARIANT`` ``fp32`` or ``int8``), ``SE_HANDLER_THREADS``
(at most this many requests run their handler at once; anyio's default is
40), ``SE_EAGER_ENGINE=1`` (build the engine before serving, for several
uvicorn workers; with ``SE_READY_DIR`` each process then touches
``ready.<pid>`` there), ``SE_DOCS`` (JSONL of
``{"_id", "title", "text"}`` for snippets), ``SE_LLM_BACKEND`` (``ollama`` default, ``anthropic``,
``claude-cli``) for ``/answer``, ``SE_SPELLER`` and ``SE_AUTOCOMPLETE`` (paths
from ``Speller.save`` / ``Autocomplete.save``) for ``/correct`` and ``/suggest``,
``SE_LIVE_INDEX`` (a :class:`search_engine.live.LiveIndex` directory) for an
updatable lexical index with ``POST /index``, ``POST /refresh`` and
``DELETE /index/{doc_id}``; it replaces ``SE_LEXICAL_INDEX`` for ``bm25``.
``SE_NORM_TABLE=1`` and ``SE_PREFETCH`` (postings ahead, e.g. ``8``) turn on
the two opt-in MaxScore switches of ``SE_LEXICAL_INDEX`` (a cached table of
per-document length norms, and prefetching its entries); they change no result
and ``/health`` reports them under ``evaluator``.
``SE_LIVE_BASE`` (a saved ``InvertedIndex``) puts the live index on top of a
prebuilt index, and ``SE_CRAWL_INTERVAL`` (seconds) starts the arXiv crawler
(:mod:`search_engine.crawl`) feeding new papers into it; ``/health`` then
reports the crawler's last poll (and, since the backoff, ``last_ok_at``,
``last_error``, ``last_error_at``, ``next_poll_at`` and ``backoff_s``, which
is the current delay while arXiv is refusing and 0 otherwise).
``SE_REFRESH_INTERVAL`` (seconds, a float, at least 0.01; unset or 0 is off;
a bad value stops the start, as a bad ``SE_MERGE_POLICY`` does) refreshes the
live index on a timer (:class:`search_engine.live.RefreshTimer`, fixed delay:
the next refresh starts one interval after the last returned, and missed
ticks are not made up), so a document posted without ``refresh`` becomes
visible on its own. ``SE_MERGE_POLICY=tiered`` (default: none) merges segments
of similar size in a background thread after each refresh that adds one
(:class:`search_engine.live.TieredMergePolicy` with its defaults), building
outside the write lock; the crawler then leaves merging to it instead of
running its own full merge. Both take effect only with ``SE_LIVE_INDEX``, but
both are checked at every start: a bad value (for example
``SE_MERGE_POLICY=log``, ``SE_REFRESH_INTERVAL=abc`` or ``0.005``) stops even
a server without a live index, where the server before these settings
ignored stray values; unset or valid values start as before, and
``SE_MERGE_POLICY=tiered`` without a live index is ignored. With a live index
``/health`` has a ``live`` entry (the refresh interval, the merge policy,
segments, refreshes, merges and their errors), and none without one.
``SE_CLICK_LOG`` (JSONL path) enables ``/search?interleave=bm25,hybrid`` and
``POST /click`` for team-draft interleaving experiments; ``SE_INTERLEAVE``
(e.g. ``bm25,hybrid``) advertises one experiment in ``/health`` so the demo
page runs it by default.
The click-trained ranker (all off by default; each needs ``SE_LEXICAL_INDEX``,
a static index, and ``SE_DOCS``, and refuses ``SE_LIVE_INDEX``):
``SE_FAIRPAIRS=1`` (needs ``SE_CLICK_LOG``) shows a plain ``bm25`` search's
top ``k`` (``k`` at most ``ltr.POOL``) with neighbours swapped at random
(``ltr.fair_pairs_order``), logs the shown order, the swapped pairs and each
shown document's features as a ``presentation`` record and returns its
``query_id`` (with ``interleave`` null) for ``POST /click``;
``SE_FAIRPAIRS=unswapped`` logs the same record for the list as ranked (the
skip-above negative arm's log). ``interleave=`` takes precedence: an
interleaved request is logged as an interleaving impression and never as a
presentation, and requests with ``stats``/``gen`` (a coordinator's), another
mode or a larger ``k`` are not FairPairs either. ``SE_LTR_MODEL`` (a JSON file
from ``python -m search_engine.ltr train``) serves the trained ranker as mode
``ltr`` (also in ``interleave=ltr,bm25``; without ``SE_LTR_MODEL`` ``mode`` is
validated as before and ``/ltr/reload`` does not exist, so with these flags
unset ``/search``, ``/answer`` and ``/health`` answer byte for byte as before,
refusals included; only ``/openapi.json`` lists ``ltr`` among the response's
modes); ``POST /ltr/reload`` reads the file
again and swaps the model in one assignment, so a search uses the old or the
new model, never a mix, and a file that does not load leaves the old one.
``SE_LTR_FEATURES`` (``auto`` default, ``lexical`` or ``dense``) picks the
feature set; ``dense`` needs ``SE_DENSE_INDEX`` and its encoder and is
searched exactly (``Hnsw.brute_force_batch``). ``SE_RANDOM_SEED`` seeds the
coin of the swaps and of team-draft interleaving, so a client that sends its
requests one at a time sees a reproducible sequence. ``/health`` gains an
``ltr`` entry only when one of these is on. Nothing has been measured with
these yet; the planned measurement (``bench/ltr_served.py``) uses simulated
users, and the real-user win rate is not claimed.
``SE_PUBLIC=1`` is for exposing the API to the internet (the demo tunnel sets
it): only ``/health``, ``/search``, ``/suggest``, ``/correct`` and ``POST /click``
answer, with capped query length and ``k``, a per-client rate limit, a size cap
on the click log, and only the advertised interleaving pair. ``/answer`` (which
loads a local language model) stays off unless ``SE_PUBLIC_ANSWERS=1``.
Any subset may be set; ``/search`` offers the modes the loaded indexes allow.
Latency is measured in the handler and returned with each response so the
externally measured number can be compared to it.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import secrets
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from search_engine import Autocomplete, Hnsw, InvertedIndex, Speller
from search_engine.clicks import ClickLog, team_draft
from search_engine.fusion import rrf
from search_engine.live import LiveIndex, RefreshTimer, TieredMergePolicy, check_manifest
from search_engine.ltr import FEATURE_SETS, POOL, LtrModel, candidates, fair_pairs_order
from search_engine.rowids import RowIds, load_row_ids

Mode = Literal["bm25", "dense", "hybrid"]
# with a click-trained model loaded (SE_LTR_MODEL) /search also takes mode=ltr;
# without one it validates ``mode`` against ``Mode``, so its 422s stay as they were
LtrMode = Literal["bm25", "dense", "hybrid", "ltr"]
SIMILAR_WORDS = 64  # title + start of the abstract used as the more-like-this query
Stats = tuple[int, int, dict[str, int]]  # (num_docs, total_len, {term: df})


class Engine:
    """Holds whatever indexes are configured; built once per process."""

    def __init__(
        self,
        lexical: InvertedIndex | LiveIndex | None = None,
        dense: Hnsw | None = None,
        dense_ids: Sequence[str] | RowIds | None = None,
        encoder: Any | None = None,
        docs: dict[str, dict[str, str]] | None = None,
        llm: Any | None = None,
        speller: Speller | None = None,
        autocomplete: Autocomplete | None = None,
        clicks: ClickLog | None = None,
        interleave: list[LtrMode] | None = None,
        lexical_b0: InvertedIndex | None = None,
        fair_pairs: str | None = None,
        ltr: LtrModel | None = None,
        ltr_path: str | None = None,
        ltr_features: str = "auto",
        seed: str | None = None,
    ) -> None:
        self.lexical = lexical
        # names this engine's static index in generation tokens: a restarted
        # process draws a new one, so a coordinator's cache never matches it
        self.epoch = secrets.token_hex(8)
        self.dense = dense
        self.dense_ids: Sequence[str] | RowIds = dense_ids if dense_ids is not None else []
        self.encoder = encoder
        self.docs = docs or {}
        self._llm = llm
        self.speller = speller
        self.autocomplete = autocomplete
        self.clicks = clicks
        self.interleave = interleave
        self.rng = random.Random() if seed is None else random.Random(seed)
        # one request's coin flips stay together, so a seeded sequence is the
        # same whatever the threads do between requests
        self.rng_lock = threading.Lock()
        # the click-trained ranker (serve's module docstring)
        self.lexical_b0 = lexical_b0
        self.fair_pairs = fair_pairs  # None, "swap" or "unswapped"
        self.ltr_path = ltr_path
        self.ltr_reloads = 0
        self._ltr_cache: dict[str, tuple[list[tuple[str, float]], dict[str, np.ndarray]]] = {}
        self._ltr_cache_lock = threading.Lock()
        self.ltr_feature_set: str | None = None
        if fair_pairs is not None or ltr is not None:
            self.ltr_feature_set = self._feature_set(ltr_features)
        if fair_pairs not in (None, "swap", "unswapped"):
            raise ValueError(f"fair_pairs: expected 'swap' or 'unswapped', got {fair_pairs!r}")
        if fair_pairs is not None and clicks is None:
            raise ValueError("FairPairs logging needs a click log (SE_CLICK_LOG)")
        self.ltr: LtrModel | None = None
        if ltr is not None:
            self.check_model(ltr)
            self.ltr = ltr
        self.crawler: Any | None = None
        self.crawler_stop: threading.Event | None = None
        self.crawl_errors = 0
        self.crawl_poller: Any | None = None
        self.refresher: RefreshTimer | None = None

    @property
    def llm(self) -> Any:
        """The answer model, created on first use so ``/search`` never pays for it."""
        if self._llm is None:
            from search_engine.answer import default_llm

            self._llm = default_llm()
        return self._llm

    @classmethod
    def from_env(cls) -> Engine:
        lexical = dense = encoder = None
        ids: Sequence[str] | RowIds = []
        docs: dict[str, dict[str, str]] = {}
        if p := os.environ.get("SE_LIVE_INDEX"):
            lexical = LiveIndex.open(p, base=os.environ.get("SE_LIVE_BASE") or None)
        elif p := os.environ.get("SE_LEXICAL_INDEX"):
            lexical = InvertedIndex.load(p)
            # Opt-in MaxScore switches: same results and steps, less time per
            # step (the README's "A cheaper MaxScore step"). Off by default.
            lexical.norm_table = os.environ.get("SE_NORM_TABLE") == "1"
            lexical.prefetch = int(os.environ.get("SE_PREFETCH") or 0)
        if p := os.environ.get("SE_DENSE_INDEX"):
            dense = Hnsw.load(p)
            if os.environ.get("SE_DENSE_WILLNEED") == "1":
                dense.will_need()
            ids = load_row_ids(os.environ["SE_DENSE_IDS"])
            model = os.environ.get("SE_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
            if onnx := os.environ.get("SE_DENSE_ONNX"):
                # The same model exported by search_engine.onnx_encoder; no torch.
                from search_engine.onnx_encoder import OnnxEncoder

                encoder = OnnxEncoder(
                    onnx, variant=os.environ.get("SE_DENSE_ONNX_VARIANT", "fp32"), model=model
                )
            else:
                from search_engine.dense import Encoder

                encoder = Encoder(model, device=os.environ.get("SE_DENSE_DEVICE") or None)
        if p := os.environ.get("SE_DOCS"):
            from search_engine.docstore import DocStore

            docs = DocStore(p)  # type: ignore[assignment]
        if isinstance(lexical, LiveIndex):
            # Crawled and indexed documents' titles and snippets, which the
            # base corpus's doc store does not have.
            for doc_id, d in lexical.read_doc_log().items():
                docs[doc_id] = d  # type: ignore[assignment]
        speller = Speller.load(p) if (p := os.environ.get("SE_SPELLER")) else None
        ac = Autocomplete.load(p) if (p := os.environ.get("SE_AUTOCOMPLETE")) else None
        clicks = ClickLog(p) if (p := os.environ.get("SE_CLICK_LOG")) else None
        pair = os.environ.get("SE_INTERLEAVE")
        interleave = [m.strip() for m in pair.split(",")] if pair else None
        fair, model_path, features = ltr_config()
        lexical_b0 = None
        if fair is not None or model_path is not None:
            # the same file with no length normalisation: the bm25_b0 feature
            lexical_b0 = InvertedIndex.load(os.environ["SE_LEXICAL_INDEX"], 0.9, 0.0)
        return cls(
            lexical,
            dense,
            ids,
            encoder,
            docs,
            speller=speller,
            autocomplete=ac,
            clicks=clicks,
            interleave=interleave,  # type: ignore[arg-type]
            lexical_b0=lexical_b0,
            fair_pairs=fair,
            ltr=LtrModel.load(model_path) if model_path else None,
            ltr_path=model_path,
            ltr_features=features,
            seed=os.environ.get("SE_RANDOM_SEED"),
        )

    @staticmethod
    def speller_words(q: str) -> list[str]:
        from search_engine import surface_words

        return surface_words(q)

    def modes(self) -> list[LtrMode]:
        out: list[LtrMode] = []
        if self.lexical is not None:
            out.append("bm25")
        if self.dense is not None:
            out.append("dense")
        if self.lexical is not None and self.dense is not None:
            out.append("hybrid")
        if self.ltr is not None:
            out.append("ltr")
        return out

    # --- the click-trained ranker ---

    def _feature_set(self, choice: str) -> str:
        if not isinstance(self.lexical, InvertedIndex) or self.lexical_b0 is None:
            raise ValueError(
                "the click-trained ranker needs a static lexical index (and its b=0 twin)"
            )
        has_dense = self.dense is not None and self.encoder is not None
        if choice == "dense" and not has_dense:
            raise ValueError("SE_LTR_FEATURES=dense needs SE_DENSE_INDEX and its encoder")
        if choice not in ("auto", "lexical", "dense"):
            raise ValueError(f"SE_LTR_FEATURES: expected auto, lexical or dense, got {choice!r}")
        return "dense" if choice == "dense" or (choice == "auto" and has_dense) else "lexical"

    def check_model(self, model: LtrModel) -> None:
        if self.ltr_feature_set is None:
            self.ltr_feature_set = self._feature_set("auto")
        if model.feature_set != self.ltr_feature_set:
            raise ValueError(
                f"the model was trained on {model.feature_set!r} features; "
                f"this server computes {self.ltr_feature_set!r}"
            )

    def reload_ltr(self) -> LtrModel:
        """Read ``ltr_path`` again; the new model replaces the old in one
        assignment only once it has loaded and matches this server."""
        if self.ltr_path is None:
            raise ValueError("no model file configured (SE_LTR_MODEL)")
        model = LtrModel.load(self.ltr_path)
        self.check_model(model)
        self.ltr = model
        self.ltr_reloads += 1
        return model

    def ltr_pool(self, q: str) -> tuple[list[tuple[str, float]], dict[str, np.ndarray]]:
        """The offline (BM25) top ``POOL`` for ``q`` and the features of every
        candidate in the pool (ltr_sim's lists: BM25, the b = 0 index and, for
        the dense set, an exact search). Static indexes, so cached by query."""
        with self._ltr_cache_lock:
            hit = self._ltr_cache.get(q)
        if hit is not None:
            return hit
        assert self.lexical is not None and self.lexical_b0 is not None
        lists: dict[str, list[tuple[str, float]]] = {
            "bm25": self.lexical.search(q, POOL),
            "bm25_b0": self.lexical_b0.search(q, POOL),
        }
        if self.ltr_feature_set == "dense":
            assert self.dense is not None and self.encoder is not None
            v = np.ascontiguousarray(self.encoder.encode([q], query=True), dtype=np.float32)
            ids, dists = self.dense.brute_force_batch(v, k=min(POOL, len(self.dense)))
            lists["dense"] = [
                (self.dense_ids[i], 1.0 - d)
                for i, d in zip(ids, dists, strict=True)
                if i != 0xFFFFFFFF
            ]
        assert self.ltr_feature_set is not None
        keys = FEATURE_SETS[self.ltr_feature_set]
        titles, lengths = {}, {}
        for d in dict.fromkeys(doc for k in keys for doc, _ in lists[k]):
            row = self.docs.get(d) or {}
            title = row.get("title") or ""
            titles[d] = title
            # words of title + " " + text, as beir.iter_corpus indexes them
            lengths[d] = len(title.split()) + len((row.get("text") or "").split())
        cands = candidates(q, {k: lists[k] for k in keys}, titles, lengths, POOL)
        out = (lists["bm25"], {c.doc_id: c.features for c in cands})
        with self._ltr_cache_lock:
            if len(self._ltr_cache) >= LTR_CACHE:
                self._ltr_cache.pop(next(iter(self._ltr_cache)))
            self._ltr_cache[q] = out
        return out

    def search_ltr(self, q: str, k: int) -> list[tuple[str, float]]:
        model = self.ltr  # read once: a reload swaps the whole model
        if model is None:
            raise ValueError("no click-trained model loaded (SE_LTR_MODEL)")
        _, feats = self.ltr_pool(q)
        w = np.array(model.weights)
        ranked = [(d, float(f @ w)) for d, f in feats.items()]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    def fair_pairs_presentation(
        self, q: str, k: int
    ) -> tuple[list[tuple[str, float]], list[tuple[int, int]], list[list[float]]]:
        """The offline top ``k`` as FairPairs shows it (swapped with
        ``fair_pairs="swap"``, as ranked with ``"unswapped"``): the shown
        (document, BM25 score) list, the paired positions and each shown
        document's features."""
        ranked, feats = self.ltr_pool(q)
        top = ranked[:k]
        ids = [d for d, _ in top]
        if self.fair_pairs == "swap":
            with self.rng_lock:
                shown, pairs = fair_pairs_order(ids, self.rng)
        else:
            shown, pairs = ids, []
        score = dict(top)
        return [(d, score[d]) for d in shown], pairs, [feats[d].tolist() for d in shown]

    def interleave_lists(
        self, q: str, pair: Sequence[LtrMode], k: int
    ) -> tuple[list[str], list[str]]:
        """Team draft of the two modes' top ``k`` for ``q``."""
        a = [d for d, _ in self.search(q, pair[0], k)]
        b = [d for d, _ in self.search(q, pair[1], k)]
        with self.rng_lock:
            return team_draft(a, b, k, self.rng)

    def search_bm25(self, q: str, k: int, stats: Stats | None = None) -> list[tuple[str, float]]:
        assert self.lexical is not None
        return self.lexical.search(q, k, stats)

    def term_stats(self, q: str) -> Stats:
        """Collection statistics of this process's lexical index for ``q``: what
        a coordinator sums over shards before searching them."""
        assert self.lexical is not None
        if isinstance(self.lexical, LiveIndex):
            return self.lexical.global_stats(q)
        return (self.lexical.num_docs, self.lexical.total_len, dict(self.lexical.term_stats(q)))

    def generation(self) -> str:
        """A token that changes whenever this process's collection statistics
        can: a static index's is the engine's epoch, a live index's is its own
        epoch and publish counter. Epochs are random, so a restarted process
        never repeats a token."""
        live = self.live
        return live.token() if live is not None else self.epoch

    def term_doc_freqs(self, terms: list[str]) -> tuple[str, int, int, list[int]]:
        """``(token, documents, total length, document frequencies)`` for
        already-analyzed ``terms``: what a coordinator caches between queries."""
        assert self.lexical is not None
        if isinstance(self.lexical, LiveIndex):
            return self.lexical.term_doc_freqs(terms)
        ix = self.lexical
        return (self.epoch, ix.num_docs, ix.total_len, list(ix.doc_freqs(terms)))

    @property
    def live(self) -> LiveIndex | None:
        return self.lexical if isinstance(self.lexical, LiveIndex) else None

    def search_dense(self, q: str, k: int, ef: int = 128) -> list[tuple[str, float]]:
        assert self.dense is not None and self.encoder is not None
        v = self.encoder.encode([q], query=True)
        ids, dists = self.dense.search(np.ascontiguousarray(v[0]), k=k, ef=ef)
        return [(self.dense_ids[i], 1.0 - d) for i, d in zip(ids, dists, strict=True)]

    def search(
        self, q: str, mode: LtrMode, k: int, stats: Stats | None = None
    ) -> list[tuple[str, float]]:
        if mode == "bm25":
            return self.search_bm25(q, k, stats)
        if mode == "dense":
            return self.search_dense(q, k)
        if mode == "ltr":
            return self.search_ltr(q, k)
        depth = max(k, 100)
        return rrf([self.search_bm25(q, depth), self.search_dense(q, depth)])[:k]


class IndexRequest(BaseModel):
    docs: list[dict[str, str]]  # {"_id", "title"?, "text"}
    refresh: bool = False


class Hit(BaseModel):
    doc_id: str
    score: float
    title: str = ""
    snippet: str = ""
    team: str | None = None  # "a" / "b" in an interleaved response


class SearchResponse(BaseModel):
    query: str
    mode: LtrMode
    hits: list[Hit]
    took_ms: float
    query_id: str | None = None  # set for interleaved responses; send it back with clicks
    interleave: list[LtrMode] | None = None


class ClickRequest(BaseModel):
    query_id: str
    doc_id: str
    rank: int | None = None


class CitedSentence(BaseModel):
    text: str
    citations: list[int]


class AnswerResponse(BaseModel):
    query: str
    mode: Mode
    answer: str
    abstained: bool
    sentences: list[CitedSentence]
    dropped_uncited: list[str]
    passages: list[Hit]
    llm: str
    retrieval_ms: float
    took_ms: float


class PublicLimits:
    """Limits for an internet-facing deployment (``SE_PUBLIC=1``)."""

    def __init__(
        self,
        answers: bool = False,
        max_query_chars: int = 200,
        max_k: int = 50,
        requests_per_window: int = 60,
        window_s: float = 10.0,
        max_click_log_bytes: int = 50_000_000,
        front_file: str | None = None,
    ) -> None:
        self.answers = answers
        self.front_file = front_file
        self.max_query_chars = max_query_chars
        self.max_k = max_k
        self.requests_per_window = requests_per_window
        self.window_s = window_s
        self.max_click_log_bytes = max_click_log_bytes
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> PublicLimits | None:
        if os.environ.get("SE_PUBLIC") != "1":
            return None
        return cls(
            answers=os.environ.get("SE_PUBLIC_ANSWERS") == "1",
            front_file=os.environ.get("SE_FRONT_FILE") or None,
        )

    def front(self) -> str:
        """Which public front the demo script says is live: "funnel" or "cloudflare"."""
        if not self.front_file:
            return "cloudflare"
        try:
            with open(self.front_file) as f:
                return f.read().strip() or "cloudflare"
        except OSError:
            return "cloudflare"

    def client(self, headers: Any, peer: str) -> str:
        """The address the rate limit is kept per.

        Both fronts reach the API from this machine, so the socket peer is the
        local tunnel process, and each front passes on the headers a client
        sends. Only the live front's own header is trusted:

        - Cloudflare quick tunnel: CF-Connecting-IP, which Cloudflare sets.
        - Tailscale Funnel: X-Forwarded-For, which tailscaled sets (replacing
          any the client sent) on requests it marks Tailscale-Funnel-Request: ?1
          (a header it strips from client input first). A CF-Connecting-IP
          arriving through the Funnel was written by the client and is ignored.
        """
        if self.front() == "funnel":
            if headers.get("tailscale-funnel-request") == "?1":
                return headers.get("x-forwarded-for") or peer
            return peer
        return headers.get("cf-connecting-ip") or peer

    def paths(self) -> set[tuple[str, str]]:
        allowed = {
            ("GET", "/health"),
            ("GET", "/search"),
            ("GET", "/suggest"),
            ("GET", "/correct"),
            ("GET", "/similar"),
            ("GET", "/recent"),
            ("OPTIONS", "/similar"),
            ("OPTIONS", "/recent"),
            ("POST", "/click"),
            ("OPTIONS", "/search"),
            ("OPTIONS", "/suggest"),
            ("OPTIONS", "/correct"),
            ("OPTIONS", "/click"),
            ("OPTIONS", "/health"),
        }
        if self.answers:
            allowed |= {("GET", "/answer"), ("OPTIONS", "/answer")}
        return allowed

    def allow(self, client: str, now: float | None = None) -> bool:
        """Sliding-window rate limit per client."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.setdefault(client, deque())
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.requests_per_window:
                return False
            q.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                for c in [c for c, h in self._hits.items() if not h or now - h[-1] > self.window_s]:
                    del self._hits[c]
            return True


LTR_CACHE = 8192  # queries whose candidate features the server keeps


def ltr_config() -> tuple[str | None, str | None, str]:
    """``SE_FAIRPAIRS``, ``SE_LTR_MODEL`` and ``SE_LTR_FEATURES``, checked: a
    bad value or a missing requirement stops the start. Returns the FairPairs
    mode (None, "swap" or "unswapped"), the model path and the feature choice."""
    raw = os.environ.get("SE_FAIRPAIRS") or "0"
    modes = {"0": None, "1": "swap", "unswapped": "unswapped"}
    if raw not in modes:
        raise ValueError(f"SE_FAIRPAIRS: expected 0, 1 or unswapped, got {raw!r}")
    fair = modes[raw]
    model = os.environ.get("SE_LTR_MODEL") or None
    features = os.environ.get("SE_LTR_FEATURES") or "auto"
    if features not in ("auto", "lexical", "dense"):
        raise ValueError(f"SE_LTR_FEATURES: expected auto, lexical or dense, got {features!r}")
    if fair is not None or model is not None:
        what = "SE_FAIRPAIRS" if fair is not None else "SE_LTR_MODEL"
        if os.environ.get("SE_LIVE_INDEX"):
            raise ValueError(f"{what} needs a static index (SE_LEXICAL_INDEX), not SE_LIVE_INDEX")
        for need in ("SE_LEXICAL_INDEX", "SE_DOCS"):
            if not os.environ.get(need):
                raise ValueError(f"{what} needs {need}")
    if fair is not None and not os.environ.get("SE_CLICK_LOG"):
        raise ValueError("SE_FAIRPAIRS needs SE_CLICK_LOG")
    return fair, model, features


def ltr_status(e: Engine) -> dict[str, Any]:
    model = e.ltr
    return {
        "fair_pairs": e.fair_pairs,
        "feature_set": e.ltr_feature_set,
        "model_sha256": model.sha256 if model else None,
        "reloads": e.ltr_reloads,
    }


def start_crawler(e: Engine, interval_s: float, source: Any = None) -> None:
    """Poll arXiv (or ``source``) every ``interval_s`` seconds into the live index."""
    from search_engine.crawl import ArxivSource, Crawler, Poller

    assert e.live is not None
    state = e.live.directory / "crawl_seen.json"
    e.crawler = Crawler(e.live, source or ArxivSource(), docs=e.docs, state=state)

    def on_error(exc: Exception) -> None:
        e.crawl_errors += 1

    # The schedule survives restarts, so restarting the server does not poll
    # arXiv again before the interval (or a backoff) is over.
    e.crawl_poller = Poller(
        e.crawler, interval_s, on_error, schedule=e.live.directory / "crawl_schedule.json"
    )
    e.crawler_stop = e.crawl_poller.start()


# The shortest SE_REFRESH_INTERVAL accepted (0 or unset is off): a shorter one
# would mostly refresh empty buffers and add a segment per write.
MIN_REFRESH_INTERVAL_S = 0.01


def live_config() -> tuple[float, str | None]:
    """``SE_REFRESH_INTERVAL`` and ``SE_MERGE_POLICY``, checked: a bad value
    stops the server at start instead of being ignored, with or without a
    live index."""
    raw = os.environ.get("SE_REFRESH_INTERVAL") or "0"
    try:
        interval = float(raw)
    except ValueError:
        raise ValueError(f"SE_REFRESH_INTERVAL: expected seconds, got {raw!r}") from None
    if not (interval == 0 or MIN_REFRESH_INTERVAL_S <= interval < float("inf")):
        raise ValueError(
            f"SE_REFRESH_INTERVAL: expected 0 (off) or seconds >= {MIN_REFRESH_INTERVAL_S}, "
            f"got {raw!r}"
        )
    policy = os.environ.get("SE_MERGE_POLICY") or None
    if policy not in (None, "none", "tiered"):
        raise ValueError(f"SE_MERGE_POLICY: expected 'tiered' or 'none', got {policy!r}")
    return interval, None if policy == "none" else policy


def start_live_upkeep(e: Engine, interval_s: float, policy: str | None) -> None:
    """Background merges (``policy``) and the refresh timer (``interval_s`` >
    0) for the engine's live index."""
    assert e.live is not None
    if policy == "tiered":
        e.live.start_merging(TieredMergePolicy())
    if interval_s > 0:
        e.refresher = RefreshTimer(e.live, interval_s).start()


def stop_live_upkeep(e: Engine) -> None:
    """Stop the refresh timer, then the background merges; before the live
    index closes."""
    if e.refresher is not None:
        e.refresher.stop()
    if e.live is not None:
        e.live.stop_merging()


def live_status(e: Engine) -> dict[str, Any] | None:
    li = e.live
    if li is None:
        return None
    r = e.refresher
    return {
        "refresh_interval_s": r.interval_s if r is not None else None,
        "refreshes": r.refreshes if r is not None else 0,
        "refresh_errors": r.errors if r is not None else 0,
        "merge_policy": "tiered" if li.merge_policy is not None else None,
        "merges": li.merges,
        "merge_errors": li.merge_errors,
        "segments": len(li.segments),
    }


def crawler_status(e: Engine) -> dict[str, Any] | None:
    if e.crawler is None:
        return None
    last = e.crawler.history[-1] if e.crawler.history else None
    return {
        "polls": len(e.crawler.history),
        "errors": e.crawl_errors,
        "added": sum(s.new + s.revised for s in e.crawler.history),
        "last_poll_at": last.visible_at if last else None,
        "last_fetch_to_visible_s": last.fetch_to_visible_s if last else None,
        **(e.crawl_poller.status() if e.crawl_poller is not None else {}),
    }


def create_app(engine: Engine | None = None, public: PublicLimits | None = None) -> FastAPI:
    public = public if public is not None else PublicLimits.from_env()

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # With a live index, build the engine before serving: a damaged
        # manifest (LiveIndexDamaged) or a directory another writer holds
        # (LiveIndexLocked) stops the server at start instead of failing
        # every request after it.
        if engine is None:
            live_config()  # refuse a bad SE_REFRESH_INTERVAL or SE_MERGE_POLICY
            fair, model, _ = ltr_config()  # and bad click-trained ranker settings
            if fair is not None or model is not None:
                get_engine()  # a model that does not load stops the start
        if engine is None and (p := os.environ.get("SE_LIVE_INDEX")):
            check_manifest(p)
            get_engine()
        if engine is None and os.environ.get("SE_EAGER_ENGINE") == "1":
            # Build before serving, so under several uvicorn workers none takes
            # requests with its index still loading. SE_READY_DIR gets one
            # ready.<pid> file per process that has built it (benchmarks wait
            # for all of them).
            get_engine()
            if d := os.environ.get("SE_READY_DIR"):
                Path(d, f"ready.{os.getpid()}").touch()
        if n := os.environ.get("SE_HANDLER_THREADS"):
            # Sync handlers run on anyio's worker threads (40 by default). Under
            # load they and the event loop take turns on the GIL; fewer threads
            # keep the extra requests waiting on the loop, which stays responsive.
            import anyio.to_thread

            anyio.to_thread.current_default_thread_limiter().total_tokens = int(n)
        yield
        # Shutdown: stop the refresh timer, the background merges and the
        # crawler, and hand the live directory back, so the next server (or a
        # tool) can open it without waiting for this process to exit. A poll
        # caught mid-way fails with LiveIndexClosed.
        built = state.get("engine")
        if engine is None and built is not None:
            stop_live_upkeep(built)
            if built.crawler_stop is not None:
                built.crawler_stop.set()
            if built.live is not None:
                built.live.close()

    app = FastAPI(
        lifespan=lifespan,
        title="search-engine",
        version="0.1.0",
        docs_url=None if public else "/docs",
        redoc_url=None if public else "/redoc",
        openapi_url=None if public else "/openapi.json",
    )
    if public:
        allowed = public.paths()

        @app.middleware("http")
        async def public_guard(request: Request, call_next: Any) -> Any:
            if (request.method, request.url.path) not in allowed:
                return JSONResponse({"detail": "not available in the public demo"}, status_code=404)
            client = public.client(request.headers, request.client.host if request.client else "?")
            if request.method != "OPTIONS" and not public.allow(client):
                return JSONResponse({"detail": "rate limited; try again shortly"}, status_code=429)
            q = request.query_params.get("q", "")
            k = request.query_params.get("k")
            problem = None
            if len(q) > public.max_query_chars:
                problem = f"query longer than {public.max_query_chars} characters"
            elif k is not None and (not k.isdigit() or int(k) > public.max_k):
                problem = f"k must be at most {public.max_k}"
            elif "stats" in request.query_params or "gen" in request.query_params:
                problem = "stats is not available in the public demo"
            if problem:
                return JSONResponse({"detail": problem}, status_code=400)
            return await call_next(request)

    # The demo frontend is a static page on GitHub Pages calling this API from
    # another origin; everything here is public read-only search plus click
    # logging, so any origin may call it. Override with SE_CORS_ORIGINS.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.environ.get("SE_CORS_ORIGINS", "*").split(",")],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    state: dict[str, Engine] = {}
    # Sync endpoints run on a thread pool, so several first requests can arrive
    # while the engine is loading. Without this lock each built its own Engine:
    # its own LiveIndex and its own crawler writing one directory, which lost
    # nine segments of the demo's crawled papers on 2026-12-10.
    engine_lock = threading.Lock()

    def get_engine() -> Engine:
        if "engine" not in state:
            with engine_lock:
                if "engine" not in state:
                    e = engine or Engine.from_env()
                    interval = os.environ.get("SE_CRAWL_INTERVAL")
                    if engine is None and e.live is not None:
                        try:
                            # merging first: the crawler defers to a policy
                            start_live_upkeep(e, *live_config())
                            if interval:
                                start_crawler(e, float(interval))
                        except BaseException:
                            stop_live_upkeep(e)
                            e.live.close()  # let a retry open the directory
                            raise
                    state["engine"] = e
        return state["engine"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        e = get_engine()
        return {
            "status": "ok",
            "modes": e.modes(),
            "answers": public is None or public.answers,
            "lexical_docs": e.lexical.num_docs if e.lexical else 0,
            # The MaxScore switches in force, so a benchmark can confirm its arm.
            "evaluator": {"norm_table": e.lexical.norm_table, "prefetch": e.lexical.prefetch}
            if isinstance(e.lexical, InvertedIndex)
            else None,
            "dense_vectors": len(e.dense) if e.dense else 0,
            "crawler": crawler_status(e),
            # Only with a live index, so a static index's /health keeps the
            # keys se-shard answers with.
            **({"live": live_status(e)} if e.live is not None else {}),
            # The advertised experiment, only when it can run (click log and both modes).
            "interleave": e.interleave
            if e.interleave
            and e.clicks is not None
            and len(e.interleave) == 2
            and all(m in e.modes() for m in e.interleave)
            else None,
            # Only with FairPairs or a model, so /health is otherwise unchanged.
            **(
                {"ltr": ltr_status(e)}
                if e.fair_pairs is not None or e.ltr_path is not None or e.ltr is not None
                else {}
            ),
        }

    @app.post("/index")
    def index_docs(req: IndexRequest) -> dict[str, Any]:
        """Add or replace documents in the live index; visible after a refresh
        (``refresh: true`` does it in the same request)."""
        e = get_engine()
        if e.live is None:
            raise HTTPException(400, "no live index loaded (SE_LIVE_INDEX)")
        t0 = time.perf_counter()
        for d in req.docs:
            title = d.get("title", "")
            text = d.get("text", "")
            e.live.add(d["_id"], f"{title} {text}".strip() if title else text)
            e.docs[d["_id"]] = {"title": title, "text": text}
        e.live.record_docs({d["_id"]: e.docs[d["_id"]] for d in req.docs})
        refresh_s = e.live.refresh() if req.refresh else None
        return {
            "added": len(req.docs),
            "pending": len(e.live.pending),
            "refreshed": req.refresh,
            "refresh_s": refresh_s,
            "took_ms": (time.perf_counter() - t0) * 1e3,
        }

    @app.post("/refresh")
    def refresh() -> dict[str, Any]:
        e = get_engine()
        if e.live is None:
            raise HTTPException(400, "no live index loaded (SE_LIVE_INDEX)")
        secs = e.live.refresh()
        return {"refresh_s": secs, "segments": len(e.live.segments), "docs": e.live.num_docs}

    @app.delete("/index/{doc_id}")
    def delete_doc(doc_id: str) -> dict[str, Any]:
        e = get_engine()
        if e.live is None:
            raise HTTPException(400, "no live index loaded (SE_LIVE_INDEX)")
        ok = e.live.delete(doc_id)
        if not ok:
            raise HTTPException(404, f"{doc_id!r} not in the index")
        e.docs.pop(doc_id, None)
        return {"deleted": doc_id, "docs": e.live.num_docs}

    @app.get("/suggest")
    def suggest(q: str, k: int = 10) -> dict[str, Any]:
        """Autocomplete: top-k completions of the prefix ``q`` with their weights."""
        e = get_engine()
        if e.autocomplete is None:
            raise HTTPException(400, "no autocomplete table loaded (SE_AUTOCOMPLETE)")
        if not 1 <= k <= 100:
            raise HTTPException(400, "k must be in 1..100")
        t0 = time.perf_counter()
        out = e.autocomplete.complete(q, k)
        took = (time.perf_counter() - t0) * 1e3
        return {
            "prefix": q,
            "suggestions": [{"text": s, "weight": w} for s, w in out],
            "took_ms": took,
        }

    @app.get("/similar", response_model=SearchResponse)
    def similar(doc_id: str, k: int = 10) -> SearchResponse:
        """More like this: BM25 with the document's title and the start of its
        abstract as the query, the document itself left out."""
        e = get_engine()
        if "bm25" not in e.modes():
            raise HTTPException(400, "no lexical index loaded")
        if not 1 <= k <= 50:
            raise HTTPException(400, "k must be in 1..50")
        d = e.docs.get(doc_id)
        if d is None:
            raise HTTPException(404, f"{doc_id!r} not found")
        t0 = time.perf_counter()
        query = " ".join(f"{d.get('title', '')} {d.get('text', '')}".split()[:SIMILAR_WORDS])
        ranked = [(i, sc) for i, sc in e.search(query, "bm25", k + 1) if i != doc_id][:k]
        hits = [
            Hit(
                doc_id=i,
                score=sc,
                title=e.docs.get(i, {}).get("title", ""),
                snippet=e.docs.get(i, {}).get("text", "")[:300],
            )
            for i, sc in ranked
        ]
        return SearchResponse(
            query=d.get("title", ""),
            mode="bm25",
            hits=hits,
            took_ms=(time.perf_counter() - t0) * 1e3,
        )

    @app.get("/recent")
    def recent(k: int = 10) -> dict[str, Any]:
        """Papers the crawler added most recently, newest first."""
        e = get_engine()
        if not 1 <= k <= 50:
            raise HTTPException(400, "k must be in 1..50")
        if e.crawler is None:
            return {"crawler": False, "papers": []}
        ids: list[str] = []
        for st in reversed(e.crawler.history):
            ids.extend(i for i in st.new_ids if i not in ids)
            if len(ids) >= k:
                break
        papers = [
            {"doc_id": i, "title": e.docs.get(i, {}).get("title", "")}
            for i in ids[:k]
            if e.live is None or e.live.contains(i)
        ]
        return {"crawler": True, "papers": papers}

    @app.get("/correct")
    def correct(q: str) -> dict[str, Any]:
        """Spelling correction of a whole query; ``corrected`` equals ``q``'s
        surface words when nothing changed."""
        e = get_engine()
        if e.speller is None:
            raise HTTPException(400, "no speller loaded (SE_SPELLER)")
        t0 = time.perf_counter()
        corrected = e.speller.correct(q)
        took = (time.perf_counter() - t0) * 1e3
        return {
            "query": q,
            "corrected": corrected,
            "changed": corrected != " ".join(e.speller_words(q)),
            "took_ms": took,
        }

    @app.get("/stats")
    def stats(q: str | None = None, terms: str | None = None) -> dict[str, Any]:
        """Collection statistics (shard side of distributed scoring): for the
        analyzed terms of ``q``, or for ``terms``, a JSON list of terms already
        analyzed (a coordinator's cache misses). ``generation`` changes whenever
        these numbers can, so a coordinator may keep them until it does."""
        e = get_engine()
        if "bm25" not in e.modes():
            raise HTTPException(400, "no lexical index loaded")
        if (q is None) == (terms is None):
            raise HTTPException(400, "give exactly one of q and terms")
        if terms is not None:
            try:
                ts = json.loads(terms)
                if not isinstance(ts, list) or not all(isinstance(t, str) for t in ts):
                    raise ValueError("terms must be a JSON list of strings")
            except ValueError as exc:
                raise HTTPException(400, f"bad terms: {exc}") from exc
            gen, n, total_len, dfs = e.term_doc_freqs(ts)
            return {
                "generation": gen,
                "num_docs": n,
                "total_len": total_len,
                "df": dict(zip(ts, dfs, strict=True)),
            }
        gen = e.generation()
        n, total_len, df = e.term_stats(q or "")
        return {"generation": gen, "num_docs": n, "total_len": total_len, "df": df}

    @app.post("/click")
    def click(req: ClickRequest) -> dict[str, Any]:
        """Record a click on a result of an interleaved search."""
        e = get_engine()
        if e.clicks is None:
            raise HTTPException(400, "click logging is off (SE_CLICK_LOG)")
        log = e.clicks.path
        if public and log.exists() and log.stat().st_size > public.max_click_log_bytes:
            raise HTTPException(503, "click log is full")
        e.clicks.log_click(req.query_id, req.doc_id, req.rank)
        return {"logged": True}

    @app.get("/interleaving")
    def interleaving(ranker_a: str | None = None, ranker_b: str | None = None) -> dict[str, Any]:
        """Team-draft outcome so far: wins per ranker and the win rate of A."""
        e = get_engine()
        if e.clicks is None:
            raise HTTPException(400, "click logging is off (SE_CLICK_LOG)")
        return e.clicks.evaluate(ranker_a, ranker_b).to_json()

    def search(
        q: str,
        mode: Mode = "bm25",
        k: int = 10,
        correct: bool = False,
        stats: str | None = None,
        interleave: str | None = None,
        gen: str | None = None,
    ) -> SearchResponse:
        e = get_engine()
        if mode not in e.modes():
            raise HTTPException(400, f"mode {mode!r} not available; have {e.modes()}")
        if not 1 <= k <= 1000:
            raise HTTPException(400, "k must be in 1..1000")
        t0 = time.perf_counter()
        if correct and e.speller is not None:
            q = e.speller.correct(q)
        if interleave:
            if e.clicks is None:
                raise HTTPException(400, "interleaving needs click logging (SE_CLICK_LOG)")
            pair = [m.strip() for m in interleave.split(",")]
            if len(pair) != 2 or any(m not in e.modes() for m in pair):
                raise HTTPException(400, f"interleave needs two of {e.modes()}")
            if public and pair != e.interleave:
                raise HTTPException(400, "only the advertised experiment runs in the public demo")
            docs, teams = e.interleave_lists(q, pair, k)  # type: ignore[arg-type]
            qid = e.clicks.log_impression(q, pair[0], pair[1], docs, teams)
            took = (time.perf_counter() - t0) * 1e3
            hits = [
                Hit(
                    doc_id=d,
                    score=float(k - i),
                    title=e.docs.get(d, {}).get("title", ""),
                    snippet=e.docs.get(d, {}).get("text", "")[:300],
                    team=t,
                )
                for i, (d, t) in enumerate(zip(docs, teams, strict=True))
            ]
            return SearchResponse(
                query=q,
                mode=mode,
                hits=hits,
                took_ms=took,
                query_id=qid,
                interleave=pair,  # type: ignore[arg-type]
            )
        if (
            e.fair_pairs is not None
            and mode == "bm25"
            and stats is None
            and gen is None
            and k <= POOL
            and e.clicks is not None
            # public: a full log stops the logging, not the search
            and not (public and e.clicks.size() > public.max_click_log_bytes)
        ):
            shown, pairs, feats = e.fair_pairs_presentation(q, k)
            assert e.ltr_feature_set is not None
            qid = e.clicks.log_presentation(
                q, "bm25", [d for d, _ in shown], pairs, e.ltr_feature_set, feats
            )
            took = (time.perf_counter() - t0) * 1e3
            return SearchResponse(
                query=q,
                mode=mode,
                hits=[
                    Hit(
                        doc_id=d,
                        score=score,
                        title=e.docs.get(d, {}).get("title", ""),
                        snippet=e.docs.get(d, {}).get("text", "")[:300],
                    )
                    for d, score in shown
                ],
                took_ms=took,
                query_id=qid,
            )
        global_stats: Stats | None = None
        if stats:
            try:
                st = json.loads(stats)
                global_stats = (int(st["num_docs"]), int(st["total_len"]), dict(st["df"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(400, f"bad stats: {exc}") from exc
        ranked = e.search(q, mode, k, global_stats)
        if gen is not None and gen != e.generation():
            # The caller's statistics were taken at another generation (or by
            # another process), or a refresh or merge published segments during
            # this search (a generation never comes back within an epoch):
            # these scores are not a single index's, so the caller asks again.
            raise HTTPException(409, f"stale statistics: generation {gen}, now {e.generation()}")
        took = (time.perf_counter() - t0) * 1e3
        hits = []
        for doc_id, score in ranked:
            d = e.docs.get(doc_id, {})
            hits.append(
                Hit(
                    doc_id=doc_id,
                    score=score,
                    title=d.get("title", ""),
                    snippet=d.get("text", "")[:300],
                )
            )
        return SearchResponse(query=q, mode=mode, hits=hits, took_ms=took)

    # mode=ltr only where a model can be served: otherwise the parameter keeps
    # main's Literal, so a bad mode's 422 (and every other /search answer) is
    # byte for byte what it was before the click-trained ranker existed
    if engine is not None:
        ltr_on = engine.ltr is not None or engine.ltr_path is not None
    else:
        ltr_on = bool(os.environ.get("SE_LTR_MODEL"))
    if ltr_on:
        search.__annotations__["mode"] = LtrMode
    app.get("/search", response_model=SearchResponse)(search)

    if ltr_on:
        # only where there is a model to reload: without one the path is a 404
        # as on main

        @app.post("/ltr/reload")
        def ltr_reload() -> dict[str, Any]:
            """Load ``SE_LTR_MODEL`` again (never in the public demo)."""
            e = get_engine()
            try:
                e.reload_ltr()
            except (OSError, ValueError) as exc:
                raise HTTPException(400, f"model not reloaded: {exc}") from exc
            return ltr_status(e)

    @app.get("/answer", response_model=AnswerResponse)
    def answer_endpoint(q: str, mode: Mode = "bm25", k: int = 5) -> AnswerResponse:
        from search_engine.answer import Passage, answer

        e = get_engine()
        if mode not in e.modes():
            raise HTTPException(400, f"mode {mode!r} not available; have {e.modes()}")
        if not 1 <= k <= 20:
            raise HTTPException(400, "k must be in 1..20")
        t0 = time.perf_counter()
        ranked = e.search(q, mode, k)
        retrieval = (time.perf_counter() - t0) * 1e3
        passages = [
            Passage(d, e.docs.get(d, {}).get("text", ""), e.docs.get(d, {}).get("title", ""))
            for d, _ in ranked
        ]
        a = answer(q, passages, e.llm)
        took = (time.perf_counter() - t0) * 1e3
        return AnswerResponse(
            query=q,
            mode=mode,
            answer=a.text,
            abstained=a.abstained,
            sentences=[CitedSentence(text=s.text, citations=s.citations) for s in a.sentences],
            dropped_uncited=a.dropped,
            passages=[
                Hit(doc_id=p.doc_id, score=sc, title=p.title, snippet=p.text[:300])
                for p, (_, sc) in zip(passages, ranked, strict=True)
            ],
            llm=e.llm.name,
            retrieval_ms=retrieval,
            took_ms=took,
        )

    return app


app = create_app()
