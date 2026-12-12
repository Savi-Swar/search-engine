"""The 1,000-question set of answer layer v2's evaluation, and its frozen inputs.

DESIGN.md 2.6 fixes the sets ("The 1,000-question unsupported-claim
evaluation") and the note after it ("Running it") fixes the samplers; this
module is that text as code:

- ``single_new``: 400 single-hop questions written by the pinned 7B model from
  sampled cs.* abstracts with v1's prompt (``answer_eval.GEN_SYSTEM``), seed 12.
  A question whose source abstract is not in its own BM25 top-5 is skipped.
- ``multihop``: 250 questions from an abstract and its nearest BM25 neighbour
  (the top hit for the abstract's title and text that is not itself), seed 13.
  Not filtered on retrieval: whether both sources are retrieved is a result.
- ``out_of_corpus``: 150 questions from abstracts whose primary category is
  outside cs.*, drawn from the first 3,000 such abstracts of the pinned shards,
  seed 14, asked against the cs.* index.

Across the three sets and the existing 200 (``questions.jsonl``), a source
abstract is used at most once. A generated question is a *refusal* when its
first line is empty, does not end in ``?``, or starts like an apology or a
refusal; a *repeat* when, lowercased with everything but letters and digits
removed, it equals an earlier question of any set. Both are replaced by the
sampler's next draw, and every count is stored. Every call runs at the model's
temperature 0 (``answer.OllamaLLM``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from search_engine.answer import LLM
from search_engine.bench.answer_eval import GEN_SYSTEM  # v1's prompt, the 200's procedure

MULTI_SYSTEM = (
    "You are given two research abstracts. Write one specific question that can only "
    "be answered using facts from both abstracts, for example comparing their methods "
    "or results. Output only the question."
)
OOC_SYSTEM = GEN_SYSTEM

SIZES = {"single_new": 400, "multihop": 250, "out_of_corpus": 150}
SEEDS = {"single_new": 12, "multihop": 13, "out_of_corpus": 14}
OOC_POOL = 3_000
REFUSAL_STARTS = (
    "i cannot",
    "i can't",
    "i can not",
    "i'm sorry",
    "i am sorry",
    "sorry",
    "i apologize",
    "i'm unable",
    "i am unable",
    "as an ai",
)

Search = Callable[[str, int], list[str]]


def first_line(s: str) -> str:
    """v1's cleaning: the first line, stripped of spaces and double quotes."""
    lines = s.strip().splitlines()
    return lines[0].strip().strip('"').strip() if lines else ""


def normalize(q: str) -> str:
    return re.sub(r"[^a-z0-9]", "", q.lower())


def classify(q: str, seen: set[str]) -> str:
    """``ok``, ``refusal`` or ``repeat``, by the rule in the module docstring."""
    if not q or not q.endswith("?") or q.lower().startswith(REFUSAL_STARTS):
        return "refusal"
    if normalize(q) in seen:
        return "repeat"
    return "ok"


class Sampler:
    """Shared state across the sets: used sources, seen questions, counts."""

    def __init__(self, existing: Iterable[dict] = ()) -> None:
        self.used: set[str] = set()
        self.seen: set[str] = set()
        for q in existing:
            self.used.update([q["source_doc"]] if "source_doc" in q else q["source_docs"])
            self.seen.add(normalize(q["question"]))
        self.counts: dict[str, Counter] = {}
        self.calls = 0

    def ask(self, llm: LLM, system: str, user: str, max_tokens: int) -> str:
        self.calls += 1
        return first_line(llm.complete(system, user, max_tokens=max_tokens))

    def accept(self, kind: str, q: str, sources: list[str]) -> bool:
        c = self.counts.setdefault(kind, Counter())
        verdict = classify(q, self.seen)
        if verdict != "ok":
            c[verdict] += 1
            return False
        c["accepted"] += 1
        self.used.update(sources)
        self.seen.add(normalize(q))
        return True

    def skip(self, kind: str, reason: str) -> None:
        self.counts.setdefault(kind, Counter())[reason] += 1


def _order(ids: Iterable[str], seed: int) -> list[str]:
    ids = sorted(ids)
    return random.Random(seed).sample(ids, len(ids))


def generate_single(
    llm: LLM,
    search: Search,
    titles: dict[str, str],
    texts: dict[str, str],
    sampler: Sampler,
    n: int = SIZES["single_new"],
    seed: int = SEEDS["single_new"],
    k: int = 5,
) -> list[dict]:
    out: list[dict] = []
    for i in _order(texts, seed):
        if len(out) == n:
            break
        if i in sampler.used:
            continue
        q = sampler.ask(llm, GEN_SYSTEM, f"Title: {titles[i]}\n\nAbstract: {texts[i][:1500]}", 80)
        if classify(q, sampler.seen) == "ok" and i not in search(q, k):
            sampler.skip("single_new", "source_not_in_top_k")
            continue
        if sampler.accept("single_new", q, [i]):
            out.append(
                {"id": f"s{len(out):03d}", "question": q, "source_doc": i, "provenance": llm.name}
            )
    if len(out) < n:
        raise RuntimeError(f"single_new: only {len(out)} of {n} questions from the whole corpus")
    return out


def generate_multihop(
    llm: LLM,
    search: Search,
    titles: dict[str, str],
    texts: dict[str, str],
    sampler: Sampler,
    n: int = SIZES["multihop"],
    seed: int = SEEDS["multihop"],
) -> list[dict]:
    out: list[dict] = []
    for i in _order(texts, seed):
        if len(out) == n:
            break
        if i in sampler.used:
            continue
        j = next((d for d in search(f"{titles[i]} {texts[i]}", 3) if d != i), None)
        if j is None:
            sampler.skip("multihop", "no_neighbour")
            continue
        if j in sampler.used:
            sampler.skip("multihop", "neighbour_already_used")
            continue
        user = (
            f"Abstract A: {titles[i]}. {texts[i][:1200]}\n\n"
            f"Abstract B: {titles[j]}. {texts[j][:1200]}"
        )
        q = sampler.ask(llm, MULTI_SYSTEM, user, 100)
        if sampler.accept("multihop", q, [i, j]):
            out.append(
                {
                    "id": f"m{len(out):03d}",
                    "question": q,
                    "source_docs": [i, j],
                    "provenance": llm.name,
                }
            )
    if len(out) < n:
        raise RuntimeError(f"multihop: only {len(out)} of {n} questions from the whole corpus")
    return out


def generate_out_of_corpus(
    llm: LLM,
    pool: list[tuple[str, str, str]],
    sampler: Sampler,
    n: int = SIZES["out_of_corpus"],
    seed: int = SEEDS["out_of_corpus"],
) -> list[dict]:
    """``pool``: (id, primary category, "title. abstract") of the first non-cs.*
    abstracts in shard order, as ``embed._iter_rows`` yields them."""
    by_id = {i: (cat, text) for i, cat, text in pool}
    out: list[dict] = []
    for i in _order(by_id, seed):
        if len(out) == n:
            break
        if i in sampler.used:
            continue
        cat, text = by_id[i]
        q = sampler.ask(llm, OOC_SYSTEM, text[:1500], 80)
        if sampler.accept("out_of_corpus", q, [i]):
            out.append(
                {
                    "id": f"o{len(out):03d}",
                    "question": q,
                    "source_doc": i,
                    "source_category": cat,
                    "provenance": llm.name,
                }
            )
    if len(out) < n:
        raise RuntimeError(f"out_of_corpus: only {len(out)} of {n} questions from the pool")
    return out


def ooc_pool(rows: Iterable[tuple[str, str, str]], size: int = OOC_POOL) -> list:
    """The first ``size`` abstracts whose primary category is outside cs.*, as
    the note says, old-style archives without a dot (astro-ph, hep-th) included.
    Some rows carry every category space-joined; the first is the primary."""
    pool = []
    for i, primary, text in rows:
        cat = (primary.split() or [""])[0]
        if not cat.startswith("cs."):
            pool.append((i, cat, text))
            if len(pool) == size:
                break
    return pool


def generate_all(
    llm: LLM,
    search: Search,
    titles: dict[str, str],
    texts: dict[str, str],
    pool: list[tuple[str, str, str]],
    existing: list[dict],
    sizes: dict[str, int] = SIZES,
) -> tuple[dict[str, list[dict]], dict]:
    """The three new sets, in the plan's order, and the generation record."""
    sampler = Sampler(existing)
    sets = {
        "single_new": generate_single(llm, search, titles, texts, sampler, sizes["single_new"]),
        "multihop": generate_multihop(llm, search, titles, texts, sampler, sizes["multihop"]),
        "out_of_corpus": generate_out_of_corpus(llm, pool, sampler, sizes["out_of_corpus"]),
    }
    record = {
        "rule": "bench/answer_v2_questions.py module docstring (DESIGN.md 2.6, 'Running it')",
        "model": llm.name,
        "seeds": SEEDS,
        "sizes": {k: len(v) for k, v in sets.items()},
        "existing_questions": len(existing),
        "counts": {k: dict(v) for k, v in sampler.counts.items()},
        "model_calls": sampler.calls,
        "ooc_pool": len(pool),
    }
    return sets, record


def export_inputs(
    sets: dict[str, list[dict]],
    search: Search,
    titles: dict[str, str],
    texts: dict[str, str],
    k: int = 5,
) -> dict:
    """Every question with its BM25 top-k passages, frozen before any answer is
    drafted; v1 reads exactly these, and so does v2 when its planner issues no
    sub-query. ``sets`` maps a set name to its questions, in file order."""
    out: dict = {"retrieval": f"BM25 top-{k}", "k": k, "sets": {}}
    for kind, rows in sets.items():
        out["sets"][kind] = [
            {
                **row,
                "passages": [
                    {"doc_id": d, "title": titles[d], "text": texts[d]}
                    for d in search(row["question"], k)
                ],
            }
            for row in rows
        ]
    return out


def sha256_lines(rows: list[dict]) -> str:
    """The sha256 of a question file as written (one JSON object per line)."""
    return hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_gzip_json(path: Path, obj: dict) -> None:
    """Gzip JSON whose bytes depend only on ``obj``: mtime 0 and no file name in
    the header (``GzipFile(path)`` would store the name, so the same content
    written to two paths would differ)."""
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        f.write((json.dumps(obj) + "\n").encode())
