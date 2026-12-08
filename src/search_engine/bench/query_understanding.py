"""Speller accuracy and autocomplete latency on the arXiv CS corpus.

    uv run python -m search_engine.bench.query_understanding --n 100000

Vocabulary: surface words of the first ``--n`` arXiv CS abstracts (title +
abstract). Speller: for ``--typos`` vocabulary words with count >= 5, apply one
random edit (delete, insert, substitute, adjacent transpose) and, separately,
two, and report how often the top suggestion is the original word, with the
per-lookup latency. Autocomplete over the titles, weighted 1 each: latency per
lookup for strings of 1 to 8 characters cut at a random position of real
titles (so most are not the start of any title; ``bench/autocomplete_demo.py``
times title starts and the largest ranges on the demo's table), top-10. Single
thread.
"""

from __future__ import annotations

import argparse
import random
import string
import time
from collections.abc import Sequence

from search_engine import Autocomplete, Speller, surface_words
from search_engine.bench.answer_eval import load_corpus
from search_engine.bench.util import machine, percentiles, save


def one_edit(word: str, rng: random.Random) -> str:
    letters = string.ascii_lowercase
    kind = rng.choice(["delete", "insert", "substitute", "transpose"])
    i = rng.randrange(len(word))
    if kind == "delete" and len(word) > 2:
        return word[:i] + word[i + 1 :]
    if kind == "insert":
        return word[:i] + rng.choice(letters) + word[i:]
    if kind == "substitute":
        c = rng.choice([x for x in letters if x != word[i]])
        return word[:i] + c + word[i + 1 :]
    if len(word) > 2:
        i = rng.randrange(len(word) - 1)
        if word[i] != word[i + 1]:
            return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    return word[:i] + rng.choice(letters) + word[i:]


def time_prefixes(
    ac: Autocomplete,
    titles: Sequence[str],
    per_length: int,
    rng: random.Random,
    k: int = 10,
    at_start: bool = False,
    scan: bool = False,
) -> dict[str, dict]:
    """Latency of ``ac.complete(s, k)`` for strings ``s`` of 1 to 8 characters.

    For each length, ``per_length`` strings are cut from a random title of
    ``titles`` (lower-cased). By default the cut is at a random position, so
    most of them are not the start of any title: the table completes from the
    start of an entry, and such a string matches only where some title happens
    to begin with it. With ``at_start`` the string is the title's first
    characters (the title trimmed first, as the table trims its entries): what
    someone typing that title sends, and it always has a completion.

    ``scan`` answers strings of three or more characters by reading their whole
    range (``complete(..., block_max=False)``), as every lookup of that length
    was answered before the table had block maxima; one and two characters
    keep their precomputed tables either way.

    Titles shorter than the length and strings that are only whitespace are
    skipped, so a length can have fewer queries than asked for. The keys are
    ``prefix_len_<n>`` in every mode."""
    out: dict[str, dict] = {}
    for plen in range(1, 9):
        lat = []
        sizes = []
        block_max = not (scan and plen >= 3)
        for _ in range(per_length):
            t = rng.choice(titles).lower()
            if at_start:
                t = t.strip()
            if len(t) < plen:
                continue
            start = 0 if at_start else rng.randrange(0, max(1, len(t) - plen))
            prefix = t[start : start + plen]
            if not prefix.strip():
                continue
            t1 = time.perf_counter()
            found = ac.complete(prefix, k, block_max)
            lat.append((time.perf_counter() - t1) * 1e3)
            sizes.append(len(found))
        out[f"prefix_len_{plen}"] = {
            "queries": len(lat),
            "latency_ms": percentiles(lat),
            "mean_results": sum(sizes) / len(sizes) if sizes else 0,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--typos", type=int, default=2000)
    ap.add_argument("--prefixes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    titles, texts = load_corpus(args.n)
    t0 = time.perf_counter()
    sp = Speller(max_distance=2, min_count=1)
    for i in texts:
        sp.add_text(f"{titles[i]} {texts[i]}")
    sp.build()
    speller_build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ac = Autocomplete(precomputed_k=10)
    for t in titles.values():
        ac.add(t, 1)
    ac.build()
    ac_build_s = time.perf_counter() - t0

    # Vocabulary words worth correcting to: seen at least 5 times, length >= 4.
    vocab = [w for w in {w for t in texts.values() for w in surface_words(t)} if len(w) >= 4]
    vocab = [w for w in vocab if sp.count(w) >= 5]
    vocab.sort()
    sample = rng.sample(vocab, min(args.typos, len(vocab)))
    speller: dict[str, dict] = {}
    for edits in (1, 2):
        hits = 0
        lat = []
        for w in sample:
            typo = w
            for _ in range(edits):
                typo = one_edit(typo, rng)
            if typo == w:
                continue
            t = time.perf_counter()
            s = sp.suggest(typo, 1)
            lat.append((time.perf_counter() - t) * 1e3)
            hits += bool(s) and s[0][0] == w
        speller[f"{edits}_edit"] = {
            "queries": len(lat),
            "top1_accuracy": hits / len(lat),
            "latency_ms": percentiles(lat),
        }

    autocomplete = time_prefixes(ac, list(titles.values()), args.prefixes, rng)

    payload = {
        "machine": machine(),
        "corpus": f"first {args.n:,} arXiv cs.* abstracts",
        "speller": {
            "vocabulary": len(sp),
            "build_s": speller_build_s,
            "max_distance": 2,
            "typo_words_sampled": len(sample),
            **speller,
        },
        "autocomplete": {
            "entries": len(ac),
            "build_s": ac_build_s,
            "k": 10,
            **autocomplete,
        },
    }
    path = save("query_understanding", payload)
    print(f"speller: {len(sp):,} words, build {speller_build_s:.1f}s")
    for k, v in speller.items():
        print(
            f"  {k}: top-1 {v['top1_accuracy']:.3f} over {v['queries']} typos, "
            f"p50 {v['latency_ms']['p50']:.3f} ms, p99 {v['latency_ms']['p99']:.3f} ms"
        )
    print(f"autocomplete: {len(ac):,} titles, build {ac_build_s:.1f}s")
    for k, v in autocomplete.items():
        print(
            f"  {k}: p50 {v['latency_ms']['p50']:.4f} ms, p99 {v['latency_ms']['p99']:.4f} ms, "
            f"mean results {v['mean_results']:.1f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
