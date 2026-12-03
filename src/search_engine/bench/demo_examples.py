"""Record example searches for the demo page's offline mode.

    uv run python -m search_engine.bench.demo_examples

Runs a fixed set of queries through our BM25 index over the first 100,000
arXiv CS abstracts (the index ``bench/answer_eval.py`` builds and caches) and
writes the top hits with titles and snippets to ``results/demo_examples.json``.
When the live API is unreachable the page shows these recorded results,
labelled as recorded, instead of a broken search box. One misspelled query is
included and corrected with the speller built from the same corpus, so the
offline page shows the correction path too.
"""

from __future__ import annotations

import time
from pathlib import Path

from search_engine import Speller
from search_engine.bench.answer_eval import build_index, load_corpus
from search_engine.bench.util import machine, save

QUERIES = [
    "graph neural networks for molecules",
    "differential privacy in federated learning",
    "reinforcement learning for robot manipulation",
    "byzantine fault tolerant consensus",
    "approximate nearest neighbor search",
    "quantum error correcting codes",
    "adversarial examples for image classifiers",
    "reinforcment lerning",  # misspelled on purpose: shows the correction
]
K = 5
SNIPPET = 300


def main() -> None:
    n = 100_000
    titles, texts = load_corpus(n)
    ix = build_index(texts, titles, Path("data/indexes") / f"arxiv_cs_{n}.idx")
    sp = Speller(max_distance=2, min_count=1)
    for i, t in texts.items():
        sp.add_text(f"{titles[i]} {t}")
    sp.build()
    examples = []
    for q in QUERIES:
        corrected = sp.correct(q)
        t0 = time.perf_counter()
        hits = ix.search(corrected, K)
        took = (time.perf_counter() - t0) * 1e3
        examples.append(
            {
                "query": q,
                "corrected": corrected if corrected != q else None,
                "took_ms": took,
                "hits": [
                    {
                        "doc_id": d,
                        "score": s,
                        "title": titles[d],
                        "snippet": texts[d][:SNIPPET],
                    }
                    for d, s in hits
                ],
            }
        )
    payload = {
        "machine": machine(),
        "corpus": f"first {n:,} arXiv cs.* abstracts",
        "ranker": "bm25 k1=0.9 b=0.4 over title + abstract",
        "k": K,
        "examples": examples,
    }
    path = save("demo_examples", payload)
    for e in examples:
        top = e["hits"][0]["title"] if e["hits"] else "-"
        print(f"{e['query']!r} -> {e['corrected'] or ''} {top[:70]}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
