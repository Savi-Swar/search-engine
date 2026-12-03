"""How often does our analyzer produce exactly Lucene's token stream?

    uv run python -m search_engine.bench.analyzer_agreement lucene_tokens.jsonl

The input has one ``{"_id", "text", "lucene": [tokens]}`` per line, written by
Pyserini's ``Analyzer(get_lucene_analyzer())`` (the analyzer the BEIR flat
reference indexes were built with) over BEIR ``title + " " + text``; the
generator script is in the docstring of ``tests/test_analyzer_lucene.py``.
Reports the fraction of documents whose token streams are identical, the
token-level difference, and which tokens make up the differences. Writes
``results/analyzer_agreement.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from search_engine import analyze
from search_engine.bench.util import machine, save


def compare(rows: list[dict]) -> dict:
    identical = 0
    only_lucene: Counter[str] = Counter()
    only_ours: Counter[str] = Counter()
    lucene_tokens = 0
    differing: list[str] = []
    for r in rows:
        ours = analyze(r["text"])
        lucene_tokens += len(r["lucene"])
        if ours == r["lucene"]:
            identical += 1
            continue
        differing.append(r["_id"])
        a, b = Counter(r["lucene"]), Counter(ours)
        only_lucene.update(a - b)
        only_ours.update(b - a)
    return {
        "documents": len(rows),
        "identical_documents": identical,
        "agreement": identical / len(rows) if rows else None,
        "lucene_tokens": lucene_tokens,
        "tokens_only_in_lucene": sum(only_lucene.values()),
        "tokens_only_in_ours": sum(only_ours.values()),
        "most_common_only_in_lucene": only_lucene.most_common(15),
        "most_common_only_in_ours": only_ours.most_common(15),
        "differing_ids": differing,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokens", type=Path)
    ap.add_argument("--dataset", default="scifact")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.tokens.open()]
    out = compare(rows)
    payload = {
        "machine": machine(),
        "dataset": args.dataset,
        "reference": "pyserini.analysis.Analyzer(get_lucene_analyzer()) (Anserini default "
        "English analyzer: StandardTokenizer, possessive filter, lowercase, Lucene English "
        "stop words, Porter stemmer)",
        "text": "BEIR title + ' ' + text, first N documents of corpus.jsonl",
        **out,
    }
    path = save("analyzer_agreement", payload)
    print(
        f"{out['identical_documents']}/{out['documents']} identical "
        f"({out['agreement']:.4f}); tokens only in Lucene {out['tokens_only_in_lucene']}, "
        f"only in ours {out['tokens_only_in_ours']} of {out['lucene_tokens']}"
    )
    print("only in Lucene:", out["most_common_only_in_lucene"])
    print("only in ours:", out["most_common_only_in_ours"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
