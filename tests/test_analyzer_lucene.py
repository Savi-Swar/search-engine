"""Our analyzer against Lucene's token streams on real documents.

The fixture holds the first 200 SciFact documents (``title + " " + text``, cut
to 500 characters) with the token stream Pyserini's Lucene analyzer produced
for each, the analyzer the BEIR reference indexes were built with. It was
written once with Pyserini (Java 21, see CLAUDE.md):

    from pyserini.analysis import Analyzer, get_lucene_analyzer
    an = Analyzer(get_lucene_analyzer())
    {"_id": ..., "text": text[:500], "lucene": an.analyze(text[:500])}

``results/analyzer_agreement.json`` has the same comparison over 2,000 full
documents (``bench/analyzer_agreement.py``) for the analyzer before
2026-12-31; ``results/analyzer_corpora.json`` counts whole corpora against
Lucene itself (``lucene_chars corpora``).

The second fixture is 3,000 seeded random strings made of the characters
where the two analyzers have differed, with the token streams Lucene's
analyzer in Anserini 2.4.0 returned (``python -m
search_engine.bench.lucene_chars fixture``).
"""

import json
from pathlib import Path

from search_engine import analyze

FIXTURE = Path(__file__).parent / "fixtures" / "lucene_tokens_scifact_200.jsonl"
FUZZ = Path(__file__).parent / "fixtures" / "lucene_tokens_fuzz.jsonl"


def test_token_streams_match_lucene_on_scifact():
    rows = [json.loads(line) for line in FIXTURE.open()]
    assert len(rows) == 200
    for r in rows:
        assert analyze(r["text"]) == r["lucene"], r["_id"]


def emoji_or_hebrew_edge(text: str) -> bool:
    """The known differences: emoji sequences with a skin tone, a keycap
    mark or a flag letter, and Hebrew letters next to an apostrophe."""
    return any(
        0x1F3FB <= ord(c) <= 0x1F3FF
        or 0x1F1E6 <= ord(c) <= 0x1F1FF
        or c == "\u20e3"
        or 0x05D0 <= ord(c) <= 0x05F4
        for c in text
    )


def test_token_streams_match_lucene_on_random_strings():
    rows = [json.loads(line) for line in FUZZ.open(encoding="utf-8")]
    assert len(rows) == 3000
    differ = [r for r in rows if analyze(r["text"]) != r["lucene"]]
    plain = [r for r in rows if not emoji_or_hebrew_edge(r["text"])]
    assert len(plain) > 1500
    for r in plain:
        assert analyze(r["text"]) == r["lucene"], r["text"]
    # Pinned: a change to the analyzer moves this count, up or down.
    assert len(differ) == 10
