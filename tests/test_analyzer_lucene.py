"""Our analyzer against Lucene's token streams on real documents.

The fixture holds the first 200 SciFact documents (``title + " " + text``, cut
to 500 characters) with the token stream Pyserini's Lucene analyzer produced
for each, the analyzer the BEIR reference indexes were built with. It was
written once with Pyserini (Java 21, see CLAUDE.md):

    from pyserini.analysis import Analyzer, get_lucene_analyzer
    an = Analyzer(get_lucene_analyzer())
    {"_id": ..., "text": text[:500], "lucene": an.analyze(text[:500])}

``results/analyzer_agreement.json`` has the same comparison over 2,000 full
documents (``bench/analyzer_agreement.py``).
"""

import json
from pathlib import Path

from search_engine import analyze

FIXTURE = Path(__file__).parent / "fixtures" / "lucene_tokens_scifact_200.jsonl"
# Lucene's StandardTokenizer emits these symbols as tokens; ours drops them.
KNOWN_SYMBOLS = {"©", "®", "™", "↔"}


def test_token_streams_match_lucene_on_scifact():
    rows = [json.loads(line) for line in FIXTURE.open()]
    assert len(rows) == 200
    identical = sum(analyze(r["text"]) == r["lucene"] for r in rows)
    assert identical / len(rows) >= 0.99
    for r in rows:
        ours = analyze(r["text"])
        if ours != r["lucene"]:
            # The only allowed difference is a dropped symbol token.
            assert [t for t in r["lucene"] if t not in KNOWN_SYMBOLS] == ours, r["_id"]
