"""Wordings the README must keep: what the SPLADE model is and which norms
the Lucene parity claim holds with (resume review, 2026-12-21)."""

from __future__ import annotations

import re
from pathlib import Path

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()


def test_the_splade_model_is_described_as_fine_tuned_from_cocondenser() -> None:
    assert "SPLADE (learned sparse) fine-tuned here from coCondenser" in README
    assert "a SPLADE model fine-tuned here from coCondenser" in README
    # never "trained here" for the model the row is met with
    assert not re.search(r"SPLADE[^.|]{0,40}\btrained here", README)


def test_the_lucene_parity_claim_names_its_norms() -> None:
    headline = next(line for line in README.splitlines() if line.startswith("| BM25 on 13 BEIR"))
    assert "within 0.3 points of Lucene on every dataset with Lucene's 1-byte length norms" in (
        headline
    )
    assert "The 0.3 holds with Lucene's 1-byte norms only. With exact document lengths" in README
    assert "Touché-2020's -0.58 (against it)" in README
