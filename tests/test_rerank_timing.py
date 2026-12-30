"""The unscored cross-encoder timing's inputs (no GPU needed)."""

from __future__ import annotations

import pytest

from search_engine.bench.rerank_timing import full_length, main, margin_pairs
from search_engine.pins import ELECTRA_BASE, revision_for

ROWS = [("q1", "pos one", "neg one", 1.0), ("q2", "pos two", "neg two", 2.0)]


def test_margin_pairs_take_each_query_with_its_positive_then_its_negative():
    assert margin_pairs(ROWS, 3) == (["q1", "q1", "q2"], ["pos one", "neg one", "pos two"])
    assert margin_pairs(ROWS, 4)[1] == ["pos one", "neg one", "pos two", "neg two"]
    with pytest.raises(SystemExit, match="fewer than 5"):
        margin_pairs(ROWS, 5)


def test_full_length_passages_have_exactly_the_words_asked_for():
    out = full_length(["a b c", "", "one"], 1024)
    assert [len(p.split()) for p in out] == [1024, 1024, 1024]
    assert out[0].startswith("a b c a b c") and set(out[1].split()) == {"x"}


def test_the_base_must_be_pinned():
    assert revision_for(ELECTRA_BASE["repo"]) == ELECTRA_BASE["revision"]
    with pytest.raises(SystemExit, match="not a pinned repo"):
        main(["--base", "bert-large-uncased", "--distil", "d", "--name", "n"])
