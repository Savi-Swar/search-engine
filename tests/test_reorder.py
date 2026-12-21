"""Document reordering by recursive graph bisection, through the Python API."""

from __future__ import annotations

import random

import pytest

from search_engine import InvertedIndex


def topical(n: int, topics: int, seed: int) -> InvertedIndex:
    rng = random.Random(seed)
    ix = InvertedIndex()
    for i in range(n):
        t = i % topics
        words = [f"t{t}w{rng.randrange(25)}" for _ in range(rng.randrange(3, 12))]
        words += [f"common{rng.randrange(5)}"]
        ix.add(f"d{i}", " ".join(words))
    ix.build()
    return ix


def hits(ix: InvertedIndex, q: str, k: int) -> list[tuple[str, float]]:
    return sorted(ix.search(q, k))


@pytest.mark.parametrize("packed", [False, True])
def test_a_permuted_index_returns_the_same_documents_and_scores(packed: bool) -> None:
    ix = topical(900, 3, 1)
    if packed:
        ix.pack()
    order, stats = ix.bp_order()
    assert sorted(order) == list(range(900))
    assert stats["swaps"] > 0 and stats["splits"] > 0
    re = ix.permuted(order)
    assert re.is_packed == packed
    assert re.num_docs == ix.num_docs
    for q in ["t0w1 t0w2", "t1w3 common2", "t2w7 t0w7 t1w7", "common0 common1"]:
        # every match, so ties at the k-th score cannot differ
        assert hits(re, q, 900) == hits(ix, q, 900)
        for arm in ("block_max", "block_maxscore"):
            setattr(re, arm, True)
            assert hits(re, q, 900) == hits(ix, q, 900)
            setattr(re, arm, False)


def test_bp_lowers_the_gap_cost_of_interleaved_topics() -> None:
    ix = topical(1024, 4, 2)
    order, _ = ix.bp_order()
    re = ix.permuted(order)
    assert re.log_gap_bits() < 0.7 * ix.log_gap_bits()
    assert ix.bp_order() == (order, ix.bp_order()[1])


def test_permuted_refuses_a_bad_order_and_deleted_documents() -> None:
    ix = topical(20, 2, 3)
    with pytest.raises(ValueError):
        ix.permuted([0, 1])
    with pytest.raises(ValueError):
        ix.permuted([0] * 20)
    ix.delete("d3")
    with pytest.raises(ValueError, match="deleted"):
        ix.permuted(list(range(20)))
