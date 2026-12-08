"""Training groups for the reranker fine-tune."""

from search_engine.bench.finetune_reranker import build_groups


def setup() -> tuple:
    docs = {d: d for d in "abcdefghijkz"}
    train_q = {"q": "query"}
    # z is judged relevant but sits outside both first-stage lists
    rel = {"q": {"a": 1, "z": 1, "missing": 1, "b": 0}}
    bm25 = {"q": [(x, 1.0) for x in "abcdef"]}
    dense = {"q": [(x, 1.0) for x in "aghijk"]}
    return train_q, rel, docs, bm25, dense


def test_all_positives_by_default() -> None:
    groups, dropped = build_groups(*setup(), negatives=2, in_pool=False)
    assert sorted(p for _, p, _ in groups) == ["a", "z"]
    assert dropped == 0
    # judged 0 counts as a negative; negatives keep first-stage order
    assert groups[0][2] == ["b", "c", "d", "e", "f", "g"]


def test_in_pool_drops_positives_the_first_stage_never_returns() -> None:
    groups, dropped = build_groups(*setup(), negatives=2, in_pool=True)
    assert [p for _, p, _ in groups] == ["a"]
    assert dropped == 1


def test_query_without_enough_negatives_is_skipped() -> None:
    train_q, rel, docs, _, _ = setup()
    groups, _ = build_groups(train_q, rel, docs, {"q": [("a", 1.0)]}, {"q": [("b", 1.0)]}, 2, False)
    assert groups == []
