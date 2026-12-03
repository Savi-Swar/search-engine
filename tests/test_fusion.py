import pytest

from search_engine.fusion import convex, rrf


def test_rrf_prefers_documents_high_in_both_lists() -> None:
    a = [("x", 3.0), ("y", 2.0), ("z", 1.0)]
    b = [("y", 0.9), ("w", 0.8), ("x", 0.7)]
    fused = rrf([a, b], k=60)
    order = [d for d, _ in fused]
    assert order[:2] == ["y", "x"] or order[:2] == ["x", "y"]
    assert dict(fused)["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert dict(fused)["z"] == pytest.approx(1 / 63)


def test_rrf_depth_and_empty() -> None:
    assert rrf([]) == []
    assert rrf([[("a", 1.0), ("b", 0.5)]], depth=1) == [("a", 1 / 61)]


def test_convex_endpoints_and_normalisation() -> None:
    lex = [("a", 10.0), ("b", 5.0)]
    den = [("b", 0.9), ("c", 0.5), ("d", 0.1)]
    assert [d for d, _ in convex(lex, den, alpha=1.0)][:2] == ["a", "b"]
    assert [d for d, _ in convex(lex, den, alpha=0.0)][:3] == ["b", "c", "a"]  # a ties d at 0
    mid = dict(convex(lex, den, alpha=0.5))
    assert mid["b"] == pytest.approx(0.5 * 0.0 + 0.5 * 1.0)
    assert mid["a"] == pytest.approx(0.5)
    assert mid["c"] == pytest.approx(0.25)
    assert dict(convex([("a", 1.0), ("b", 1.0)], []))["a"] == pytest.approx(0.5)
