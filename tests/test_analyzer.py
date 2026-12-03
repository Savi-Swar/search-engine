from search_engine import analyze


def test_lucene_like_pipeline() -> None:
    toks = analyze("The Microstructural development of human newborns' brains is assessed")
    assert toks == ["microstructur", "develop", "human", "newborn", "brain", "assess"]


def test_stop_words_dropped_numbers_kept() -> None:
    assert analyze("a 3.5 mg dose of the drug") == ["3.5", "mg", "dose", "drug"]


def test_porter_cases() -> None:
    assert analyze("generalizations oscillators relational") == ["gener", "oscil", "relat"]


def test_empty() -> None:
    assert analyze("") == []
    assert analyze("the and of") == []
