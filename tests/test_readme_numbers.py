"""Every number in README.md is rendered from, or mapped to, a committed result.

See ``search_engine.readme`` and ``tests/readme_numbers.toml``.
"""

import tomllib

import pytest

from search_engine.readme import (
    MANIFEST,
    README,
    UNDIRECTED_LIMIT,
    check,
    check_numbers,
    directed,
    number_tokens,
    render,
    undirected,
)


def test_readme_tables_and_numbers_match_results():
    assert check() == []


def manifest() -> dict:
    return tomllib.loads(MANIFEST.read_text())


def test_a_changed_number_is_caught():
    text = README.read_text().replace("recall@10 of 0.985 at", "recall@10 of 0.986 at")
    problems = check_numbers(text, manifest())
    assert any("0.985" in p for p in problems)  # its manifest entry no longer finds it
    assert any("unmapped number '0.986'" in p for p in problems)


def test_a_new_unmapped_number_is_caught():
    text = README.read_text().replace("## Limits\n", "## Limits\n\nNew claim: 42% faster.\n")
    assert any("unmapped number '42'" in p for p in check_numbers(text, manifest()))


def test_a_hand_edited_table_is_caught():
    text = README.read_text()
    edited = text.replace("| scifact | 5,183 |", "| scifact | 5,184 |", 1)
    assert edited != text
    assert render(edited) != edited


def test_names_and_code_are_not_claims():
    toks = [
        t for _, t in number_tokens("nDCG@10 with `k = 100`, bge-small-en-v1.5 on M4.\n1. item")
    ]
    assert toks == []
    assert [t for _, t in number_tokens("gap of -0.58 and 0.5-0.7")] == ["-0.58", "0.5", "0.7"]


@pytest.mark.parametrize(
    ("value", "fmt", "way", "shown"),
    [
        (4.1169, "+.2f", "down", "+4.11"),  # a gain is never rounded up
        (3.3399, "+.2f", "down", "+3.33"),
        (0.7698, ".2f", "down", "0.76"),
        (1.0127, ".2f", "up", "1.02"),  # an "at most" bound covers its value
        (9.9726, ".2f", "up", "9.98"),
        (-0.0308, "+.2f", "down", "-0.04"),  # a gap against the engine grows
        (0.999875, ".2%", "down", "99.98%"),
        (1158.47, ",.0f", "up", "1,159"),
        (21959.6, ",.0f", "up", "21,960"),
        (42.6, "d", "down", "42"),
        (0.1 + 0.2, ".1f", "up", "0.3"),  # float noise is not a display unit
        (1.0500000000000003, ".2f", "up", "1.05"),
        (1.0501, ".2f", "up", "1.06"),
        (2.0, ".1f", "down", "2.0"),
        (2.0, ".1f", "up", "2.0"),
    ],
)
def test_directed_rounding(value, fmt, way, shown):
    assert directed(value, fmt, way) == shown


def test_directed_rounding_refuses_an_unknown_direction():
    with pytest.raises(ValueError):
        directed(1.0, ".1f", "nearest")


def test_a_number_rounded_the_flattering_way_is_caught():
    # +4.11 is the mean SPLADE gain rounded down; half-up gives +4.12
    text = README.read_text()
    assert "| +4.11 nDCG@10 over our BM25" in text
    m = manifest()
    flattering = text.replace("| +4.11 nDCG@10 over our BM25", "| +4.12 nDCG@10 over our BM25")
    problems = check_numbers(flattering, m)
    assert any("unmapped number" in p and "4.12" in p for p in problems)


def test_a_round_field_changes_what_the_checker_accepts():
    text = README.read_text()
    m = manifest()
    entry = next(
        e for e in m["n"] if e.get("text") == "+4.11" and "over our BM25 on the mean" in e["near"]
    )
    entry["round"] = "up"
    assert any("results give '+4.12'" in p for p in check_numbers(text, m))


def test_undirected_entries_only_fall():
    m = manifest()
    assert len(undirected(m)) <= UNDIRECTED_LIMIT
    extra = {"near": "x", "text": "1.0", "expr": "1.0", "fmt": ".1f"}
    m["n"] = m["n"] + [extra] * (UNDIRECTED_LIMIT - len(undirected(m)) + 1)
    assert any("no round direction" in p for p in check_numbers(README.read_text(), m))
