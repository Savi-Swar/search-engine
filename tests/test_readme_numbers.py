"""Every number in README.md is rendered from, or mapped to, a committed result.

See ``search_engine.readme`` and ``tests/readme_numbers.toml``.
"""

import tomllib

from search_engine.readme import MANIFEST, README, check, check_numbers, number_tokens, render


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
