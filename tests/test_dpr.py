"""search_engine.dpr: the passage file's reader and DPR's answer match."""

from __future__ import annotations

import gzip
import random
import unicodedata
from pathlib import Path

import pytest

from search_engine import dpr
from search_engine.dpr import has_answer, tokens, top_k_accuracy


def test_tokens_are_runs_of_letters_numbers_marks_or_one_other_character() -> None:
    assert tokens("May 18 , 2018") == ["may", "18", ",", "2018"]
    assert tokens("U.S. $1,000 (approx.)") == [
        *["u", ".", "s", ".", "$", "1", ",", "000", "(", "approx", ".", ")"]
    ]
    # an underscore is punctuation here, not part of a word, and controls are skipped
    assert tokens("a_b\tc\x00d​e") == ["a", "_", "b", "c", "d", "e"]
    assert tokens("") == [] and tokens(" \n ") == []
    # NFD first: the accent becomes a mark, which stays in its word
    assert tokens("Röntgen") == [unicodedata.normalize("NFD", "röntgen")]
    assert tokens("Röntgen") == tokens(unicodedata.normalize("NFD", "RÖNTGEN"))
    # CJK and digits of other scripts are letters and numbers; symbols stand alone
    assert tokens("東京 2020年 ٣٤ → ok") == ["東京", "2020年", "٣٤", "→", "ok"]


def test_the_ascii_path_agrees_with_the_general_one_on_every_ascii_string() -> None:
    rng = random.Random(5)
    every = "".join(chr(c) for c in range(128))
    assert dpr._ASCII.findall(every) == dpr._tokens_any(every)
    for _ in range(300):
        s = "".join(chr(rng.randrange(128)) for _ in range(rng.randrange(40)))
        assert dpr._ASCII.findall(s) == dpr._tokens_any(s), repr(s)


def test_tokens_agree_with_dprs_own_pattern() -> None:
    import regex  # DPR and Pyserini use this package; it is in the dev group

    flags = regex.IGNORECASE + regex.UNICODE + regex.MULTILINE
    pattern = regex.compile(r"([\p{L}\p{N}\p{M}]+)|([^\p{Z}\p{C}])", flags=flags)

    def theirs(text: str) -> list[str]:
        text = unicodedata.normalize("NFD", text)
        return [m.group().lower() for m in pattern.finditer(text)]

    rng = random.Random(11)
    # also CJK, an Arabic digit, an arrow, a combining accent, a zero-width
    # space, a no-break space, controls, and two characters outside the BMP
    extra = [0x6771, 0x4EAC, 0x5E74, 0x663, 0x2192, 0x20AC, 0x301, 0x200B, 0xA0, 0xA, 0x9, 0x0]
    pool = [chr(c) for c in [*range(0x20, 0x250), *extra, 0x1D518, 0x1F600]]
    for _ in range(2000):
        s = "".join(rng.choice(pool) for _ in range(rng.randrange(30)))
        assert tokens(s) == theirs(s), repr(s)


def test_has_answer_is_a_run_of_tokens_not_a_substring() -> None:
    passage = tokens("The prize went to Wilhelm Conrad Röntgen in 1901.")
    assert has_answer([tokens("Wilhelm Conrad Röntgen")], passage)
    assert has_answer([tokens("nobody"), tokens("in 1901")], passage)
    assert has_answer([tokens("1901.")], passage) and has_answer([tokens("THE PRIZE")], passage)
    # part of a token is not a match, nor tokens out of order or with one between
    assert not has_answer([tokens("190")], passage)
    assert not has_answer([tokens("Conrad Wilhelm")], passage)
    assert not has_answer([tokens("Wilhelm Röntgen")], passage)
    assert not has_answer([tokens("in 1901 .!")], passage)
    assert not has_answer([], passage) and not has_answer([tokens("x")], [])
    # the whole passage, and its first and last tokens
    assert has_answer([passage], passage) and has_answer([passage[:1]], passage)
    assert has_answer([passage[-1:]], passage) and not has_answer([[*passage, "x"]], passage)
    # DPR's loop finds an answer with no tokens everywhere, an empty passage included
    assert has_answer([tokens("  ")], passage) and has_answer([[]], [])


def test_top_k_accuracy_counts_a_question_once() -> None:
    found = [[False, True, True], [False, False, False], [True], []]
    assert top_k_accuracy(found, [1, 2, 3, 100]) == {1: 0.25, 2: 0.5, 3: 0.5, 100: 0.5}
    assert top_k_accuracy([], [20]) == {20: 0.0}


def write_tsv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    """Rows of (id, text, title) as the DPR file has them: CRLF line ends, the
    text quoted with a quote doubled."""
    lines = ["id\ttext\ttitle"]
    for i, text, title in rows:
        quoted = text.replace('"', '""')
        lines.append(f'{i}\t"{quoted}"\t{title}')
    with gzip.open(path, "wb") as f:
        f.write(("\r\n".join(lines) + "\r\n").encode())


def test_iter_passages_reads_the_files_quoting_and_skips_the_header(tmp_path: Path) -> None:
    rows = [
        ("1", 'Aaron Aaron ( or ; "Ahärôn") is a prophet', "Aaron"),
        ("2", "a tab\tinside and a\nline break", "Ab, the second"),
        ("3", "plain", ""),
    ]
    path = tmp_path / "p.tsv.gz"
    write_tsv(path, rows)
    got = list(dpr.iter_passages(path))
    assert got == [(i, title, text) for i, text, title in rows]
    assert list(dpr.iter_passages(path, limit=2)) == got[:2]
    assert dpr.indexed_text("Aaron", "is a prophet") == "Aaron is a prophet"
    assert dpr.indexed_text("", "plain") == "plain"


def test_load_questions_reads_the_answer_lists(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text(
        "who got the first nobel prize in physics\t['Wilhelm Conrad Röntgen']\n"
        "which mode is used\t['Olivia', 'MFSK']\n"
        'who said "it\'s"\t["it\'s me"]\n',
        encoding="utf-8",
    )
    assert dpr.load_questions(path) == [
        ("who got the first nobel prize in physics", ["Wilhelm Conrad Röntgen"]),
        ("which mode is used", ["Olivia", "MFSK"]),
        ('who said "it\'s"', ["it's me"]),
    ]
    path.write_text("q\t__import__('os').getcwd()\n")
    with pytest.raises(ValueError):
        dpr.load_questions(path)
    path.write_text("q\t'one string'\n")
    with pytest.raises(ValueError, match="not a list"):
        dpr.load_questions(path)


def test_fetch_keeps_a_file_that_is_there_and_leaves_no_partial(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")
    dst = tmp_path / "sub" / "dst.bin"
    assert dpr.fetch(src.as_uri(), dst) == dst and dst.read_bytes() == b"payload"
    src.write_bytes(b"changed")
    assert dpr.fetch(src.as_uri(), dst).read_bytes() == b"payload"
    with pytest.raises(OSError):
        dpr.fetch((tmp_path / "absent").as_uri(), tmp_path / "sub" / "other.bin")
    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["dst.bin"]
