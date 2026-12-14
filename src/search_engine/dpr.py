"""The DPR Wikipedia passages and the retrieval accuracy scored on them.

The corpus is ``psgs_w100.tsv.gz`` from the DPR release: English Wikipedia of
December 2018 cut into 21,015,324 passages of 100 words. A question counts as
answered at ``k`` when one of the first ``k`` passages holds one of its answer
strings, matched the way DPR and Pyserini match them: both sides NFD
normalized, cut into tokens by DPR's ``SimpleTokenizer`` and lowercased, the
answer's tokens found as a run in the passage's body (not its title).
"""

from __future__ import annotations

import ast
import csv
import gzip
import re
import unicodedata
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path

PASSAGES_URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"
PASSAGES_GZ_BYTES = 4_694_541_059
PASSAGES = 21_015_324
QUESTIONS_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/nq-test.qa.csv"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "dpr"

# SimpleTokenizer's pattern is "([\p{L}\p{N}\p{M}]+)|([^\p{Z}\p{C}])": a run of
# letters, numbers and marks, or one other character that is neither a
# separator nor a control. On ASCII that is this:
_ASCII = re.compile(r"[A-Za-z0-9]+|[!-/:-@\[-`{-~]")
_KIND: dict[str, int] = {}


def _kind(ch: str) -> int:
    """0 for a separator or control (skipped), 1 for a letter, number or
    mark (joined into a run), 2 for anything else (a token by itself)."""
    k = _KIND.get(ch)
    if k is None:
        major = unicodedata.category(ch)[0]
        k = 1 if major in "LNM" else 0 if major in "ZC" else 2
        _KIND[ch] = k
    return k


def _tokens_any(text: str) -> list[str]:
    out: list[str] = []
    start = -1
    for i, ch in enumerate(text):
        k = _kind(ch)
        if k == 1:
            if start < 0:
                start = i
            continue
        if start >= 0:
            out.append(text[start:i])
            start = -1
        if k == 2:
            out.append(ch)
    if start >= 0:
        out.append(text[start:])
    return out


def tokens(text: str) -> list[str]:
    """``SimpleTokenizer().tokenize(normalize('NFD', text)).words(uncased=True)``."""
    text = unicodedata.normalize("NFD", text)
    found = _ASCII.findall(text) if text.isascii() else _tokens_any(text)
    return [t.lower() for t in found]


def has_answer(answers: Sequence[Sequence[str]], passage: Sequence[str]) -> bool:
    """Whether any of ``answers`` (each already ``tokens``) is a run of
    ``passage``'s tokens. As in DPR, an answer with no tokens matches."""
    n = len(passage)
    for a in answers:
        m = len(a)
        if m == 0:
            return True
        first = a[0]
        for i in range(n - m + 1):
            if passage[i] == first and list(passage[i : i + m]) == list(a):
                return True
    return False


def top_k_accuracy(found: Sequence[Sequence[bool]], ks: Sequence[int]) -> dict[int, float]:
    """The share of questions with an answering passage among their first
    ``k``; ``found[q][r]`` says whether question ``q``'s hit at rank ``r``
    holds an answer. A question with fewer than ``k`` hits is scored on those."""
    n = len(found)
    return {k: sum(any(f[:k]) for f in found) / n if n else 0.0 for k in ks}


def iter_passages(path: Path, limit: int = 0) -> Iterator[tuple[str, str, str]]:
    """``(id, title, text)`` of each passage of the gzipped TSV, in file order.
    The file has a header row, tab-separated fields and the text in double
    quotes with a quote doubled, which is what DPR's own reader assumes."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        n = 0
        for row in csv.reader(f, delimiter="\t"):
            if row[0] == "id":
                continue
            yield row[0], row[2], row[1]
            n += 1
            if limit and n >= limit:
                return


def indexed_text(title: str, text: str) -> str:
    """What is indexed for a passage: its title and its text."""
    return f"{title} {text}" if title else text


def load_questions(path: Path) -> list[tuple[str, list[str]]]:
    """``(question, answers)`` per line of DPR's ``*.qa.csv``: the question,
    a tab, and the answers as a Python list literal."""
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            answers = ast.literal_eval(row[1])
            if not isinstance(answers, list) or not all(isinstance(a, str) for a in answers):
                raise ValueError(f"not a list of answer strings: {row[1]!r}")
            out.append((row[0], answers))
    return out


def fetch(url: str, path: Path) -> Path:
    """Download ``url`` to ``path`` unless it is there; through a temporary
    name, so a cut download is not taken for the file."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path
