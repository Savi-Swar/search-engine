# ruff: noqa: RUF001
"""Character tables for the analyzer, read off Lucene itself.

Our analyzer segments words with the ``unicode-segmentation`` crate, whose
Unicode tables are newer than the ones Lucene's ``StandardTokenizer`` grammar
was generated from, and Lucene adds rules of its own (emoji tokens, runs of
Southeast Asian letters). Rather than restate Lucene's grammar, this script
runs every code point through Lucene's analyzer in a few contexts and writes
three range tables that ``crates/searchcore/src/analyzer.rs`` reads:

- ``WORD``: Lucene makes a token of the character alone.
- ``BREAK``: Lucene breaks on both sides of it in every context tried
  (between letters, between digits, after a letter) and keeps neither it
  nor a pair of it (a pair of flag letters is a token), so the analyzer may
  read it as a space.
- ``SEA``: Lucene joins it with itself but not with a following letter or
  across ``_`` (its ``SOUTHEAST_ASIAN`` rule: Thai, Lao, Myanmar, Khmer).

    uv run python -m search_engine.bench.lucene_chars tables --jar ANSERINI_FATJAR
    uv run python -m search_engine.bench.lucene_chars fuzz --jar ANSERINI_FATJAR --n 200000
    uv run python -m search_engine.bench.lucene_chars fixture --jar ANSERINI_FATJAR
    uv run python -m search_engine.bench.lucene_chars corpora --jar ANSERINI_FATJAR \
        --label after scifact nfcorpus ...

``tables`` rewrites ``crates/searchcore/src/lucene_chars.rs``. ``fuzz``
compares our analyzer with Lucene's on random strings drawn from a palette
of the characters where the two have differed and prints every difference.
``fixture`` writes ``tests/fixtures/lucene_tokens_fuzz.jsonl``, a seeded
sample with Lucene's token streams, which ``tests/test_analyzer_lucene.py``
checks without Java. ``corpora`` runs whole BEIR corpora (``title + " " +
text``, whitespace runs joined to one space as ``lucene_ab`` joins them)
through both analyzers and merges, under ``--label``, how many documents'
token streams differ into ``results/analyzer_corpora.json``; run with
another checkout's environment (``python path/to/lucene_chars.py``), it
measures that checkout's analyzer, whose commit and ``analyzer.rs`` hash it
records. ``import-lucene-ab FILE --label L --source S`` adds the MS MARCO row
of a ``lucene_ab`` run file, which counts the same way. Java 21 is needed
(see CLAUDE.md); the Lucene side is ``bench/lucene/LuceneTokens.java``,
compiled here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JAVA_SRC = ROOT / "bench" / "lucene" / "LuceneTokens.java"
TABLES = ROOT / "crates" / "searchcore" / "src" / "lucene_chars.rs"
FIXTURE = ROOT / "tests" / "fixtures" / "lucene_tokens_fuzz.jsonl"

# Each code point c goes through these contexts; "qz" and "1" are an
# ordinary word and number on either side.
CONTEXTS = ["{c}", "qz{c}qz", "1{c}1", "qz{c}", "{c}{c}", "{c}qz", "{c}_{c}"]


def java_bin(name: str) -> str:
    home = os.environ.get("JAVA_HOME")
    return str(Path(home) / "bin" / name) if home else name


def compile_tool(jar: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [java_bin("javac"), "-proc:none", "-cp", str(jar), "-d", str(out), str(JAVA_SRC)],
        check=True,
    )
    return out


def lucene_tokens(jar: Path, classes: Path, lines: list[str]) -> list[list[str]]:
    """Lucene's token stream for each line (no line may hold \\n or \\r)."""
    for line in lines:
        if "\n" in line or "\r" in line:
            raise ValueError("a line holds a line break")
    proc = subprocess.Popen(
        [java_bin("java"), "-cp", f"{jar}{os.pathsep}{classes}", "LuceneTokens"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1 << 16,
    )

    def feed() -> None:
        for line in lines:
            proc.stdin.write(line + "\n")
        proc.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    out = [[t for t in row.rstrip("\n").split("\u0001") if t] for row in proc.stdout]
    writer.join()
    if proc.wait() != 0 or len(out) != len(lines):
        raise SystemExit(f"LuceneTokens failed after {len(out)} of {len(lines)} lines")
    return out


def code_points() -> list[int]:
    return [cp for cp in range(0x110000) if cp not in (0x0A, 0x0D) and not 0xD800 <= cp <= 0xDFFF]


def classify(cp: int, outs: list[list[str]]) -> dict[str, bool]:
    """``outs`` is Lucene's output for each of CONTEXTS, in order."""
    alone, between, digits, after, double, before, under = outs
    # "a" is the one stop word of a single character: Lucene drops it as a
    # stop word, not for its character.
    word = bool(alone) or cp in (0x41, 0x61)
    return {
        "word": word,
        "break": cp >= 0x80
        and not word
        and between == ["qz", "qz"]
        and digits == ["1", "1"]
        and after == ["qz"]
        and double == [],
        # The skin-tone modifiers pass the same tests (a pair of them is one
        # emoji token); they are emoji, handled in the analyzer.
        "sea": word
        and len(double) == 1
        and len(before) == 2
        and len(under) == 2
        and not 0x1F3FB <= cp <= 0x1F3FF,
    }


def ranges(cps: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for cp in sorted(cps):
        if out and out[-1][1] == cp - 1:
            out[-1] = (out[-1][0], cp)
        else:
            out.append((cp, cp))
    return out


def sweep(jar: Path, classes: Path) -> dict[str, list[tuple[int, int]]]:
    cps = code_points()
    lines = [ctx.format(c=chr(cp)) for cp in cps for ctx in CONTEXTS]
    outs = lucene_tokens(jar, classes, lines)
    n = len(CONTEXTS)
    found: dict[str, list[int]] = {"word": [], "break": [], "sea": []}
    for i, cp in enumerate(cps):
        for name, yes in classify(cp, outs[i * n : (i + 1) * n]).items():
            if yes:
                found[name].append(cp)
    return {name: ranges(v) for name, v in found.items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render(tables: dict[str, list[tuple[int, int]]], jar: Path) -> str:
    head = [
        "// @generated by `python -m search_engine.bench.lucene_chars tables`; do not edit.",
        f"// Read off Lucene's analyzer in {jar.name} (sha256 {sha256(jar)}).",
        "// Sorted, disjoint, inclusive code point ranges; see that module's docstring.",
        "",
    ]
    body = []
    for name in ("word", "break", "sea"):
        rs = tables[name]
        body.append(f"pub static {name.upper()}: [(u32, u32); {len(rs)}] = [")
        body.extend(f"    (0x{a:04X}, 0x{b:04X})," for a, b in rs)
        body.append("];")
        body.append("")
    return "\n".join(head + body)


# ------------------------------------------------------------------ corpora

CORPORA = ROOT / "results" / "analyzer_corpora.json"
NORMALIZATION = 'title + " " + text, every whitespace run joined to one space'


def lucene_lines(jar: Path, classes: Path, items):
    """Yields (id, text, Lucene's tokens) for each (id, text) of ``items``,
    streaming through one JVM fed on a thread."""
    import collections

    proc = subprocess.Popen(
        [java_bin("java"), "-cp", f"{jar}{os.pathsep}{classes}", "LuceneTokens"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1 << 16,
    )
    pending: collections.deque = collections.deque()

    def feed() -> None:
        for doc_id, text in items:
            line = " ".join(text.split())
            pending.append((doc_id, line))
            proc.stdin.write(line + "\n")
        proc.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    for row in proc.stdout:
        doc_id, line = pending.popleft()
        yield doc_id, line, [t for t in row.rstrip("\n").split("\u0001") if t]
    writer.join()
    if proc.wait() != 0 or pending:
        raise SystemExit("LuceneTokens failed")


def corpus_row(jar: Path, classes: Path, items, analyze) -> dict:
    from collections import Counter

    n = differ = 0
    only_lucene: Counter[str] = Counter()
    only_ours: Counter[str] = Counter()
    for _, line, lucene in lucene_lines(jar, classes, items):
        n += 1
        ours = analyze(line)
        if ours != lucene:
            differ += 1
            a, b = Counter(lucene), Counter(ours)
            only_lucene.update(a - b)
            only_ours.update(b - a)
    return {
        "documents": n,
        "differ": differ,
        "only_lucene_top": only_lucene.most_common(10),
        "only_ours_top": only_ours.most_common(10),
    }


def analyzer_source() -> dict:
    """The commit and ``analyzer.rs`` of the checkout whose ``search_engine``
    is imported (not necessarily this file's)."""
    import search_engine
    from search_engine.bench.util import machine, run_commit

    src = Path(search_engine.__file__).resolve().parents[2] / "crates/searchcore/src/analyzer.rs"
    m = machine()
    return {
        **run_commit(),
        "analyzer_rs_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "cpu": m.get("cpu"),
        "extension_build": m.get("extension_build"),
    }


def merge_rows(out: Path, label: str, rows: dict[str, dict], lucene: dict) -> dict:
    data = json.loads(out.read_text()) if out.exists() else {}
    if data.get("lucene", lucene) != lucene:
        raise SystemExit(f"{out} was counted against another Lucene: {data['lucene']}")
    data["lucene"] = lucene
    data["normalization"] = NORMALIZATION
    data.setdefault("arms", {}).setdefault(label, {}).update(rows)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    return data


def corpora(jar: Path, classes: Path, label: str, names: list[str], out: Path) -> None:
    from search_engine import analyze
    from search_engine.beir import download, iter_corpus

    lucene = {"jar": jar.name, "sha256": sha256(jar)}
    for name in names:
        row = corpus_row(jar, classes, iter_corpus(download(name)), analyze)
        row["run"] = analyzer_source()
        merge_rows(out, label, {name: row}, lucene)
        print(name, row["documents"], row["differ"], flush=True)


def import_lucene_ab(path: Path, label: str, source: str, out: Path) -> None:
    """The MS MARCO row of a ``lucene_ab`` run file: its ``analyzer.docs``
    counted the same way (same jar, same whitespace join)."""
    run = json.loads(path.read_text())
    docs = run["analyzer"]["docs"]
    row = {
        "documents": docs["n"],
        "differ": docs["differ"],
        "only_lucene_top": docs["only_lucene_top"][:10],
        "only_ours_top": docs["only_ours_top"][:10],
        "run": {"source": source, "commit": run.get("commit"), "cpu": run["machine"].get("cpu")},
    }
    anserini = run["anserini"]
    merge_rows(
        out,
        label,
        {run["config"]["dataset"]: row},
        {"jar": Path(anserini["url"]).name, "sha256": anserini["sha256"]},
    )


# ------------------------------------------------------------------ fuzzing

# Pieces the random strings are made of: words and numbers, the characters
# whose handling differed, and the separators that decide word boundaries.
PALETTE = [
    "qz", "Ab", "mojo", "1", "42", "3.5", "e.g.", "U.S", "don't", "John's", "JOHN'S", "x＇s",
    "a", "the", "İ", "ΣΑΣ", "ς", "Straße", "ǅ", "ﬁ",
    " ", " ", " ", "  ", "\t", ".", ",", "'", "’", ":", ";", "-", "_", "/", "@", "#", "*", "\"",
    "©", "®", "™", "↔", "☺", "\ufe0f", "\u200d", "😀", "👨\u200d👩\u200d👧", "🇺🇸", "🇬",
    "1\ufe0f\u20e3",
    "#\ufe0f\u20e3", "\u20e3", "🏽",
    "¸", "ã¸", "Ã", "â€™", "Â", "´", "`", "^", "¨",
    "٣", "٤٥", "०", "１２", "²", "½", "①",
    "ก", "ั", "กัก", "ๆ", "ລາວ", "ကာ", "ខ្មែរ", "ᨠ",
    "中", "文", "あ", "カ", "ｶ", "ﾞ", "ー", "한국", "א", "״", "ב", "ا", "ل", "\u064b", "ह", "ि",
    "\u0301", "\u0363", "‿", "\u202f", "＿", "\u00ad", "\u200b", "\u200c", "\u2060",
    "\u0898", "ᫎ", "\u0890",
    "՚", "֊", "ꟁ", "\u0870", "𑥐", "𐞀", "\U0001f02c", "\U000e0001",
]  # fmt: skip


def random_line(rng: random.Random) -> str:
    n = rng.randint(1, 12)
    s = "".join(rng.choice(PALETTE) for _ in range(n))
    if rng.random() < 0.02:  # tokens past Lucene's 255-char limit
        s += rng.choice(["a", "1", "ก", "กั", "é", "a\u0301"]) * rng.randint(120, 300)
        s += rng.choice(["", "'s", " x", "ั", ".b"])
    return s


def fuzz_lines(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    return [random_line(rng) for _ in range(n)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=["tables", "fuzz", "fixture", "corpora", "import-lucene-ab"])
    p.add_argument("names", nargs="*", help="corpora: BEIR datasets; import: one run file")
    p.add_argument("--jar", type=Path)
    p.add_argument("--label", help="corpora/import: the arm, e.g. before or after")
    p.add_argument("--source", help="import: where the run file came from")
    p.add_argument("--out", type=Path, default=CORPORA)
    p.add_argument("--classes", type=Path, help="compiled LuceneTokens (default: a temp dir)")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--show", type=int, default=40)
    args = p.parse_args(argv)
    if args.what == "import-lucene-ab":
        import_lucene_ab(Path(args.names[0]), args.label, args.source, args.out)
        return
    if args.jar is None:
        p.error("--jar is required")
    with tempfile.TemporaryDirectory() as tmp:
        classes = args.classes or compile_tool(args.jar, Path(tmp))
        if args.what == "corpora":
            if not args.label or not args.names:
                p.error("corpora needs --label and dataset names")
            corpora(args.jar, classes, args.label, args.names, args.out)
            return
        if args.what == "tables":
            tables = sweep(args.jar, classes)
            TABLES.write_text(render(tables, args.jar))
            print({k: len(v) for k, v in tables.items()}, "ranges ->", TABLES)
            return
        lines = fuzz_lines(args.seed, args.n)
        lucene = lucene_tokens(args.jar, classes, lines)
        if args.what == "fixture":
            with FIXTURE.open("w", encoding="utf-8") as f:
                for line, toks in zip(lines, lucene, strict=True):
                    f.write(json.dumps({"text": line, "lucene": toks}, ensure_ascii=False) + "\n")
            print(len(lines), "lines ->", FIXTURE)
            return
        from search_engine import analyze

        bad = [
            (line, toks, analyze(line))
            for line, toks in zip(lines, lucene, strict=True)
            if analyze(line) != toks
        ]
        print(f"{len(bad)} of {len(lines)} lines differ")
        for line, lt, ot in bad[: args.show]:
            print(repr(line)[:90], lt[:6], ot[:6])


if __name__ == "__main__":
    main()
