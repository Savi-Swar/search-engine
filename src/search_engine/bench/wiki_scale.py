"""One index over the 21M DPR Wikipedia passages, built in bounded memory.

Downloads ``psgs_w100.tsv.gz`` (4.7 GB) and the Natural Questions test
questions, builds the index in parts and merges them (``search_engine.parts``),
then scores retrieval the way DPR and Pyserini do: the share of questions
with an answer string in one of the first 20 and first 100 passages. The JSON
is saved after every phase and copied to ``SE_KEEP_DIR`` or ``OUT``.

    uv run python -m search_engine.bench.wiki_scale --out wiki_scale
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex, dpr
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import (
    build_in_parts_and_save,
    disk,
    memory,
    phase,
    query_time,
)
from search_engine.bench.util import machine

KS = (1, 5, 20, 100)


def first_answer_ranks(
    hits: list[list[str]], answers: list[list[str]], texts: dict[str, str]
) -> list[int]:
    """For each question the rank (from 1) of its first hit whose text holds
    one of its answers, or 0 when none does. ``hits[q]`` are passage ids in
    rank order; a hit whose text is missing is an error, not a miss. A
    passage's tokens are not kept: at 100 hits for each of 3,610 questions a
    cache would hold a few gigabytes of small strings for hits that rarely
    repeat."""
    out = []
    for ids, answer in zip(hits, answers, strict=True):
        wanted = [dpr.tokens(a) for a in answer]
        rank = 0
        for r, pid in enumerate(ids, 1):
            if dpr.has_answer(wanted, dpr.tokens(texts[pid])):
                rank = r
                break
        out.append(rank)
    return out


def accuracy(ranks: list[int], ks: tuple[int, ...] = KS) -> dict[str, float]:
    """Top-k accuracy from first-answer ranks: the share with a rank in 1..k."""
    n = len(ranks)
    return {f"top{k}": sum(0 < r <= k for r in ranks) / n if n else 0.0 for k in ks}


def texts_of(path: Path, wanted: set[str], limit: int = 0) -> dict[str, str]:
    """The body text of each wanted passage, from one more pass over the file."""
    out: dict[str, str] = {}
    for pid, _title, text in dpr.iter_passages(path, limit):
        if pid in wanted:
            out[pid] = text
            if len(out) == len(wanted):
                break
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    index_dir = args.index_dir or args.data_root.parent / "indexes"
    watched = [p for p in (Path("/"), Path("/mnt"), Path.cwd()) if p.exists()]
    watched += [args.data_root, index_dir]
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": "wiki_scale",
        "limit": args.limit or None,
        "part_docs": args.part_docs,
        "bm25": {"k1": args.k1, "b": args.b},
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        "disk": {"start": disk(watched)},
        "memory": {"start": memory()},
        "phases": {},
    }
    keep(args.out, payload)

    # --- the corpus and the questions ---
    t0 = time.perf_counter()
    gz = args.passages or dpr.fetch(dpr.PASSAGES_URL, args.data_root / "psgs_w100.tsv.gz")
    qa = args.questions or dpr.fetch(dpr.QUESTIONS_URL, args.data_root / "nq-test.qa.csv")
    payload["corpus"] = {
        "passages_file": gz.name,
        "passages_gz_bytes": gz.stat().st_size,
        "questions_file": qa.name,
        "download_s": time.perf_counter() - t0,
    }
    payload["disk"]["after_download"] = disk(watched)
    payload["phase"] = "corpus"
    keep(args.out, payload)

    # --- build in parts, merge ---
    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / f"{args.out}.idx"

    def source() -> Any:
        for pid, title, text in dpr.iter_passages(gz, args.limit):
            yield pid, dpr.indexed_text(title, text)

    build_in_parts_and_save(args, source, path, payload, watched)

    # --- load (memory-mapped) and search ---
    gc.collect()
    ix, payload["phases"]["load"] = phase(lambda: InvertedIndex.load(str(path), args.k1, args.b))
    payload["loaded"] = {"is_mapped": ix.is_mapped, "is_packed": ix.is_packed}
    payload["loaded"]["heap_bytes"] = ix.heap_bytes
    questions = dpr.load_questions(qa)
    if args.max_questions:
        questions = questions[: args.max_questions]
    depth = max(KS)
    found, payload["phases"]["search"] = phase(
        lambda: ix.search_batch([q for q, _ in questions], k=depth)
    )
    hits = [[pid for pid, _score in h] for h in found]
    payload["memory"]["after_search"] = memory()
    payload["phase"] = "search"
    keep(args.out, payload)

    # --- the hit passages' text, then DPR's answer match ---
    wanted = {pid for h in hits for pid in h}
    texts, payload["phases"]["texts"] = phase(lambda: texts_of(gz, wanted, args.limit))
    if len(texts) != len(wanted):
        raise SystemExit(f"{len(wanted) - len(texts)} hit passages are not in {gz.name}")
    ranks, payload["phases"]["match"] = phase(
        lambda: first_answer_ranks(hits, [a for _, a in questions], texts)
    )
    payload["retrieval"] = {
        "questions": len(questions),
        "depth": depth,
        "hit_passages": len(wanted),
        "questions_with_fewer_hits": sum(len(h) < depth for h in hits),
        **accuracy(ranks),
    }
    payload["phase"] = "retrieval"
    raw = {"first_answer_rank": ranks, "top_hit": [h[0] if h else None for h in hits]}
    keep(args.out, payload, raw)

    # --- one-thread query time on the first questions ---
    sample = [q for q, _ in questions[: args.time_queries]]
    payload["query_time"] = {f"k{k}": query_time(ix, sample, k, args.rounds) for k in args.time_k}
    payload["memory"]["end"] = memory()
    if args.drop_index:
        path.unlink()
    if args.drop_corpus and not args.passages:
        gz.unlink()
    payload["disk"]["end"] = disk(watched)
    payload["phase"] = "done"
    keep(args.out, payload, raw)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="results/<out>.json")
    ap.add_argument("--data-root", type=Path, default=dpr.DATA_DIR)
    ap.add_argument("--index-dir", type=Path, default=None, help="default: <data-root>/../indexes")
    ap.add_argument("--passages", type=Path, default=None, help="a local psgs_w100-format .tsv.gz")
    ap.add_argument("--questions", type=Path, default=None, help="a local *.qa.csv")
    ap.add_argument("--limit", type=int, default=0, help="index only the first N passages")
    ap.add_argument("--part-docs", type=int, default=500_000)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--time-queries", type=int, default=1000)
    ap.add_argument("--time-k", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--drop-index", action="store_true")
    ap.add_argument("--drop-corpus", action="store_true", help="delete the downloaded passages")
    args = ap.parse_args()
    out = run(args)
    b, ix, r = out["build_summary"], out["index"], out["retrieval"]
    print(
        f"{ix['docs']} passages, {ix['postings']} postings, file {ix['file_bytes']} bytes; "
        f"{b['parts']} parts, build {b['add_build_save_s']:.1f} s, "
        f"peak {b['peak_rss_bytes'] / 2**30:.2f} GiB; "
        f"top-20 {r['top20']:.4f}, top-100 {r['top100']:.4f} over {r['questions']} questions"
    )


if __name__ == "__main__":
    main()
