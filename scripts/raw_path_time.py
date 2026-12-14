"""Time one saved index with whatever build of search_engine this interpreter has.

    python scripts/raw_path_time.py time INDEX DATASET_DIR --label base --sha SHA --out a.json
    python scripts/raw_path_time.py summary a.json b.json ... --out raw_path_check.json

``time`` loads the index, runs every judged query once to warm up, then
``--rounds`` rounds of every query at ``--k`` with plain MaxScore, one thread,
timed inside Rust (``profile_batch``). It reads the dataset itself and uses
nothing of the package but ``InvertedIndex.load`` and ``profile_batch``, so
the same file runs under an older checkout's virtualenv: that is how
``scripts/raw-path-check.sh`` compares the build on main with the build at
HEAD on the same version-2 file, process after process on one machine.

``summary`` takes the ``time`` files in the order they ran, pairs them two by
two (each pair must hold one ``base`` and one ``new`` run) and gives the new
build's time over the base build's per pair, by which of the two ran first.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def judged_queries(dataset: Path, split: str) -> list[tuple[str, str]]:
    """``(query id, text)`` of the queries with a judgement in ``split``, by id."""
    with (dataset / "qrels" / f"{split}.tsv").open() as f:
        judged = {row["query-id"] for row in csv.DictReader(f, delimiter="\t")}
    out = []
    with (dataset / "queries.jsonl").open() as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in judged:
                out.append((q["_id"], q["text"]))
    return sorted(out)


def time_index(index: Path, dataset: Path, split: str, k: int, rounds: int) -> dict[str, Any]:
    import search_engine
    from search_engine import InvertedIndex

    t0 = time.perf_counter()
    ix = InvertedIndex.load(str(index))
    load_s = time.perf_counter() - t0
    texts = [t for _, t in judged_queries(dataset, split)]
    warm = ix.profile_batch(texts, k=k)
    top = hashlib.sha256(json.dumps([w[0] for w in warm]).encode()).hexdigest()
    ms = []
    for _ in range(rounds):
        ns = sum(t for _, t, _ in ix.profile_batch(texts, k=k))
        ms.append(ns / 1e6 / max(len(texts), 1))
    return {
        "package": str(Path(search_engine.__file__).parent),
        "index": index.name,
        "index_bytes": index.stat().st_size,
        "split": split,
        "k": k,
        "queries": len(texts),
        "load_s": load_s,
        "top_k_sha256": top,
        "ms_per_query_by_round": ms,
        "ms_median": statistics.median(ms),
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """``runs`` in the order they ran. Pairs are runs 1-2, 3-4, ...; a pair's
    ratio is the new build's median ms over the base build's."""
    if len(runs) % 2:
        raise ValueError("an odd number of runs cannot be paired")
    pairs = []
    for a, b in zip(runs[0::2], runs[1::2], strict=True):
        if {a["label"], b["label"]} != {"base", "new"}:
            raise ValueError(
                f"a pair needs one base and one new run, got {a['label']}, {b['label']}"
            )
        base, new = (a, b) if a["label"] == "base" else (b, a)
        pairs.append(
            {
                "first": a["label"],
                "base_ms": base["ms_median"],
                "new_ms": new["ms_median"],
                "ratio": new["ms_median"] / base["ms_median"],
            }
        )
    ratios = [p["ratio"] for p in pairs]
    by_first = {
        lab: statistics.median([p["ratio"] for p in pairs if p["first"] == lab])
        for lab in ("base", "new")
        if any(p["first"] == lab for p in pairs)
    }
    shas = {lab: sorted({r["sha"] for r in runs if r["label"] == lab}) for lab in ("base", "new")}
    return {
        "order": [r["label"] for r in runs],
        "sha": shas,
        "queries": sorted({r["queries"] for r in runs}),
        "k": sorted({r["k"] for r in runs}),
        "pairs": pairs,
        "ratio_median": statistics.median(ratios) if ratios else None,
        "ratio_min": min(ratios, default=None),
        "ratio_max": max(ratios, default=None),
        "ratio_by_first": by_first,
        # both builds must return the same top-k for every query
        "same_top_k": len({r["top_k_sha256"] for r in runs}) == 1,
        "runs": runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("time")
    t.add_argument("index", type=Path)
    t.add_argument("dataset", type=Path)
    t.add_argument("--split", default="test")
    t.add_argument("--k", type=int, default=10)
    t.add_argument("--rounds", type=int, default=3)
    t.add_argument("--label", required=True, choices=["base", "new"])
    t.add_argument("--sha", required=True)
    t.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+", type=Path)
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "time":
        out = {"label": args.label, "sha": args.sha}
        out.update(time_index(args.index, args.dataset, args.split, args.k, args.rounds))
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{args.label} {args.sha[:7]}: {out['ms_median']:.3f} ms a query", flush=True)
        return
    out = summarize([json.loads(p.read_text()) for p in args.files])
    try:
        from search_engine.bench.util import machine

        out = {"machine": machine(), **out}
    except Exception as e:  # the summary must be written whatever the machine probe does
        out = {"machine_error": repr(e), **out}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"new over base: median {out['ratio_median']:.4f}, by first {out['ratio_by_first']}, "
        f"same top-k {out['same_top_k']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
