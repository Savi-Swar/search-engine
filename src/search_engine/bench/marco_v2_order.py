"""How much MS MARCO v2's passage file order already groups a document's passages.

Reads the passage tar member by member in file and line order (as
``marco_v2_scale`` does), and over the first ``--limit`` passages counts
adjacent pairs whose two passages come from the same source document
(``docid``), the runs of one document, and the distinct documents. Only
counts leave the run: no passage text, id or index is written (MS MARCO v2's
non-commercial research terms). ``corpus_order`` is the BEIR counterpart; NQ's
order groups 96% of adjacent pairs, and graph bisection lost there
(``results/bp_ab_outcome.json``).

    uv run python -m search_engine.bench.marco_v2_order --limit 50000000
"""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from search_engine.bench.evaluator_ab import keep
from search_engine.bench.marco_v2_scale import TAR_URL, fetch_member, members
from search_engine.bench.util import machine


def docids(lines: Iterable[str]) -> Iterator[str | None]:
    for line in lines:
        yield json.loads(line).get("docid")


def adjacency(ids: Iterable[str | None], limit: int = 0) -> dict[str, int]:
    """Counts over the first ``limit`` ids (0: all): passages, adjacent pairs
    from one document, runs of one document, distinct documents, and how many
    passages named no document (each its own run, never paired)."""
    n = same = runs = missing = 0
    seen: set[str] = set()
    prev: str | None = None
    for d in ids:
        if limit and n >= limit:
            break
        n += 1
        if d is None:
            missing += 1
            runs += 1
        else:
            seen.add(d)
            if d == prev:
                same += 1
            else:
                runs += 1
        prev = d
    return {
        "passages": n,
        "adjacent_same_doc": same,
        "runs": runs,
        "documents": len(seen),
        "no_docid": missing,
    }


def stream(src: str | Path, tmp: Path, counts: dict[str, int]) -> Iterator[str | None]:
    """docids of every passage in file and line order; each member is fetched,
    read and deleted before the next."""
    for m in members(src):
        if not m["name"].endswith(".gz"):
            continue
        path = fetch_member(src, m, tmp / m["name"])
        counts[m["name"]] = 0
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for d in docids(f):
                    counts[m["name"]] += 1
                    yield d
        finally:
            path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=50_000_000, help="first N passages (0: all)")
    ap.add_argument("--tar", type=Path, default=None, help="a local tar instead of the URL")
    ap.add_argument("--out", default="marco_v2_order")
    args = ap.parse_args()
    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        c = adjacency(stream(args.tar or TAR_URL, Path(tmp), counts), args.limit)
    out: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": machine(),
        "limit": args.limit,
        "files_read": counts,
        **c,
        "adjacent_same_doc_share": c["adjacent_same_doc"] / max(1, c["passages"] - 1),
        "passages_per_document": c["passages"] / max(1, c["documents"]),
        "seconds": time.perf_counter() - t0,
        "note": "counts only; no passage text, id or index leaves the run",
    }
    keep(args.out, out)  # results/<out>.json, copied to $OUT on a runner
    print(
        json.dumps({k: v for k, v in out.items() if k not in ("machine", "files_read")}, indent=1)
    )


if __name__ == "__main__":
    main()
