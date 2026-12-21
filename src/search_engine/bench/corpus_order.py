"""How much a BEIR corpus's file order already groups passages of one article.

Counts adjacent pairs in ``corpus.jsonl`` order whose two passages carry the
same title. ``bp_ab``'s outcome records it for HotpotQA and NQ
(``results/bp_ab_outcome.json``, ``corpus_order``), since an order that already
groups an article's passages leaves graph bisection less to gain.

    uv run python -m search_engine.bench.corpus_order hotpotqa nq
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from search_engine.beir import DATA_DIR, dataset_dir


def adjacent_same_title(corpus: Path) -> dict[str, int]:
    """Passages in the file and adjacent pairs sharing a title."""
    n = same = 0
    prev: str | None = None
    with corpus.open() as fh:
        for line in fh:
            title = json.loads(line).get("title", "")
            if n and title == prev:
                same += 1
            prev, n = title, n + 1
    return {"passages": n, "adjacent_same_title": same}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--root", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    out = {
        d: adjacent_same_title(dataset_dir(d, args.root) / "corpus.jsonl") for d in args.datasets
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
