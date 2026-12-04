"""Block-max WAND against exhaustive BM25 on a BEIR dataset: same top-k, exactly.

    uv run python -m search_engine.bench.wand_equality scifact --out wand_equality_scifact

Builds the index over ``title + " " + text`` (as ``beir_bm25``), runs every test
query through both evaluators at k = 10 and k = 100, with exact document
lengths and with Lucene's quantised norms, and compares the hit lists: same
documents in the same order with bit-identical scores. Any difference is a bug,
so the file lists the first ones it finds.

Also records each evaluator's batch time in the same process, as a relative
comparison only: on a shared CI runner these are not headline latencies.
``--evaluator maxscore`` checks MaxScore the same way instead (output
``maxscore_equality_<dataset>``).

Built to run as a GitHub Actions matrix (``.github/workflows/beir-sweep.yml``),
one dataset per job.
"""

from __future__ import annotations

import argparse
import time

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import machine, save


def compare(a: list, b: list) -> bool:
    return len(a) == len(b) and all(
        x[0] == y[0] and float(x[1]).hex() == float(y[1]).hex() for x, y in zip(a, b, strict=True)
    )


def run(name: str, evaluator: str = "block_max") -> dict:
    info = machine()
    d = download(name)
    queries, _ = judged_queries(d, split_for(name))
    t0 = time.perf_counter()
    ix = InvertedIndex(k1=0.9, b=0.4)
    docs = 0
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
        docs += 1
    ix.build()
    build_s = time.perf_counter() - t0
    texts = [queries[q] for q in queries]
    qids = list(queries)
    configs = []
    # The reference is exhaustive scoring: both evaluator flags off (MaxScore is
    # the index default).
    ix.maxscore = ix.block_max = False
    for norms in (False, True):
        ix.lucene_norms = norms
        for k in (10, 100):
            row: dict = {"lucene_norms": norms, "k": k}
            hits = {}
            for bm in (False, True):
                setattr(ix, evaluator, bm)
                t = time.perf_counter()
                hits[bm] = ix.search_batch(texts, k=k)
                row[f"{evaluator}_s" if bm else "exhaustive_s"] = time.perf_counter() - t
            bad = [i for i in range(len(texts)) if not compare(hits[False][i], hits[True][i])]
            row["queries"] = len(texts)
            row["mismatches"] = len(bad)
            row["speedup"] = (
                row["exhaustive_s"] / row[f"{evaluator}_s"] if row[f"{evaluator}_s"] else None
            )
            row["first_mismatches"] = [
                {
                    "qid": qids[i],
                    "exhaustive": [list(h) for h in hits[False][i][:5]],
                    evaluator: [list(h) for h in hits[True][i][:5]],
                }
                for i in bad[:5]
            ]
            configs.append(row)
            print(
                f"{name} norms={norms} k={k}: {row['mismatches']} mismatches of {len(texts)}, "
                f"speedup {row['speedup']:.2f}x",
                flush=True,
            )
    ix.block_max, ix.maxscore = False, True  # back to the defaults
    ix.lucene_norms = False
    return {
        "dataset": name,
        "evaluator": evaluator,
        "machine": info,
        "docs": docs,
        "build_s": build_s,
        "configs": configs,
        "all_equal": all(c["mismatches"] == 0 for c in configs),
        "timing_note": "same-process relative timing on a shared runner; not a headline latency",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--evaluator", choices=("block_max", "maxscore"), default="block_max")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    payload = run(args.dataset, args.evaluator)
    prefix = "wand_equality" if args.evaluator == "block_max" else "maxscore_equality"
    print(f"wrote {save(args.out or f'{prefix}_{args.dataset}', payload)}")
    if not payload["all_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
