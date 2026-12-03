"""Build the serving artefacts for the arXiv CS demo.

    uv run python -m search_engine.bench.build_demo --n 2000000 --out data/demo

Writes into ``--out``: ``docs.jsonl`` (``{"_id", "title", "text"}`` for
snippets), ``bm25.idx`` (lexical index over ``title + " " + abstract``),
``speller.bin`` (vocabulary of the same text) and ``autocomplete.bin`` (titles,
weight 1). The dense index is built separately from the embeddings
(``bench/embed.py`` then ``Hnsw.save``) because it needs the GPU. Then:

    SE_LEXICAL_INDEX=data/demo/bm25.idx SE_DOCS=data/demo/docs.jsonl \\
    SE_SPELLER=data/demo/speller.bin SE_AUTOCOMPLETE=data/demo/autocomplete.bin \\
    uv run uvicorn search_engine.serve:app --port 8000

Single-threaded; records build times and sizes in ``results/demo_build.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from search_engine import Autocomplete, InvertedIndex, Speller
from search_engine.bench.answer_eval import load_corpus
from search_engine.bench.util import machine, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--out", type=Path, default=Path("data/demo"))
    ap.add_argument("--fill-other", action="store_true", help="top up with non-cs.* abstracts")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.fill_other:
        from search_engine.bench.embed import load_cs_abstracts

        ids, raw = load_cs_abstracts(args.n, fill_other=True)
        titles = {i: t.partition(". ")[0] for i, t in zip(ids, raw, strict=True)}
        texts = {i: t.partition(". ")[2] or t for i, t in zip(ids, raw, strict=True)}
    else:
        titles, texts = load_corpus(args.n)
    load_s = time.perf_counter() - t0
    n = len(texts)

    t0 = time.perf_counter()
    ix = InvertedIndex()
    sp = Speller(max_distance=2, min_count=2)
    ac = Autocomplete(precomputed_k=10)
    with (args.out / "docs.jsonl").open("w") as f:
        for i, text in texts.items():
            full = f"{titles[i]} {text}"
            ix.add(i, full)
            sp.add_text(full)
            ac.add(titles[i], 1)
            f.write(json.dumps({"_id": i, "title": titles[i], "text": text}) + "\n")
    add_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ix.build()
    ix.save(str(args.out / "bm25.idx"))
    bm25_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    sp.build()
    sp.save(str(args.out / "speller.bin"))
    speller_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ac.build()
    ac.save(str(args.out / "autocomplete.bin"))
    ac_s = time.perf_counter() - t0

    sizes = {p.name: p.stat().st_size for p in args.out.iterdir()}
    payload = {
        "machine": machine(),
        "docs": n,
        "load_s": load_s,
        "add_s": add_s,
        "bm25_build_save_s": bm25_s,
        "speller_build_save_s": speller_s,
        "autocomplete_build_save_s": ac_s,
        "num_terms": ix.num_terms,
        "speller_vocabulary": len(sp),
        "autocomplete_entries": len(ac),
        "file_bytes": sizes,
    }
    path = save("demo_build", payload)
    print(
        f"{n:,} docs: load {load_s:.0f}s, add {add_s:.0f}s, bm25 {bm25_s:.0f}s, "
        f"speller {speller_s:.0f}s, autocomplete {ac_s:.0f}s"
    )
    for k, v in sorted(sizes.items()):
        print(f"  {k}: {v / 1e6:,.0f} MB")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
