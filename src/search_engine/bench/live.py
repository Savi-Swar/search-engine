"""Freshness and cost of the live (segmented) index.

    uv run python -m search_engine.bench.live --base 100000 --batch 1000 --batches 20

Builds a base segment from the first ``--base`` arXiv CS abstracts, then adds
``--batches`` batches of ``--batch`` further abstracts, refreshing after each.
Reports: refresh time per batch (the time from the last add to visibility),
search latency (p50 / p99 over ``--queries`` title queries, k = 10) with 1
segment, after every 5 batches and at the end, the merge time, and search
latency after the merge. Single thread. The roadmap target is "index updates
visible within 60 s"; here the update is visible as soon as the refresh returns.
"""

from __future__ import annotations

import argparse
import random
import shutil
import tempfile
import time
from pathlib import Path

from search_engine.bench.answer_eval import load_corpus
from search_engine.bench.util import machine, percentiles, save
from search_engine.live import LiveIndex


def search_latency(li: LiveIndex, queries: list[str]) -> dict:
    lat = []
    for q in queries:
        t = time.perf_counter()
        li.search(q, 10)
        lat.append((time.perf_counter() - t) * 1e3)
    return percentiles(lat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    need = args.base + args.batch * args.batches
    titles, texts = load_corpus(need)
    ids = list(texts)
    if len(ids) < need:
        raise SystemExit(f"only {len(ids)} abstracts available, need {need}")
    queries = [titles[i] for i in rng.sample(ids[: args.base], args.queries)]

    tmp = Path(tempfile.mkdtemp(prefix="live-bench-"))
    try:
        li = LiveIndex.open(tmp)
        t0 = time.perf_counter()
        for i in ids[: args.base]:
            li.add(i, f"{titles[i]} {texts[i]}")
        base_refresh_s = li.refresh()
        base_total_s = time.perf_counter() - t0
        latency = {"1_segment": search_latency(li, queries)}

        refresh_s = []
        for bi in range(args.batches):
            lo = args.base + bi * args.batch
            for i in ids[lo : lo + args.batch]:
                li.add(i, f"{titles[i]} {texts[i]}")
            refresh_s.append(li.refresh())
            # the newest document is visible right after refresh
            newest = ids[lo + args.batch - 1]
            assert any(d == newest for d, _ in li.search(titles[newest], 10)), newest
            if (bi + 1) % 5 == 0:
                latency[f"{len(li.segments)}_segments"] = search_latency(li, queries)
        merge_s = li.merge()
        latency["after_merge"] = search_latency(li, queries)
        num_docs = li.num_docs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "machine": machine(),
        "corpus": f"arXiv cs.* abstracts: {args.base:,} base + {args.batches} x {args.batch:,}",
        "base_segment_build_s": base_refresh_s,
        "base_add_plus_build_s": base_total_s,
        "batch_refresh_s": percentiles(refresh_s),
        "batch_refresh_s_all": refresh_s,
        "merge_s": merge_s,
        "num_docs_final": num_docs,
        "search_latency_ms_k10": latency,
        "queries": len(queries),
    }
    path = save("live_index", payload)
    print(f"base segment: {args.base:,} docs built in {base_refresh_s:.2f}s")
    r = payload["batch_refresh_s"]
    print(
        f"refresh of a {args.batch:,}-doc batch: p50 {r['p50']:.3f}s, p99 {r['p99']:.3f}s, "
        f"max {max(refresh_s):.3f}s  (update visible when refresh returns)"
    )
    for k, v in latency.items():
        print(f"search k=10, {k}: p50 {v['p50']:.3f} ms, p99 {v['p99']:.3f} ms")
    print(f"merge of {num_docs:,} docs: {merge_s:.2f}s")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
