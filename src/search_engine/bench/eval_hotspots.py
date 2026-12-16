"""Where the time goes inside one BM25 evaluator, by source line, on one BEIR dataset.

    sudo -n true && CARGO_PROFILE_RELEASE_DEBUG=line-tables-only uv sync
    uv run python -m search_engine.bench.eval_hotspots dbpedia-entity \\
        --perf "$(command -v perf)" --arms maxscore block_maxscore --out "$OUT/hotspots"

Builds the index, then for each arm runs ``profile_batch`` over the judged test
queries in a loop on one thread while ``perf record`` samples this process
(on-CPU only) and, separately, ``perf stat`` counts cycles, instructions and
cache misses (where the machine exposes them). Writes per arm: the report by
symbol, the report by source line (needs the extension built with line
tables, which do not change the generated code), the raw ``perf stat`` text,
and a JSON summary with the query rate and work counters. A diagnostic: it
picks where to look; the numbers it prints are not results.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.evaluator_ab import set_arm
from search_engine.bench.util import machine


def busy(ix: InvertedIndex, texts: list[str], k: int, until: subprocess.Popen | float) -> dict:
    """Run queries until the process ends (or the deadline passes): queries
    run, seconds, and the work counters summed."""
    n, t0, work = 0, time.monotonic(), {}
    i = 0
    while (
        (until.poll() is None) if isinstance(until, subprocess.Popen) else time.monotonic() < until
    ):
        batch = [texts[(i + j) % len(texts)] for j in range(50)]
        i = (i + 50) % len(texts)
        for _, _, w in ix.profile_batch(batch, k=k):
            for c, v in w.items():
                work[c] = work.get(c, 0) + v
        n += len(batch)
    return {"queries": n, "seconds": time.monotonic() - t0, "work": work}


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"dataset": args.dataset, "machine": machine(), "k": args.k, "arms": {}}
    d = download(args.dataset)
    queries, _ = judged_queries(d, split_for(args.dataset))
    qids = sorted(queries)
    random.Random(args.seed).shuffle(qids)
    texts = [queries[q] for q in qids[: args.max_queries]]
    ix = InvertedIndex(k1=0.9, b=0.4)
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
    ix.build()
    if args.packed:
        ix.pack()
    summary["docs"] = ix.num_docs
    summary["is_packed"] = ix.is_packed
    pid = str(os.getpid())
    sudo = ["sudo", "-n"] if args.perf_sudo else []
    for arm in args.arms:
        set_arm(ix, arm)
        tag = arm.replace("+", "_")
        busy(ix, texts, args.k, time.monotonic() + 2)  # warm
        row: dict = {}
        if args.perf:
            # perf writes its data as root; kept out of ``out``, which a runner
            # uploads and cannot read root's files from
            data = Path(tempfile.mkdtemp(prefix="hotspots-")) / "perf.data"
            rec = subprocess.Popen(
                [*sudo, args.perf, "record", "-F", str(args.rate), "-p", pid, "-o", str(data),
                 "--", "sleep", str(args.seconds)]
            )  # fmt: skip
            row["sampled"] = busy(ix, texts, args.k, rec)
            for sort, name in (("sym", "by_symbol"), ("srcline", "by_line")):
                rep = subprocess.run(
                    [*sudo, args.perf, "report", "-i", str(data), "--stdio", "--no-children",
                     "--sort", sort, "--percent-limit", "0.3"],
                    capture_output=True, text=True,
                )  # fmt: skip
                with gzip.open(out / f"{tag}_{name}.txt.gz", "wt") as f:
                    f.write(rep.stdout + rep.stderr)
                print(f"--- {arm} {name}\n" + "\n".join(rep.stdout.splitlines()[:60]), flush=True)
            stat = subprocess.Popen(
                [*sudo, args.perf, "stat", "-e", args.events, "-p", pid, "--", "sleep",
                 str(args.seconds)],
                stderr=subprocess.PIPE, text=True,
            )  # fmt: skip
            row["counted"] = busy(ix, texts, args.k, stat)
            text = stat.communicate()[1]
            (out / f"{tag}_stat.txt").write_text(text)
            print(f"--- {arm} perf stat\n{text}", flush=True)
        else:
            row["timed"] = busy(ix, texts, args.k, time.monotonic() + args.seconds)
        summary["arms"][arm] = row
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        r = row.get("sampled") or row["timed"]
        print(
            f"{arm}: {r['queries'] / r['seconds']:.0f} queries/s, "
            f"steps/query {r['work'].get('steps', 0) / max(r['queries'], 1):,.0f}",
            flush=True,
        )
    set_arm(ix, "maxscore")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--arms", nargs="+", default=["maxscore", "block_maxscore"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--rate", type=int, default=1999)
    ap.add_argument("--perf")
    ap.add_argument("--perf-sudo", action="store_true")
    ap.add_argument(
        "--events",
        default="task-clock,cycles,instructions,cache-references,cache-misses,"
        "L1-dcache-load-misses,LLC-load-misses",
    )
    ap.add_argument("--packed", action="store_true", help="the packed format (version 3)")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
