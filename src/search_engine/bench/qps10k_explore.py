"""Single-runner explorations for the 10k QPS plan (DESIGN.md section 9).

    uv run python -m search_engine.bench.qps10k_explore sizes   # exact levers
    uv run python -m search_engine.bench.qps10k_explore prune   # approximate

Exploration, not a scored run: no prediction is frozen for either mode, and
the README claims nothing from them. Both build shard 0 of the four-way 50M
split (MS MARCO v2's first 12.5M passages in file order, as
``bench/shard_hosts.py`` builds a shard runner's range) on one runner and
time every dev and dev2 query in process on one thread with the baseline
evaluator (``maxscore+nt+pf8``), scored with the shard's own statistics (a
sharded deployment scores with the summed ones; the steps differ a little).
MS MARCO's terms: no passage text, query text or index leaves the run; the
JSON holds query ids, counts and timings only.

- ``sizes``: what a query costs per shard as the shard shrinks, and the most
  any exact threshold-start lever could save. Merges prefixes of the parts
  into indexes of 12.5M, 6M and 3M passages and times each (two passes), then
  on 12.5M a pass that starts every query at its own k-th score (the oracle
  floor: no exact floor, from another shard, a cache or a first round, can
  start higher), and every query on all threads at once (``search_batch``),
  the shard's in-process capacity per runner. Also counts repeated queries in
  dev and dev2 (the hit rate a result cache would get on this query set).
- ``prune``: query-term pruning, which changes results. Arms drop the query
  terms whose document frequency is over a share of the shard (``df10``,
  ``df03``) or keep the three rarest (``top3``); each is timed in passes
  ordered base, arms, arms reversed, base, and scored against the base's top
  10 (overlap) and on the judged queries with a judged passage in the shard
  (MRR@10).
"""

from __future__ import annotations

import argparse
import gc
import shutil
import statistics
import struct
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex, analyze
from search_engine.bench import shard50m
from search_engine.bench.evaluator_ab import set_arm
from search_engine.bench.index_scale import file_sha256, phase
from search_engine.bench.marco_v2_scale import BASE, SETS, TAR_URL, load_qrels, members
from search_engine.bench.shard_hosts import all_queries, cpu_facts, save_json, sub_bounds
from search_engine.bench.util import RESULTS_DIR, machine

BASE_ARM = "maxscore+nt+pf8"
RULES = ("df10", "df03", "top3")


# ------------------------------------------------------------ pure helpers


def kept_terms(rule: str, terms: list[tuple[str, int]], n_docs: int) -> set[str]:
    """The distinct terms a pruning rule keeps. ``terms`` is (term, df) per
    distinct analyzed term. ``dfNN`` drops terms in more than NN% of the
    documents, ``topM`` keeps the M rarest (ties by term); a rule never drops
    every term (it keeps the rarest), and terms absent from the index stay."""
    if not terms:
        return set()
    if rule == "base":
        return {t for t, _ in terms}
    rarest = sorted(terms, key=lambda x: (x[1], x[0]))
    if rule.startswith("df"):
        cut = int(rule[2:]) / 100 * n_docs
        kept = {t for t, df in terms if df <= cut}
        return kept or {rarest[0][0]}
    if rule.startswith("top"):
        return {t for t, _ in rarest[: int(rule[3:])]}
    raise ValueError(f"unknown rule {rule!r}")


def reduce_query(
    text: str, kept: set[str], tokens: Callable[[str], list[str]] = analyze
) -> str | None:
    """``text`` with the whitespace-separated words whose terms were all
    dropped taken out, so that the analyzer makes exactly the kept terms
    (with their counts). None when the words cannot be cut that way: the
    words' terms in order are not the whole text's, or a word mixes a kept
    and a dropped term."""
    words = text.split()
    per = [tokens(w) for w in words]
    if [t for ts in per for t in ts] != tokens(text):
        return None
    out = []
    for w, ts in zip(words, per, strict=True):
        if not ts:
            continue
        inside = [t in kept for t in ts]
        if all(inside):
            out.append(w)
        elif any(inside):
            return None
    return " ".join(out)


def overlap(a: list[int], b: list[int]) -> float:
    """Shared documents of two top-k lists over the longer list's length."""
    n = max(len(a), len(b))
    return len(set(a) & set(b)) / n if n else 1.0


def rr_at(hits: list[str], rel: set[str], k: int = 10) -> float:
    """Reciprocal rank of the first judged passage in the top ``k``."""
    return next((1.0 / r for r, p in enumerate(hits[:k], 1) if p in rel), 0.0)


def repeats(texts: list[str], tokens: Callable[[str], list[str]] = analyze) -> dict[str, Any]:
    """How often a query repeats: as written, after case and spaces, and as
    the same multiset of analyzed terms (what a result cache could key on)."""
    n = len(texts)
    forms = {
        "exact": texts,
        "normalized": [" ".join(t.lower().split()) for t in texts],
        "terms": [tuple(sorted(tokens(t))) for t in texts],
    }
    out: dict[str, Any] = {"queries": n}
    for name, keys in forms.items():
        distinct = len(set(keys))
        out[name] = {"distinct": distinct, "hit_rate_upper_bound": (n - distinct) / n if n else 0}
    return out


def pass_stats(rows: list[tuple], ms: list[float]) -> dict[str, Any]:
    steps = [r[2]["steps"] for r in rows]
    cpu = [r[2].get("cpu_ns", 0) / 1e6 for r in rows]
    return {
        "queries": len(ms),
        "total_ms": sum(ms),
        "mean_ms": sum(ms) / len(ms) if ms else 0.0,
        "p50_ms": shard50m.pct(ms, 50),
        "p99_ms": shard50m.pct(ms, 99),
        "cpu_total_ms": sum(cpu),
        "steps_mean": sum(steps) / len(steps) if steps else 0.0,
    }


def slowest(base_ms: list[float], share: float = 0.01) -> list[int]:
    """Indexes of the slowest ``share`` of queries under the base."""
    n = max(1, round(len(base_ms) * share))
    return sorted(range(len(base_ms)), key=lambda i: -base_ms[i])[:n]


def kth_floor(top: list[tuple[int, int]], k: int) -> float:
    """The k-th score of a profiled top-k, or minus infinity with fewer."""
    if len(top) < k:
        return float("-inf")
    return min(struct.unpack("<f", struct.pack("<I", bits))[0] for _d, bits in top)


# ------------------------------------------------------------ the run


def build_parts(args: argparse.Namespace) -> tuple[list[str], dict[str, Any]]:
    src: str | Path = args.tar or TAR_URL
    table = [m for m in members(src) if m["name"].endswith(".gz")]
    bounds = sub_bounds(0, args.limit, args.part_docs, args.workers)
    plan = shard50m.plan_bounds(table, shard50m.file_counts(args.counts), bounds)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(len(bounds), mp_context=get_context("spawn")) as pool:
        futs = [
            pool.submit(
                shard50m.build_shard,
                w,
                plan[w],
                str(src),
                str(args.data_root),
                str(args.work_dir),
                args.part_docs,
            )
            for w in range(len(bounds))
        ]
        workers = [f.result() for f in futs]
    shutil.rmtree(args.data_root, ignore_errors=True)
    rec = {
        "bounds": bounds,
        "wall_s": time.perf_counter() - t0,
        "workers": [
            {k: v for k, v in w.items() if k not in ("parts", "part_records")} for w in workers
        ],
    }
    return [p for w in workers for p in w["parts"]], rec


def merge(parts: list[str], path: Path) -> dict[str, Any]:
    """Merge ``parts`` into ``path``. The merge phase's own ``file_bytes``
    (file-backed resident memory) is kept as ``rss_file_bytes``: the runs of
    2026-12-22 (offload 51141352355, 51141379518) predate this and carry it
    under ``file_bytes``, which overwrote the index file's size there."""
    st, ph = phase(lambda: InvertedIndex.merge_files(parts, str(path)))
    rss_file = ph.pop("file_bytes", None)
    return {
        "parts": len(parts),
        **st,
        **ph,
        "rss_file_bytes": rss_file,
        "file_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def load(path: Path, warm: list[str], k: int) -> InvertedIndex:
    ix = InvertedIndex.load(str(path))
    set_arm(ix, BASE_ARM)
    ix.profile_batch(warm, k=k)
    return ix


def judged(args: argparse.Namespace) -> dict[tuple[str, str], set[str]]:
    out = {}
    for name, (_qf, rf) in SETS.items():
        p = (args.queries_dir or args.queries_root) / rf
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(BASE + rf, p.with_name(rf + ".part"))
            p.with_name(rf + ".part").replace(p)
        for q, ps in load_qrels(p).items():
            out[(name, q)] = ps
    return out


def r4(xs: list[float]) -> list[float]:
    return [round(x, 4) for x in xs]


def run_sizes(args: argparse.Namespace, out: dict[str, Any], save: Callable[[], None]) -> None:
    qs = all_queries(args.queries_root, args.queries_dir)
    if args.max_queries:
        qs = qs[: args.max_queries]
    texts = [t for _s, _q, t in qs]
    out["qids"] = [f"{s}:{q}" for s, q, _t in qs]
    out["repeats"] = repeats(texts)
    parts, out["build"] = build_parts(args)
    out["phase"] = "built"
    save()
    sizes = sorted({min(n, len(parts)) for n in args.prefixes}, reverse=True)
    paths = {}
    out["indexes"] = {}
    for n in sizes:
        paths[n] = args.work_dir / f"prefix{n}.idx"
        out["indexes"][str(n)] = merge(parts[:n], paths[n])
    for w in range(args.workers):
        shutil.rmtree(args.work_dir / f"shard{w}", ignore_errors=True)
    out["phase"] = "merged"
    save()
    t0 = time.monotonic()
    out["sizes"] = {}
    for n in sizes:
        ix = load(paths[n], texts[: args.warm], args.k)
        rec: dict[str, Any] = {"docs": ix.num_docs}
        out["sizes"][str(n)] = rec
        order = ["base1", "oracle1", "oracle2", "base2"] if n == sizes[0] else ["base1", "base2"]
        floors: list[float] | None = None
        tops: list[list[tuple[int, int]]] = []
        for name in order:
            if time.monotonic() - t0 > args.budget_s:
                rec.setdefault("skipped", []).append(name)
                continue
            fl = floors if name.startswith("oracle") else None
            rows = ix.profile_batch(texts, k=args.k, cpu=True, floors=fl)
            ms = [r[1] / 1e6 for r in rows]
            rec[name] = {
                **pass_stats(rows, ms),
                "ms": r4(ms),
                "steps": [r[2]["steps"] for r in rows],
            }
            if name == "base1":
                tops = [r[0] for r in rows]
                floors = [kth_floor(t, args.k) for t in tops]
                rec["floored_queries"] = sum(f != float("-inf") for f in floors)
            elif name.startswith("oracle"):
                rec[name]["identical_to_base"] = sum(
                    r[0] == t for r, t in zip(rows, tops, strict=True)
                )
                rec[name]["same_scores_as_base"] = sum(
                    sorted(b for _d, b in r[0]) == sorted(b for _d, b in t)
                    for r, t in zip(rows, tops, strict=True)
                )
            save()
        if n == sizes[0]:
            for i in range(args.batch_passes):
                if time.monotonic() - t0 > args.budget_s:
                    rec.setdefault("skipped", []).append(f"batch{i + 1}")
                    continue
                t = time.perf_counter()
                ix.search_batch(texts, k=args.k)
                s = time.perf_counter() - t
                rec[f"batch{i + 1}"] = {"seconds": s, "qps": len(texts) / s}
                save()
        del ix
        gc.collect()
    shutil.rmtree(args.work_dir, ignore_errors=True)


def run_prune(args: argparse.Namespace, out: dict[str, Any], save: Callable[[], None]) -> None:
    qs = all_queries(args.queries_root, args.queries_dir)
    if args.max_queries:
        qs = qs[: args.max_queries]
    texts = [t for _s, _q, t in qs]
    out["qids"] = [f"{s}:{q}" for s, q, _t in qs]
    rel = judged(args)
    parts, out["build"] = build_parts(args)
    path = args.work_dir / "shard0.idx"
    out["index"] = merge(parts, path)
    for w in range(args.workers):
        shutil.rmtree(args.work_dir / f"shard{w}", ignore_errors=True)
    out["phase"] = "merged"
    save()
    ix = load(path, texts[: args.warm], args.k)
    n_docs = ix.num_docs
    arms: dict[str, list[str]] = {"base": texts}
    info: dict[str, Any] = {}
    for rule in RULES:
        red, terms_kept, not_cut, changed = [], [], 0, 0
        for t in texts:
            toks = analyze(t)
            distinct = list(dict.fromkeys(toks))
            dfs = ix.doc_freqs(distinct)
            kept = kept_terms(rule, list(zip(distinct, dfs, strict=True)), n_docs)
            q = reduce_query(t, kept)
            if q is None:
                not_cut += 1
                q = t
            elif sorted(analyze(q)) != sorted(x for x in toks if x in kept):
                raise AssertionError("a reduced query does not analyze to the kept terms")
            changed += q != t
            red.append(q)
            terms_kept.append(len(set(analyze(q))))
        arms[rule] = red
        info[rule] = {
            "queries_changed": changed,
            "queries_not_cut": not_cut,
            "distinct_terms_mean": sum(terms_kept) / len(terms_kept),
        }
    info["base"] = {
        "distinct_terms_mean": sum(len(set(analyze(t))) for t in texts) / len(texts),
    }
    out["arms"] = info
    out["phase"] = "arms"
    save()
    order = ["base", *RULES, *reversed(RULES), "base"]
    runs: dict[str, list[list[float]]] = {a: [] for a in arms}
    steps: dict[str, list[int]] = {}
    tops: dict[str, list[list[int]]] = {}
    t0 = time.monotonic()
    out["passes"] = []
    for name in order:
        if time.monotonic() - t0 > args.budget_s:
            out["passes"].append({"arm": name, "skipped": True})
            continue
        rows = ix.profile_batch(arms[name], k=args.k, cpu=True)
        ms = [r[1] / 1e6 for r in rows]
        runs[name].append(ms)
        steps[name] = [r[2]["steps"] for r in rows]
        tops[name] = [[d for d, _b in r[0]] for r in rows]
        out["passes"].append({"arm": name, **pass_stats(rows, ms)})
        save()
    # quality on the judged queries with a judged passage in this shard
    jq = [
        i
        for i, (s, q, _t) in enumerate(qs)
        if (s, q) in rel and any(ix.contains(p) for p in rel[(s, q)])
    ]
    out["judged_in_shard"] = len(jq)
    rr = {
        a: [rr_at([d for d, _ in ix.search(arms[a][i], k=10)], rel[qs[i][:2]]) for i in jq]
        for a in arms
    }
    med = {a: [statistics.median(x) for x in zip(*v, strict=True)] for a, v in runs.items() if v}
    out["raw"] = {a: {"ms": r4(v), "steps": steps[a]} for a, v in med.items()}
    base = med.get("base")
    summary = {}
    if base:
        tail = slowest(base)
        for a, v in med.items():
            o = [overlap(x, y) for x, y in zip(tops[a], tops["base"], strict=True)]
            summary[a] = {
                "passes": len(runs[a]),
                "time_over_base": sum(v) / sum(base),
                "slowest_1pct_time_over_base": sum(v[i] for i in tail) / sum(base[i] for i in tail),
                "p99_ms": shard50m.pct(v, 99),
                "steps_over_base": sum(steps[a]) / max(1, sum(steps["base"])),
                "overlap_at_10_mean": sum(o) / len(o),
                "identical_top10": sum(x == 1.0 for x in o),
                "mrr_at_10": sum(rr[a]) / len(rr[a]) if rr[a] else 0.0,
            }
        out["base_passes_ratio"] = (
            sum(runs["base"][-1]) / sum(runs["base"][0]) if len(runs["base"]) == 2 else None
        )
    out["summary"] = summary
    del ix
    gc.collect()
    shutil.rmtree(args.work_dir, ignore_errors=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sizes", "prune"])
    ap.add_argument("--limit", type=int, default=12_500_000, help="shard 0's passages")
    ap.add_argument("--part-docs", type=int, default=500_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefixes", type=int, nargs="+", default=[25, 12, 6], help="parts merged")
    ap.add_argument("--tar", type=Path)
    ap.add_argument("--counts", type=Path, default=RESULTS_DIR / "marco_v2_scale.json")
    ap.add_argument("--data-root", type=Path, default=Path("data/msmarco_v2/qps10k"))
    ap.add_argument("--queries-root", type=Path, default=Path("data/msmarco_v2"))
    ap.add_argument("--queries-dir", type=Path)
    ap.add_argument("--work-dir", type=Path, default=Path("data/indexes/qps10k"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--max-queries", type=int)
    ap.add_argument("--batch-passes", type=int, default=2)
    ap.add_argument("--budget-s", type=float, default=420, help="timing passes after this skip")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", help="default qps10k_<mode>_explore")
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parser().parse_args(argv)
    name = args.out or f"qps10k_{args.mode}_explore"
    out: dict[str, Any] = {
        "bench": "qps10k_explore",
        "mode": args.mode,
        "kind": "exploration, not scored",
        "machine": machine(),
        "facts": cpu_facts(),
        "limit": args.limit,
        "part_docs": args.part_docs,
        "k": args.k,
        "arm": BASE_ARM,
        "statistics": "the shard's own",
        "phase": "start",
    }
    save = lambda: save_json(args.results_dir, name, out)  # noqa: E731
    save()
    (run_sizes if args.mode == "sizes" else run_prune)(args, out, save)
    out["phase"] = "done"
    save()
    return out


if __name__ == "__main__":
    main()
