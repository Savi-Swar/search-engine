"""Document order by recursive graph bisection (BP) against the original order.

    uv run python -m search_engine.bench.bp_ab hotpotqa --out bp_ab_hotpotqa

One BEIR dataset, one index built as ``evaluator_ab`` builds it (``title + " " +
text``, k1 = 0.9, b = 0.4, exact lengths, 128-posting blocks; ``--packed`` packs
it), then renumbered by ``InvertedIndex.bp_order`` into a second index with
the same postings (``permuted``). Both stay loaded. For each evaluator arm
(``evaluator_ab``'s arm syntax) and order:

* every query's top k on the renumbered index, mapped back to the original
  ids, must equal the original's: the same scores bit for bit, and the same
  documents above the k-th score (documents tied at it may differ, since
  ties follow the internal id). Any other difference is a mismatch;
* the work counters of every query (exact, machine-independent);
* times: ``--rounds`` rounds of whole passes, each arm on both orders, the
  order that runs first alternating by round and the arms rotating; then
  ``--paired-passes`` passes timing each query four times back to back
  (original, BP, BP, original, mirrored on every other query).

What BP itself cost (wall and process CPU seconds, peak resident memory),
BP's gap-cost estimate before and after (``log_gap_bits``) and the packed
size of the postings in both orders (``packed_estimate``) are recorded too.

The summary JSON and the raw per-query times and counters (gzipped) are saved
after every phase and copied to ``SE_KEEP_DIR`` or ``OUT``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import statistics
import sys
import time

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.evaluator_ab import keep, parse_arm, set_arm
from search_engine.bench.util import RESULTS_DIR, machine

ARMS = ("maxscore+nt+pf8", "block_maxscore+nt+pf8", "block_max")
ORDERS = ("orig", "bp")
COUNTERS = (
    "steps",
    "scored",
    "postings_scored",
    "block_skips",
    "range_skips",
    "doc_skips",
    "seeks",
    "postings_skipped",
)
SLOW_SHARE = 0.01


def same_top(a: list, b: list) -> bool:
    """Two top-k lists of ``(doc, score bits)`` in rank order, ``b``'s docs
    already mapped to ``a``'s ids: the same scores in order, and the same
    documents above the last score (ties at it may hold other documents)."""
    if [s for _, s in a] != [s for _, s in b]:
        return False
    if not a:
        return True
    last = a[-1][1]
    above = lambda xs: sorted(d for d, s in xs if s != last)  # noqa: E731
    # scores are non-negative floats, so their bit patterns order as they do
    return above(a) == above(b)


def order_sha256(order: list[int]) -> str:
    """sha256 of the order as little-endian u32s, to compare runs."""
    h = hashlib.sha256()
    for i in range(0, len(order), 1 << 16):
        h.update(b"".join(x.to_bytes(4, "little") for x in order[i : i + (1 << 16)]))
    return h.hexdigest()


def mapped(top: list, order: list[int]) -> list:
    return [(order[d], s) for d, s in top]


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def slowest(times: list[float], share: float = SLOW_SHARE) -> list[int]:
    """Indexes of the slowest ``share`` of queries (at least one), slowest first."""
    n = max(1, round(share * len(times)))
    return sorted(range(len(times)), key=lambda i: (-times[i], i))[:n]


def ratio_of_sums(a: list[float], b: list[float], idx: list[int] | None = None) -> float:
    """sum(b) / sum(a) over ``idx`` (all when None)."""
    ids = range(len(a)) if idx is None else idx
    return sum(b[i] for i in ids) / sum(a[i] for i in ids)


def medians(passes: list[list[float]]) -> list[float]:
    """Per query, the median over passes."""
    return [statistics.median(col) for col in zip(*passes, strict=True)]


def time_summary(orig: list[float], bp: list[float]) -> dict:
    """Times (ms) of the two orders over the same queries, per-query values
    already reduced (median of rounds)."""
    slow = slowest(orig)
    return {
        "orig": {
            "mean_ms": statistics.fmean(orig),
            "p50_ms": pct(orig, 0.5),
            "p99_ms": pct(orig, 0.99),
            "p999_ms": pct(orig, 0.999),
        },
        "bp": {
            "mean_ms": statistics.fmean(bp),
            "p50_ms": pct(bp, 0.5),
            "p99_ms": pct(bp, 0.99),
            "p999_ms": pct(bp, 0.999),
        },
        "ratio_total": ratio_of_sums(orig, bp),
        "ratio_p99": pct(bp, 0.99) / pct(orig, 0.99),
        "ratio_slowest_1pct": ratio_of_sums(orig, bp, slow),
        "median_query_ratio": statistics.median(b / a for a, b in zip(orig, bp, strict=True)),
        "slowest_1pct_queries": len(slow),
    }


def work_summary(orig: list[dict], bp: list[dict], slow: list[int]) -> dict:
    out: dict = {}
    for c in COUNTERS:
        a = [w[c] for w in orig]
        b = [w[c] for w in bp]
        out[c] = {
            "orig": sum(a),
            "bp": sum(b),
            "ratio": (sum(b) / sum(a)) if sum(a) else None,
            "ratio_slowest_1pct": ratio_of_sums(a, b, slow) if sum(a[i] for i in slow) else None,
        }
    return out


def paired_ratios(ns: list[list[list[int]]], orig_first: list[list[bool]]) -> dict:
    """``ns[pass][query]`` = four times in the order they ran; ``orig_first``
    says whether the original order led. Returns BP over original for the
    first touch of each (the first two runs), for all four, and both over
    the slowest 1% (by the original's first-touch time, summed over passes)."""
    first_o, first_b, all_o, all_b = [], [], [], []
    for p_ns, p_first in zip(ns, orig_first, strict=True):
        for j, (four, of) in enumerate(zip(p_ns, p_first, strict=True)):
            o = (four[0], four[3]) if of else (four[1], four[2])
            b = (four[1], four[2]) if of else (four[0], four[3])
            fo, fb = (four[0], four[1]) if of else (four[1], four[0])
            if len(first_o) <= j:
                first_o.append(0)
                first_b.append(0)
                all_o.append(0)
                all_b.append(0)
            first_o[j] += fo
            first_b[j] += fb
            all_o[j] += sum(o)
            all_b[j] += sum(b)
    slow = slowest(first_o)
    return {
        "first_touch": ratio_of_sums(first_o, first_b),
        "all_four": ratio_of_sums(all_o, all_b),
        "first_touch_slowest_1pct": ratio_of_sums(first_o, first_b, slow),
        "all_four_slowest_1pct": ratio_of_sums(all_o, all_b, slow),
    }


def build(name: str, packed: bool) -> tuple[InvertedIndex, list[str], list[str], int]:
    d = download(name)
    queries, _ = judged_queries(d, split_for(name))
    qids = sorted(queries)
    ix = InvertedIndex(k1=0.9, b=0.4)
    docs = 0
    for doc_id, text in iter_corpus(d):
        ix.add(doc_id, text)
        docs += 1
    ix.build()
    if packed:
        ix.pack()
    return ix, qids, [queries[q] for q in qids], docs


def peak_rss_kib() -> int:
    """Peak resident memory of this process so far (Linux: KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(args: argparse.Namespace) -> int:
    out = args.out or f"bp_ab_{args.dataset}"
    arms = tuple(args.arms)
    for a in arms:
        if parse_arm(a)["ranges"]:
            raise SystemExit("ranges arms have timing-dependent counters; not here")
    payload: dict = {
        "dataset": args.dataset,
        "machine": machine(),
        "phase": "started",
        "argv": sys.argv[1:],
        "params": {"k1": 0.9, "b": 0.4, "lucene_norms": False, "block_size": 128},
        "k": args.k,
        "arms": list(arms),
        "bp_params": {"min_df": args.min_df, "iterations": args.iterations, "depth": args.depth},
        "rounds": args.rounds,
        "paired_passes": args.paired_passes,
        "note": "one thread, one query at a time, the Rust evaluation timed inside Rust; "
        "ratios are BP over the original order within this run; counters are exact",
    }
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload)
    t0 = time.perf_counter()
    ix, qids, texts, docs = build(args.dataset, args.packed)
    if args.max_queries and len(texts) > args.max_queries:
        pick = sorted(random.Random(args.seed).sample(range(len(texts)), args.max_queries))
        qids, texts = [qids[i] for i in pick], [texts[i] for i in pick]
    payload.update(
        phase="built",
        is_packed=ix.is_packed,
        docs=docs,
        postings=ix.num_postings if hasattr(ix, "num_postings") else None,
        queries=len(texts),
        build_s=time.perf_counter() - t0,
    )
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload)

    w0, c0 = time.perf_counter(), time.process_time()
    order, bp_stats = ix.bp_order(min_df=args.min_df, iterations=args.iterations, depth=args.depth)
    bp_wall, bp_cpu = time.perf_counter() - w0, time.process_time() - c0
    w1 = time.perf_counter()
    re = ix.permuted(order)
    perm_s = time.perf_counter() - w1
    est = {o: ix_.packed_estimate(128) for o, ix_ in (("orig", ix), ("bp", re))}
    payload.update(
        phase="reordered",
        bp={
            **bp_stats,
            "wall_s": bp_wall,
            "cpu_s": bp_cpu,
            "permute_s": perm_s,
            "order_sha256": order_sha256(order),
            "maxrss_kib_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        log_gap_bits={"orig": ix.log_gap_bits(args.min_df), "bp": re.log_gap_bits(args.min_df)},
        packed_bytes={
            o: {"doc_bytes": e["doc_bytes"], "tf_bytes": e["tf_bytes"], "postings": e["postings"]}
            for o, e in est.items()
        },
    )
    pb = payload["packed_bytes"]
    payload["packed_ratio"] = (pb["bp"]["doc_bytes"] + pb["bp"]["tf_bytes"]) / (
        pb["orig"]["doc_bytes"] + pb["orig"]["tf_bytes"]
    )
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload)
    if args.order_only:
        payload["phase"] = "done"
        keep(out, payload)
        return 0
    index = {"orig": ix, "bp": re}

    # exactness and work counters, untimed
    raw: dict = {"qids": qids, "work": {}, "rounds": {}, "paired": {}}
    payload["exact"] = {}
    payload["work"] = {}
    tops: dict = {}
    for arm in arms:
        rows = {}
        for o in ORDERS:
            set_arm(index[o], arm)
            rows[o] = index[o].profile_batch(texts, k=args.k)
        pairs = [(a[0], mapped(b[0], order)) for a, b in zip(rows["orig"], rows["bp"], strict=True)]
        mism = sum(not same_top(a, b) for a, b in pairs)
        # identical (original id, score) lists, in rank order; a list that
        # is not identical but passes same_top differs only in which
        # document tied at the k-th score the other numbering chose
        identical = sum(a == b for a, b in pairs)
        tops[arm] = [r[0] for r in rows["orig"]]
        work = {o: [r[2] for r in rows[o]] for o in ORDERS}
        raw["work"][arm] = {o: [{c: w[c] for c in COUNTERS} for w in work[o]] for o in ORDERS}
        raw.setdefault("not_identical", {})[arm] = [
            {"query": j, "orig": a, "bp": b} for j, (a, b) in enumerate(pairs) if a != b
        ]
        payload["exact"][arm] = {
            "mismatches": mism,
            "identical": identical,
            "tie_only": len(pairs) - identical - mism,
        }
        slow_steps = slowest([w["steps"] for w in work["orig"]])
        payload["work"][arm] = work_summary(work["orig"], work["bp"], slow_steps)
    # every arm returns the same top k on one index (exhaustive is the reference)
    ref_rows = None
    set_arm(ix, "exhaustive")
    ref_rows = [r[0] for r in ix.profile_batch(texts, k=args.k)]
    payload["exact"]["arms_against_exhaustive"] = {
        arm: sum(not same_top(a, b) for a, b in zip(ref_rows, tops[arm], strict=True))
        for arm in arms
    }
    payload["phase"] = "counted"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)

    # rounds of whole passes
    ns: dict = {(a, o): [] for a in arms for o in ORDERS}
    for r in range(args.rounds):
        arm_order = arms[r % len(arms) :] + arms[: r % len(arms)]
        if (r // len(arms)) % 2:
            arm_order = arm_order[::-1]
        for arm in arm_order:
            for o in ORDERS if (r % 2 == 0) else ORDERS[::-1]:
                set_arm(index[o], arm)
                rows = index[o].profile_batch(texts, k=args.k)
                ns[(arm, o)].append([t / 1e6 for _, t, _ in rows])
        raw["rounds"] = {f"{a} {o}": v for (a, o), v in ns.items()}
        payload["phase"] = f"round {r + 1}"
        payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)
    payload["times"] = {}
    for arm in arms:
        payload["times"][arm] = time_summary(medians(ns[(arm, "orig")]), medians(ns[(arm, "bp")]))
    # the configuration that matters: each arm on BP against the baseline arm
    # (the first) on the original order
    base = medians(ns[(arms[0], "orig")])
    payload["against_baseline"] = {
        arm: {
            "ratio_total": ratio_of_sums(base, medians(ns[(arm, "bp")])),
            "ratio_p99": pct(medians(ns[(arm, "bp")]), 0.99) / pct(base, 0.99),
            "ratio_slowest_1pct": ratio_of_sums(base, medians(ns[(arm, "bp")]), slowest(base)),
        }
        for arm in arms
    }
    payload["phase"] = "rounds"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)

    # paired inside each query
    payload["paired"] = {}
    for arm in arms:
        for o in ORDERS:
            set_arm(index[o], arm)
        p_ns, p_first, mism = [], [], 0
        for p in range(args.paired_passes):
            row_ns, row_first = [], []
            for j, q in enumerate(texts):
                of = (j + p) % 2 == 0
                seq = ("orig", "bp", "bp", "orig") if of else ("bp", "orig", "orig", "bp")
                four = []
                for o in seq:
                    top, t, _ = index[o].profile_batch([q], k=args.k)[0]
                    four.append(t)
                    got = mapped(top, order) if o == "bp" else top
                    mism += not same_top(tops[arm][j], got)
                row_ns.append(four)
                row_first.append(of)
            p_ns.append(row_ns)
            p_first.append(row_first)
        payload["paired"][arm] = {**paired_ratios(p_ns, p_first), "mismatches": mism}
        raw["paired"][arm] = {"ns": p_ns, "orig_first": p_first}
        payload["phase"] = f"paired {arm}"
        payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)
    payload["phase"] = "done"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)
    bad = sum(v["mismatches"] for k, v in payload["exact"].items() if k in arms)
    bad += sum(payload["exact"]["arms_against_exhaustive"].values())
    bad += sum(v["mismatches"] for v in payload["paired"].values())
    for arm in arms:
        t, w = payload["times"][arm], payload["work"][arm]
        print(
            f"{args.dataset} {arm}: time {t['ratio_total']:.3f}, p99 {t['ratio_p99']:.3f}, "
            f"slowest 1% {t['ratio_slowest_1pct']:.3f}, steps {w['steps']['ratio']:.3f}; "
            f"paired first touch {payload['paired'][arm]['first_touch']:.3f}",
            flush=True,
        )
    print(f"packed postings {payload['packed_ratio']:.3f} of the original; mismatches {bad}")
    return 1 if bad else 0


# The prediction (results/bp_ab_prediction.json) scores two jobs per dataset:
# ``bp_ab_<d>`` measures every arm on both orders in one process, and
# ``bp_ab_<d>_order`` (``--order-only``, another runner) builds the index and
# runs BP again, so the two orders' sha256 must match.
DATASETS = ("hotpotqa", "nq")
BASE = ARMS[0]
BMS, BMW = ARMS[1], ARMS[2]

# (id, what, op, bound); values() computes each id from the run files
CLAIMS: list[tuple[str, str, str, float]] = []
for _d in DATASETS:
    CLAIMS += [
        (f"exact_{_d}", f"{_d}: top-10 mismatches in every check of the measurement", "eq", 0),
        (f"bp_repeat_{_d}", f"{_d}: the two jobs' BP orders differ (0: same sha256)", "eq", 0),
        (f"packed_{_d}", f"{_d}: packed postings on BP order over the original's", "le", 0.96),
        (f"gap_{_d}", f"{_d}: BP's gap-cost estimate after over before", "le", 0.75),
        (f"ms_total_{_d}", f"{_d}: {BASE} on BP order, time over the original's", "le", 0.95),
        (f"ms_slow_{_d}", f"{_d}: {BASE} on BP order, slowest 1% over the original's", "le", 0.95),
        (
            f"ms_steps_lo_{_d}",
            f"{_d}: {BASE} steps on BP order over the original's, at least",
            "ge",
            0.9,
        ),
        (f"ms_steps_hi_{_d}", f"{_d}: and at most", "le", 1.15),
        (
            f"bmw_steps_{_d}",
            f"{_d}: block-max WAND steps on BP order over the original's",
            "le",
            0.7,
        ),
        (
            f"bmw_total_{_d}",
            f"{_d}: block-max WAND on BP order, time over the original's",
            "le",
            0.75,
        ),
        (
            f"bms_behind_{_d}",
            f"{_d}: block-max MaxScore on BP order is still slower than {BASE} on BP order "
            "(its time over the baseline's, over the baseline on BP's)",
            "ge",
            1.0,
        ),
        (
            f"paired_agree_{_d}",
            f"{_d}: {BASE}'s paired first-touch ratio minus its rounds ratio, absolute",
            "le",
            0.05,
        ),
    ]
CLAIMS += [
    (
        "best_slow_hotpotqa",
        f"hotpotqa: the best arm on BP order, slowest 1% over {BASE} on the original order",
        "le",
        0.85,
    ),
    (
        "bp_wall_hotpotqa",
        "hotpotqa: BP's wall seconds on the runner, the larger of the two jobs",
        "le",
        600,
    ),
    ("bp_rss_hotpotqa", "hotpotqa: peak resident GiB of either job", "le", 8.0),
]
OPS = {"eq": lambda v, b: v == b, "le": lambda v, b: v <= b, "ge": lambda v, b: v >= b}


def mismatches(run: dict) -> int:
    arms = run["arms"]
    n = sum(v["mismatches"] for k, v in run["exact"].items() if k in arms)
    n += sum(run["exact"]["arms_against_exhaustive"].values())
    return n + sum(v["mismatches"] for v in run["paired"].values())


def values(files: dict[str, dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for d in DATASETS:
        a, o = files[f"bp_ab_{d}"], files[f"bp_ab_{d}_order"]
        out[f"exact_{d}"] = mismatches(a)
        out[f"bp_repeat_{d}"] = int(a["bp"]["order_sha256"] != o["bp"]["order_sha256"])
        out[f"packed_{d}"] = a["packed_ratio"]
        out[f"gap_{d}"] = a["log_gap_bits"]["bp"] / a["log_gap_bits"]["orig"]
        t = a["times"][BASE]
        out[f"ms_total_{d}"] = t["ratio_total"]
        out[f"ms_slow_{d}"] = t["ratio_slowest_1pct"]
        out[f"ms_steps_lo_{d}"] = out[f"ms_steps_hi_{d}"] = a["work"][BASE]["steps"]["ratio"]
        out[f"bmw_steps_{d}"] = a["work"][BMW]["steps"]["ratio"]
        out[f"bmw_total_{d}"] = a["times"][BMW]["ratio_total"]
        ab = a["against_baseline"]
        out[f"bms_behind_{d}"] = ab[BMS]["ratio_total"] / ab[BASE]["ratio_total"]
        out[f"paired_agree_{d}"] = abs(a["paired"][BASE]["first_touch"] - t["ratio_total"])
    h = files["bp_ab_hotpotqa"], files["bp_ab_hotpotqa_order"]
    out["best_slow_hotpotqa"] = min(
        v["ratio_slowest_1pct"] for v in h[0]["against_baseline"].values()
    )
    out["bp_wall_hotpotqa"] = max(r["bp"]["wall_s"] for r in h)
    out["bp_rss_hotpotqa"] = max(r["peak_rss_kib"] for r in h) / 2**20
    return out


def score(files: dict[str, dict]) -> list[dict]:
    v = values(files)
    return [
        {
            "id": cid,
            "what": what,
            "op": op,
            "bound": bound,
            "value": v[cid],
            "held": OPS[op](v[cid], bound),
        }
        for cid, what, op, bound in CLAIMS
    ]


def outcome(results=None) -> dict:
    """Score the prediction from the committed run files; keep prose keys."""
    rd = results or RESULTS_DIR
    files = {
        f"bp_ab_{d}{j}": json.loads((rd / f"bp_ab_{d}{j}.json").read_text())
        for d in DATASETS
        for j in ("", "_order")
    }
    pred = json.loads((RESULTS_DIR / "bp_ab_prediction.json").read_text())
    if [c["id"] for c in pred["claims"]] != [c[0] for c in CLAIMS]:
        raise SystemExit("the prediction's claims are not CLAIMS")
    for c, (cid, _, op, bound) in zip(pred["claims"], CLAIMS, strict=True):
        if (c["op"], c["bound"]) != (op, bound):
            raise SystemExit(f"claim {cid} differs from the prediction")
    path = RESULTS_DIR / "bp_ab_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(files)
    out = {
        **{k: v for k, v in old.items() if k not in ("claims", "held", "of")},
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
    }
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    if sys.argv[1:2] == ["outcome"]:
        o = outcome()
        print(f"{o['held']} of {o['of']} held")
        for c in o["claims"]:
            print(
                f"{'held' if c['held'] else 'MISSED'} {c['id']}: "
                f"{c['value']:.4g} {c['op']} {c['bound']}"
            )
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--paired-passes", type=int, default=2)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--order-only",
        action="store_true",
        help="stop after BP: its cost, the order's sha256 and the sizes (a repeat check)",
    )
    raise SystemExit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
