"""Document-level graph bisection against passage-level BP and the original order.

On NQ, passage-level BP (``bp_ab``) made every evaluator slower than the file
order, which already keeps each Wikipedia article's passages together. Here
the passages of one source document (one title) form a group: BP orders the
groups (``InvertedIndex.bp_order(groups=...)``) and each group's passages stay
together in their file order. Three orders are compared in one process:
``orig`` (file order), ``bp`` (passage-level BP, as in ``bp_ab``) and ``doc``
(document-level BP), each with the evaluator arms.

- exact: every arm's top k on each order, mapped back to the original ids,
  against the original order's (same scores bit for bit, same documents above
  the k-th score; ties at it counted as ``tie_only``), and the original
  order's against exhaustive scoring;
- work: exact counters per query and order;
- rounds: whole passes, every arm on every order, the arms rotating and the
  order of the orders reversed every other round; per query the median;
- paired: for each reordered order X, each query timed orig, X, X, orig
  (mirrored on every other query).

``bp_doc outcome`` scores ``CLAIMS`` against ``results/bp_doc_prediction.json``
(frozen once pushed) into ``results/bp_doc_outcome.json``.

    uv run python -m search_engine.bench.bp_doc nq
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from search_engine.beir import download
from search_engine.bench.bp_ab import (
    COUNTERS,
    build,
    mapped,
    medians,
    order_sha256,
    paired_ratios,
    pct,
    peak_rss_kib,
    ratio_of_sums,
    same_top,
    slowest,
    time_summary,
    work_summary,
)
from search_engine.bench.evaluator_ab import keep, parse_arm, set_arm
from search_engine.bench.util import RESULTS_DIR, machine

ARMS = ("maxscore+nt+pf8", "block_max")
ORDERS = ("orig", "bp", "doc")
REORDERED = ("bp", "doc")


def title_groups(corpus_lines) -> tuple[list[int], dict[str, int]]:
    """One group id per passage, in file order: passages with the same title
    share it (ids by first appearance). Also the counts: groups, and how
    many groups are one contiguous run in the file."""
    ids: dict[str, int] = {}
    groups: list[int] = []
    last_pos: dict[int, int] = {}
    broken: set[int] = set()
    for i, line in enumerate(corpus_lines):
        t = json.loads(line).get("title") or ""
        g = ids.setdefault(t, len(ids))
        if g in last_pos and last_pos[g] != i - 1:
            broken.add(g)
        last_pos[g] = i
        groups.append(g)
    return groups, {"groups": len(ids), "groups_split_in_file": len(broken)}


def group_runs(order: list[int], groups: list[int]) -> dict[str, int]:
    """How many groups are one contiguous run in ``order`` with their
    passages in increasing original id."""
    seen: dict[int, int] = {}
    bad: set[int] = set()
    prev_g, prev_d = None, -1
    for d in order:
        g = groups[d]
        if g != prev_g:
            if g in seen:
                bad.add(g)
            seen[g] = 1
        elif d < prev_d:
            bad.add(g)
        prev_g, prev_d = g, d
    return {"groups": len(seen), "not_one_run": len(bad)}


def run(args: argparse.Namespace) -> int:
    out = args.out or f"bp_doc_{args.dataset}"
    arms = tuple(args.arms)
    for a in arms:
        if parse_arm(a)["ranges"]:
            raise SystemExit("ranges arms have timing-dependent counters; not here")
    payload: dict = {
        "dataset": args.dataset,
        "machine": machine(),
        "phase": "started",
        "argv": sys.argv[1:],
        "k": args.k,
        "arms": list(arms),
        "orders": list(ORDERS),
        "bp_params": {"min_df": args.min_df, "iterations": args.iterations},
        "rounds": args.rounds,
        "note": "one thread, one query at a time, the Rust evaluation timed inside Rust; "
        "ratios are each order over the original within this run; counters are exact",
        "peak_rss_kib": peak_rss_kib(),
    }
    keep(out, payload)
    t0 = time.perf_counter()
    ix, qids, texts, docs = build(args.dataset, False)
    with (download(args.dataset) / "corpus.jsonl").open() as f:
        groups, gstats = title_groups(f)
    if len(groups) != docs:
        raise SystemExit(f"{len(groups)} titles for {docs} documents")
    payload.update(
        phase="built",
        docs=docs,
        queries=len(texts),
        build_s=time.perf_counter() - t0,
        grouping={"by": "title", **gstats},
        peak_rss_kib=peak_rss_kib(),
    )
    keep(out, payload)

    orders: dict[str, list[int]] = {"orig": list(range(docs))}
    payload["bp"] = {}
    for o in REORDERED:
        w0, c0 = time.perf_counter(), time.process_time()
        if o == "bp":
            order, st = ix.bp_order(min_df=args.min_df, iterations=args.iterations)
        else:
            order, st = ix.bp_order(min_df=args.min_df, iterations=args.iterations, groups=groups)
        payload["bp"][o] = {
            **st,
            "wall_s": time.perf_counter() - w0,
            "cpu_s": time.process_time() - c0,
            "order_sha256": order_sha256(order),
            "group_runs": group_runs(order, groups),
        }
        orders[o] = order
        payload["peak_rss_kib"] = peak_rss_kib()
        keep(out, payload)
    payload["bp"]["orig"] = {"group_runs": group_runs(orders["orig"], groups)}
    index = {"orig": ix}
    for o in REORDERED:
        w1 = time.perf_counter()
        index[o] = ix.permuted(orders[o])
        payload["bp"][o]["permute_s"] = time.perf_counter() - w1
    payload["log_gap_bits"] = {o: index[o].log_gap_bits(args.min_df) for o in ORDERS}
    est = {o: index[o].packed_estimate(128) for o in ORDERS}
    payload["packed_bytes"] = {o: e["doc_bytes"] + e["tf_bytes"] for o, e in est.items()}
    payload["phase"] = "reordered"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload)

    def back(o: str, top: list) -> list:
        return top if o == "orig" else mapped(top, orders[o])

    raw: dict = {"qids": qids, "work": {}, "rounds": {}, "paired": {}}
    payload["exact"], payload["work"], tops = {}, {}, {}
    for arm in arms:
        rows = {}
        for o in ORDERS:
            set_arm(index[o], arm)
            rows[o] = index[o].profile_batch(texts, k=args.k)
        tops[arm] = [r[0] for r in rows["orig"]]
        payload["exact"][arm] = {}
        for o in REORDERED:
            pairs = [(a[0], back(o, b[0])) for a, b in zip(rows["orig"], rows[o], strict=True)]
            mism = sum(not same_top(a, b) for a, b in pairs)
            identical = sum(a == b for a, b in pairs)
            payload["exact"][arm][o] = {
                "mismatches": mism,
                "identical": identical,
                "tie_only": len(pairs) - identical - mism,
            }
        work = {o: [r[2] for r in rows[o]] for o in ORDERS}
        raw["work"][arm] = {o: [{c: w[c] for c in COUNTERS} for w in work[o]] for o in ORDERS}
        slow_steps = slowest([w["steps"] for w in work["orig"]])
        payload["work"][arm] = {
            o: work_summary(work["orig"], work[o], slow_steps) for o in REORDERED
        }
    set_arm(ix, "exhaustive")
    ref = [r[0] for r in ix.profile_batch(texts, k=args.k)]
    payload["exact"]["against_exhaustive"] = {
        arm: sum(not same_top(a, b) for a, b in zip(ref, tops[arm], strict=True)) for arm in arms
    }
    payload["phase"] = "counted"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)

    ns: dict = {(a, o): [] for a in arms for o in ORDERS}
    for r in range(args.rounds):
        arm_order = arms[r % len(arms) :] + arms[: r % len(arms)]
        for arm in arm_order:
            for o in ORDERS if r % 2 == 0 else ORDERS[::-1]:
                set_arm(index[o], arm)
                rows = index[o].profile_batch(texts, k=args.k)
                ns[(arm, o)].append([t / 1e6 for _, t, _ in rows])
        raw["rounds"] = {f"{a} {o}": v for (a, o), v in ns.items()}
        payload["phase"] = f"round {r + 1}"
        payload["peak_rss_kib"] = peak_rss_kib()
        keep(out, payload, raw)
    payload["times"] = {
        arm: {o: time_summary(medians(ns[(arm, "orig")]), medians(ns[(arm, o)])) for o in REORDERED}
        for arm in arms
    }
    base = medians(ns[(arms[0], "orig")])
    payload["against_baseline"] = {
        arm: {
            o: {
                "ratio_total": ratio_of_sums(base, medians(ns[(arm, o)])),
                "ratio_p99": pct(medians(ns[(arm, o)]), 0.99) / pct(base, 0.99),
                "ratio_slowest_1pct": ratio_of_sums(base, medians(ns[(arm, o)]), slowest(base)),
            }
            for o in ORDERS
        }
        for arm in arms
    }
    payload["doc_over_bp"] = {
        arm: ratio_of_sums(medians(ns[(arm, "bp")]), medians(ns[(arm, "doc")])) for arm in arms
    }
    payload["phase"] = "rounds"
    keep(out, payload, raw)

    payload["paired"] = {}
    for arm in arms:
        for o in ORDERS:
            set_arm(index[o], arm)
        payload["paired"][arm] = {}
        for x in REORDERED:
            row_ns, row_first, mism = [], [], 0
            for j, q in enumerate(texts):
                of = j % 2 == 0
                seq = ("orig", x, x, "orig") if of else (x, "orig", "orig", x)
                four = []
                for o in seq:
                    top, t, _ = index[o].profile_batch([q], k=args.k)[0]
                    four.append(t)
                    mism += not same_top(tops[arm][j], back(o, top))
                row_ns.append(four)
                row_first.append(of)
            payload["paired"][arm][x] = {
                **paired_ratios([row_ns], [row_first]),
                "mismatches": mism,
            }
            raw["paired"][f"{arm} {x}"] = {"ns": row_ns, "orig_first": row_first}
            payload["phase"] = f"paired {arm} {x}"
            payload["peak_rss_kib"] = peak_rss_kib()
            keep(out, payload, raw)
    payload["phase"] = "done"
    payload["peak_rss_kib"] = peak_rss_kib()
    keep(out, payload, raw)
    bad = mismatches(payload)
    for arm in arms:
        for o in REORDERED:
            t = payload["times"][arm][o]
            print(
                f"{args.dataset} {arm} {o}: time {t['ratio_total']:.3f}, "
                f"slowest 1% {t['ratio_slowest_1pct']:.3f}, "
                f"steps {payload['work'][arm][o]['steps']['ratio']:.3f}, "
                f"paired {payload['paired'][arm][o]['first_touch']:.3f}",
                flush=True,
            )
    print(f"gap cost {payload['log_gap_bits']}; mismatches {bad}")
    return 1 if bad else 0


def mismatches(run: dict) -> int:
    arms = run["arms"]
    n = sum(run["exact"][a][o]["mismatches"] for a in arms for o in REORDERED)
    n += sum(run["exact"]["against_exhaustive"].values())
    return n + sum(run["paired"][a][o]["mismatches"] for a in arms for o in REORDERED)


# (id, what, op, bound), computed from results/bp_doc_nq.json by values()
BASE, BMW = ARMS
CLAIMS: list[tuple[str, str, str, float]] = [
    ("exact", "top-10 mismatches in every check, both reordered orders", "eq", 0),
    ("doc_keeps_groups", "titles not one run in their file order under doc-level BP", "eq", 0),
    (
        "bp_repeats",
        "passage-level BP's order differs from bp_ab_nq's (0: the same sha256)",
        "eq",
        0,
    ),
    ("doc_ms_total", f"{BASE} on doc-level BP order, time over the original's", "le", 0.98),
    ("doc_bmw_total", "block-max WAND on doc-level BP order, time over the original's", "le", 0.98),
    (
        "doc_ms_slow",
        f"{BASE} on doc-level BP order, slowest 1% over the original's",
        "le",
        1.0,
    ),
    ("doc_gap", "doc-level BP's gap-cost estimate over the original's", "le", 0.97),
    (
        "doc_over_bp_ms",
        f"{BASE}, doc-level BP order's time over passage-level BP's",
        "le",
        0.95,
    ),
    ("bp_ms_total", f"{BASE} on passage-level BP order, time over the original's", "ge", 1.1),
    (
        "paired_agree_doc",
        f"{BASE}: doc-level paired first-touch ratio minus its rounds ratio, absolute",
        "le",
        0.05,
    ),
    ("doc_wall", "doc-level BP's wall seconds over passage-level BP's", "le", 1.0),
]
OPS = {"eq": lambda v, b: v == b, "le": lambda v, b: v <= b, "ge": lambda v, b: v >= b}


def values(r: dict, prior: dict) -> dict[str, float]:
    t = r["times"]
    return {
        "exact": mismatches(r),
        "doc_keeps_groups": r["bp"]["doc"]["group_runs"]["not_one_run"],
        "bp_repeats": int(r["bp"]["bp"]["order_sha256"] != prior["bp"]["order_sha256"]),
        "doc_ms_total": t[BASE]["doc"]["ratio_total"],
        "doc_bmw_total": t[BMW]["doc"]["ratio_total"],
        "doc_ms_slow": t[BASE]["doc"]["ratio_slowest_1pct"],
        "doc_gap": r["log_gap_bits"]["doc"] / r["log_gap_bits"]["orig"],
        "doc_over_bp_ms": r["doc_over_bp"][BASE],
        "bp_ms_total": t[BASE]["bp"]["ratio_total"],
        "paired_agree_doc": abs(
            r["paired"][BASE]["doc"]["first_touch"] - t[BASE]["doc"]["ratio_total"]
        ),
        "doc_wall": r["bp"]["doc"]["wall_s"] / r["bp"]["bp"]["wall_s"],
    }


def score(r: dict, prior: dict) -> list[dict]:
    v = values(r, prior)
    return [
        {"id": c, "what": w, "op": op, "bound": b, "value": v[c], "held": OPS[op](v[c], b)}
        for c, w, op, b in CLAIMS
    ]


def outcome() -> dict:
    r = json.loads((RESULTS_DIR / "bp_doc_nq.json").read_text())
    prior = json.loads((RESULTS_DIR / "bp_ab_nq.json").read_text())
    pred = json.loads((RESULTS_DIR / "bp_doc_prediction.json").read_text())
    if [(c["id"], c["op"], c["bound"]) for c in pred["claims"]] != [
        (c[0], c[2], c[3]) for c in CLAIMS
    ]:
        raise SystemExit("the prediction's claims are not CLAIMS")
    path = RESULTS_DIR / "bp_doc_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    claims = score(r, prior)
    o = {
        **{k: v for k, v in old.items() if k not in ("claims", "held", "of")},
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
    }
    path.write_text(json.dumps(o, indent=1) + "\n")
    return o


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
    ap.add_argument("--out", default=None)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=4)
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
