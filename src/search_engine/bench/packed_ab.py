"""Index format version 3 (bit-packed postings) against version 2, on one BEIR dataset.

    uv run python -m search_engine.bench.packed_ab nq --out packed_ab_nq

Builds the index (``title + " " + text``, k1 = 0.9, b = 0.4, exact lengths,
128-posting blocks), saves it as version 2 and as version 3, loads both
memory-mapped, and reports:

* **size**: each file's bytes by section, and whether the packed postings take
  exactly what ``packed_estimate`` counted on the raw index (``doc_bytes +
  tf_bytes`` and two width bytes a block);
* **identity**: every judged query at ``--k`` through both indexes with plain
  MaxScore (``profile_batch``): the top-k (internal doc ids and score bits)
  and the work counters must be equal, query by query;
* **time, round by round**: ``--rounds`` rounds, each running every timed
  query once through each index, one thread, timed inside Rust; version 2
  leads the even rounds and version 3 the odd ones. Per round, version 3's
  total time over version 2's; the median of that ratio over the rounds each
  format led is what the claims read (``ratio_by_first``);
* **time, inside each query** (``--paired-passes``): v2, v3, v3, v2 back to
  back for one query (v3, v2, v2, v3 for every other one, swapped on every
  pass), reported next to the rounds because the two designs can disagree on
  a small-cache machine (the arms evict each other's data).

The summary JSON and the raw per-round, per-query times (gzipped) are saved
after every phase and copied to ``SE_KEEP_DIR`` or ``OUT`` (the folder an
offload runner uploads), failed runs included.

``convert`` rewrites an existing version-2 file as version 3 beside it, for
an index that is in use (the source file is only read):

    uv run python -m search_engine.bench.packed_ab convert data/demo/bm25.idx \
        --dst /tmp/bm25.v3.idx --out packed_demo_file

It reports the two sizes and, unless ``--no-check``, writes the version-3
file back as version 2 and compares that with the source byte for byte
(SHA-256), which no query sample can show.

``score_claims`` scores ``claims_for_version_3`` of
``results/packed_postings_prediction.json`` from the runs' JSON, ``raw_path``
the one claim ``results/packed_v3_plan.json`` adds, and ``default_format``
applies the prediction's second decision rule. ``python -m
search_engine.bench.packed_ab outcome`` rewrites the computed keys of
``results/packed_v3_outcome.json`` from the committed runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex
from search_engine.beir import DATA_DIR, download, iter_corpus, judged_queries, split_for
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import disk, memory, phase
from search_engine.bench.util import RESULTS_DIR, machine

FORMATS = ("v2", "v3")
BLOCK = 128


def round_leaders(rounds: int) -> list[str]:
    """Which format runs first in each round: v2 on even rounds, v3 on odd."""
    return [FORMATS[r % 2] for r in range(rounds)]


def sizes(v2: InvertedIndex, v3: InvertedIndex, est: dict[str, Any], files: dict) -> dict[str, Any]:
    """Each file's bytes and sections, and the packed postings against the
    estimate made on the raw index."""
    s2, s3 = dict(v2.section_bytes()), dict(v3.section_bytes())
    blocks = est["blocks"]
    estimated = est["doc_bytes"] + est["tf_bytes"] + 2 * blocks
    packed = s3["packed_bytes"] + s3["packed_widths"]
    other3 = sum(b for n, b in s3.items() if not n.startswith("packed_"))
    return {
        "v2_file_bytes": files["v2"],
        "v3_file_bytes": files["v3"],
        "v3_over_v2": files["v3"] / files["v2"] if files["v2"] else 0.0,
        "v2_sections": s2,
        "v3_sections": s3,
        "blocks": blocks,
        "estimated_packed_bytes": estimated,
        "packed_bytes_and_widths": packed,
        "packed_minus_estimate": packed - estimated,
        "packed_starts_bytes": s3["packed_starts"],
        "raw_postings_bytes": s2["docs"] + s2["tfs"],
        "v3_other_bytes": other3,
        "v3_other_share": other3 / sum(s3.values()) if s3 else 0.0,
    }


def compare(a: list, b: list) -> dict[str, Any]:
    """Two ``profile_batch`` answers for the same queries: how many queries
    differ in their top-k (ids or score bits) and how many in their work
    counters, with the first few differing positions."""
    top = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x[0] != y[0]]
    work = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x[2] != y[2]]
    return {
        "queries": len(a),
        "top_k_mismatches": len(top),
        "work_mismatches": len(work),
        "first_top_k_mismatches": top[:5],
        "first_work_mismatches": work[:5],
    }


def timed_rounds(
    ixs: dict[str, InvertedIndex], texts: list[str], k: int, rounds: int
) -> dict[str, Any]:
    """Per round, each format's nanoseconds per query (in query order) and
    which format ran first."""
    leaders = round_leaders(rounds)
    ns: dict[str, list[list[int]]] = {f: [] for f in FORMATS}
    for lead in leaders:
        order = (lead, FORMATS[1 - FORMATS.index(lead)])
        for f in order:
            ns[f].append([t for _, t, _ in ixs[f].profile_batch(texts, k=k)])
    return {"leaders": leaders, "ns": ns}


def rounds_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Round totals per format, version 3 over version 2 per round, and the
    median of that ratio over the rounds each format led."""
    leaders = raw["leaders"]
    n = len(raw["ns"]["v2"][0]) if leaders else 0
    ms = {f: [sum(r) / 1e6 / max(n, 1) for r in raw["ns"][f]] for f in FORMATS}
    ratios = [b / a for a, b in zip(ms["v2"], ms["v3"], strict=True)]
    by_first = {
        f: statistics.median([x for x, lead in zip(ratios, leaders, strict=True) if lead == f])
        for f in FORMATS
        if f in leaders
    }
    out: dict[str, Any] = {
        "rounds": len(leaders),
        "queries": n,
        "leaders": leaders,
        "ms_per_query_by_round": ms,
        "ratio_by_round": ratios,
        "ratio_by_first": by_first,
        "ratio_median": statistics.median(ratios) if ratios else None,
    }
    for f in FORMATS:
        if ms[f]:
            out[f"{f}_ms_median"] = statistics.median(ms[f])
            # how much the format's own rounds vary: a baseline that moves
            # more than the other arm makes the per-round ratio follow it
            out[f"{f}_round_spread"] = max(ms[f]) / min(ms[f])
    # each query's fastest round per format: the ratio a quiet machine gives
    if leaders:
        best = {f: [min(col) for col in zip(*raw["ns"][f], strict=True)] for f in FORMATS}
        out["ratio_of_per_query_minimums"] = sum(best["v3"]) / sum(best["v2"])
    return out


def paired_times(
    ixs: dict[str, InvertedIndex], texts: list[str], k: int, passes: int
) -> dict[str, Any]:
    """Per pass and query, four times in the order they ran (v2, v3, v3, v2
    or v3, v2, v2, v3) and whether version 2 led."""
    out: dict[str, Any] = {"ns": [], "v2_first": []}
    for p in range(passes):
        ns_pass, first = [], []
        for j, q in enumerate(texts):
            v2_leads = (j + p) % 2 == 0
            seq = ("v2", "v3", "v3", "v2") if v2_leads else ("v3", "v2", "v2", "v3")
            ns_pass.append([ixs[f].profile_batch([q], k=k)[0][1] for f in seq])
            first.append(v2_leads)
        out["ns"].append(ns_pass)
        out["v2_first"].append(first)
    return out


def paired_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """The paired ratio (version 3's time over version 2's, each query timed
    in interleaved pairs): over all four runs, over each format's first run
    of a query, over the repeats, and by which format led; plus the median
    over queries of each query's own ratio."""
    tot = {f: 0 for f in FORMATS}
    first = {f: 0 for f in FORMATS}
    again = {f: 0 for f in FORMATS}
    by_lead = {True: {f: 0 for f in FORMATS}, False: {f: 0 for f in FORMATS}}
    per_query: list[float] = []
    n = 0
    for ns_pass, leads in zip(raw["ns"], raw["v2_first"], strict=True):
        for four, v2_leads in zip(ns_pass, leads, strict=True):
            seq = ("v2", "v3", "v3", "v2") if v2_leads else ("v3", "v2", "v2", "v3")
            q = {f: 0 for f in FORMATS}
            for i, (f, t) in enumerate(zip(seq, four, strict=True)):
                tot[f] += t
                q[f] += t
                (first if i < 2 else again)[f] += t
                by_lead[v2_leads][f] += t
            if q["v2"]:
                per_query.append(q["v3"] / q["v2"])
            n += 1

    def ratio(d: dict[str, int]) -> float | None:
        return d["v3"] / d["v2"] if d["v2"] else None

    return {
        "passes": len(raw["ns"]),
        "query_runs": n,
        "ratio": ratio(tot),
        "ratio_first_touch": ratio(first),
        "ratio_repeats": ratio(again),
        "ratio_v2_led": ratio(by_lead[True]),
        "ratio_v3_led": ratio(by_lead[False]),
        "median_per_query_ratio": statistics.median(per_query) if per_query else None,
        "v2_ms_per_query": tot["v2"] / 1e6 / (2 * n) if n else None,
        "v3_ms_per_query": tot["v3"] / 1e6 / (2 * n) if n else None,
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: Path, dst: Path, check: bool = True) -> dict[str, Any]:
    """Write the version-2 file ``src`` as version 3 at ``dst`` and report
    the sizes. With ``check``, also write ``dst`` back as version 2 (to a
    temporary file beside it) and compare its hash with the source's."""
    t0 = time.perf_counter()
    v2 = InvertedIndex.load(str(src))
    if v2.is_packed:
        raise SystemExit(f"{src} is already version 3")
    est = v2.packed_estimate(v2.block_size)
    v2.save(str(dst), packed=True)
    v3 = InvertedIndex.load(str(dst))
    files = {"v2": src.stat().st_size, "v3": dst.stat().st_size}
    out: dict[str, Any] = {
        "source": src.name,
        "docs": v2.num_docs,
        "terms": v2.num_terms,
        "postings": v2.num_postings,
        "block_size": v2.block_size,
        **sizes(v2, v3, est, files),
        "v3_is_mapped": v3.is_mapped,
        "v3_heap_bytes": v3.heap_bytes,
    }
    if check:
        back = dst.with_name(dst.name + ".back-to-v2")
        try:
            v3.save(str(back), packed=False)
            out["round_trip"] = {
                "source_sha256": sha256(src),
                "back_to_v2_sha256": sha256(back),
            }
            out["round_trip"]["identical"] = (
                out["round_trip"]["source_sha256"] == out["round_trip"]["back_to_v2_sha256"]
            )
        finally:
            back.unlink(missing_ok=True)
    out["seconds"] = time.perf_counter() - t0
    return out


# ---------------------------------------------------------------- scoring


def claim_values(nq: dict[str, Any], msmarco: dict[str, Any], demo: dict | None) -> dict[str, Any]:
    """The value each version-3 claim is about, read from the runs' JSON
    (None where a run does not hold it)."""
    runs = [nq, msmarco]
    ident = [r.get("identity") for r in runs]
    size = [r.get("size", {}).get("packed_minus_estimate") for r in runs]
    by_first = nq.get("rounds", {}).get("ratio_by_first", {})
    ratios = [by_first.get(f) for f in FORMATS]
    return {
        "v3_identical": (
            None if any(i is None for i in ident) else sum(i["top_k_mismatches"] for i in ident)
        ),
        "v3_size_is_the_estimate": None if any(s is None for s in size) else size,
        "v3_query_time": None if any(r is None for r in ratios) else ratios,
        "v3_not_much_slower": None if any(r is None for r in ratios) else max(ratios),
        "demo_file": demo.get("v3_over_v2") if demo else None,
        # the plan: a conversion that does not write back to the source's
        # bytes is not held, whatever its size
        "demo_round_trip": bool(demo.get("round_trip", {}).get("identical")) if demo else None,
    }


def claim_held(claim: dict[str, Any], value: Any) -> bool | None:
    """Whether ``value`` satisfies the claim: no mismatch, a zero difference
    on every corpus, or every value inside ``low``..``high``."""
    if value is None:
        return None
    cid = claim["id"]
    if cid == "v3_identical":
        return value == 0
    if cid == "v3_size_is_the_estimate":
        return all(v == 0 for v in value)
    values = value if isinstance(value, list) else [value]
    low, high = claim.get("low", float("-inf")), claim.get("high", float("inf"))
    return all(low <= v <= high for v in values)


def score_claims(
    prediction: dict[str, Any], nq: dict[str, Any], msmarco: dict[str, Any], demo: dict | None
) -> list[dict[str, Any]]:
    values = claim_values(nq, msmarco, demo)
    out = []
    for c in prediction["claims_for_version_3"]["claims"]:
        v = values[c["id"]]
        held = claim_held(c, v)
        if c["id"] == "demo_file" and held is not None:
            held = held and values["demo_round_trip"] is True
        out.append({**c, "value": v, "held": held})
    return out


#: the prediction's second rule: at most this, version 3 would be the default
DEFAULT_AT_MOST = 1.15


def default_format(ratio: float | None) -> dict[str, Any]:
    """The prediction's second decision rule, on the larger of the two
    round-by-round ratios: at most 1.15, save writes version 3 by default;
    up to 1.30, version 3 is opt-in; above, speed up the block decode."""
    if ratio is None:
        return {"ratio": None, "decision": None}
    if ratio <= DEFAULT_AT_MOST:
        decision = "version 3 by default"
    elif ratio <= 1.30:
        decision = "version 3 opt-in"
    else:
        decision = "speed up the block decode first"
    return {"ratio": ratio, "decision": decision}


def raw_path(plan: dict[str, Any], check: dict[str, Any] | None) -> dict[str, Any]:
    """The plan's claim about the raw path (the build at HEAD over the build
    on main, on the same version-2 file), scored from
    ``scripts/raw-path-check.sh``'s JSON: the median ratio over the pairs of
    processes must lie inside the claim's bounds, and both builds must have
    returned the same top-k."""
    claim = next(c for c in plan["claims"] if c["id"] == "raw_path_unchanged")
    if check is None:
        return {**claim, "value": None, "held": None}
    value = check["ratio_median"]
    held = check["same_top_k"] and claim["low"] <= value <= claim["high"]
    return {
        **claim,
        "value": value,
        "by_first": check["ratio_by_first"],
        "same_top_k": check["same_top_k"],
        "held": held,
    }


def repeat_values(
    nq: dict[str, Any] | None, msmarco: dict[str, Any] | None, check: dict[str, Any] | None
) -> dict[str, Any]:
    """The value each claim of ``results/packed_v3_repeat_plan.json`` is
    about, read from the repeat's three files (None where one is missing)."""

    def by_first(run: dict[str, Any] | None) -> list[float] | None:
        got = (run or {}).get("rounds", {}).get("ratio_by_first", {})
        return [got[f] for f in FORMATS] if set(got) == set(FORMATS) else None

    ident = [(r or {}).get("identity") for r in (nq, msmarco)]
    n, m = by_first(nq), by_first(msmarco)
    return {
        "raw_path_after_fix": check["ratio_median"] if check else None,
        "nq_v3_after_fix": max(n) if n else None,
        "nq_v3_after_fix_range": n,
        "msmarco_v3_after_fix": max(m) if m else None,
        "repeat_identical": (
            None
            if any(i is None for i in ident)
            else sum(i["top_k_mismatches"] + i["work_mismatches"] for i in ident)
        ),
    }


def score_repeat(
    plan: dict[str, Any],
    nq: dict[str, Any] | None,
    msmarco: dict[str, Any] | None,
    check: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """The repeat plan's claims scored: a count that must be 0, or every
    value inside ``low``..``high``; the raw-path claim also needs the same
    top-k from both builds."""
    values = repeat_values(nq, msmarco, check)
    out = []
    for c in plan["claims"]:
        v = values[c["id"]]
        if v is None:
            held = None
        elif c["id"] == "repeat_identical":
            held = v == 0
        else:
            vs = v if isinstance(v, list) else [v]
            low, high = c.get("low", float("-inf")), c.get("high", float("inf"))
            held = all(low <= x <= high for x in vs)
            if c["id"] == "raw_path_after_fix":
                held = held and check["same_top_k"] is True
        out.append({**c, "value": v, "held": held})
    return out


def score_fix_check(
    plan: dict[str, Any], on_v3: dict[str, Any] | None, on_v2: dict[str, Any] | None
) -> dict[str, Any]:
    """``results/packed_v3_fix_check_plan.json`` scored: the build with
    ``evaluate`` out of line over the build before it, on the version-3 file
    and on the version-2 file of one runner; and what version 3 costs over
    version 2 with each build there (median ms per query of a build's four
    processes on one file over the same on the other)."""
    checks = {"fix_on_packed_path": on_v3, "fix_on_raw_path": on_v2}
    claims = []
    for c in plan["claims"]:
        check = checks[c["id"]]
        if check is None:
            claims.append({**c, "value": None, "held": None})
            continue
        v = check["ratio_median"]
        low, high = c.get("low", float("-inf")), c.get("high", float("inf"))
        held = low <= v <= high and check["same_top_k"] is True
        claims.append({**c, "value": v, "by_first": check["ratio_by_first"], "held": held})

    def ms(check: dict[str, Any], arm: str) -> float:
        xs = sorted(p[f"{arm}_ms"] for p in check["pairs"])
        return (xs[1] + xs[2]) / 2

    both = on_v3 is not None and on_v2 is not None
    return {
        "plan": "results/packed_v3_fix_check_plan.json",
        "runs": {"on_v3": "results/fix_check_v3.json", "on_v2": "results/fix_check_v2.json"},
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "of": len(claims),
        "v3_over_v2_by_build": (
            {arm: ms(on_v3, arm) / ms(on_v2, arm) for arm in ("base", "new")} if both else None
        ),
        "cpu": on_v3["machine"]["cpu"] if on_v3 else None,
    }


def repeat_outcome(
    plan: dict[str, Any],
    nq: dict[str, Any] | None,
    msmarco: dict[str, Any] | None,
    check: dict[str, Any] | None,
) -> dict[str, Any]:
    """The outcome's ``repeat`` key: the repeat plan's claims scored from the
    runs at the commit that holds the fix."""
    claims = score_repeat(plan, nq, msmarco, check)
    return {
        "plan": "results/packed_v3_repeat_plan.json",
        "runs": {
            "nq": "results/packed_ab_nq_repeat.json",
            "msmarco": "results/packed_ab_msmarco_repeat.json",
            "raw_path": "results/raw_path_check_repeat.json",
        },
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "of": len(claims),
    }


def outcome(
    prediction: dict[str, Any],
    plan: dict[str, Any],
    nq: dict[str, Any],
    msmarco: dict[str, Any],
    demo: dict[str, Any] | None,
    check: dict[str, Any] | None,
) -> dict[str, Any]:
    """What ``results/packed_v3_outcome.json`` holds: the five version-3
    claims and the plan's raw-path claim scored from the runs, and the
    default-format rule.

    The rule compares version 3 with version 2's query time. If the raw path
    itself got slower at HEAD (the raw-path ratio above the claim's upper
    bound), the rule reads version 3 against the raw path as it was on main:
    the round-by-round ratio times the raw-path ratio. Otherwise it reads the
    round-by-round ratio as measured."""
    claims = score_claims(prediction, nq, msmarco, demo)
    raw = raw_path(plan, check)
    claims.append(raw)
    by_first = nq.get("rounds", {}).get("ratio_by_first", {})
    measured = max(by_first.values()) if set(by_first) == set(FORMATS) else None
    slower = raw["value"] is not None and raw["value"] > raw["high"]
    against_main = measured * raw["value"] if measured is not None and slower else measured
    work = [r.get("identity", {}).get("work_mismatches") for r in (nq, msmarco)]
    return {
        "prediction": "results/packed_postings_prediction.json",
        "plan": "results/packed_v3_plan.json",
        "runs": {
            "nq": "results/packed_ab_nq.json",
            "msmarco": "results/packed_ab_msmarco.json",
            "demo": "results/packed_demo_file.json",
            "raw_path": "results/raw_path_check.json",
        },
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "of": len(claims),
        "work_mismatches": None if any(w is None for w in work) else sum(work),
        "default_format": {
            "measured_ratio": measured,
            "raw_path_ratio": raw["value"],
            "raw_path_slower_than_the_bound": slower,
            **default_format(against_main),
        },
    }


# -------------------------------------------------------------------- run


def run(args: argparse.Namespace) -> int:
    d = download(args.dataset, args.data_root)
    index_dir = args.index_dir or args.data_root.parent / "packed_ab"
    index_dir.mkdir(parents=True, exist_ok=True)
    paths = {f: index_dir / f"{args.dataset}.{f}.idx" for f in FORMATS}
    watched = [Path(args.data_root), index_dir]
    payload: dict[str, Any] = {
        "bench": "packed_ab",
        "dataset": args.dataset,
        "params": {"k1": args.k1, "b": args.b, "block_size": BLOCK, "k": args.k},
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "machine": machine(),
        "disk": {"at_start": disk(watched)},
        "phases": {},
        "phase": "start",
    }
    keep(args.out, payload)

    # --- build once, save both formats, drop the built index ---
    def build() -> dict[str, Any]:
        ix = InvertedIndex(k1=args.k1, b=args.b)
        n = 0
        for doc_id, text in iter_corpus(d):
            ix.add(doc_id, text)
            n += 1
            if args.limit and n >= args.limit:
                break
        ix.build()
        est = ix.packed_estimate(BLOCK)
        t = time.perf_counter()
        ix.save(str(paths["v2"]), packed=False)
        save2 = time.perf_counter() - t
        t = time.perf_counter()
        ix.save(str(paths["v3"]), packed=True)
        return {"docs": n, "est": est, "save_v2_s": save2, "save_v3_s": time.perf_counter() - t}

    built, payload["phases"]["build_and_save"] = phase(build)
    est = built.pop("est")
    payload["build"] = built
    payload["estimate"] = {k: v for k, v in est.items() if not k.endswith("_hist")}
    payload["disk"]["after_save"] = disk(watched)
    payload["phase"] = "saved"
    keep(args.out, payload)

    # --- load both, memory-mapped ---
    ixs: dict[str, InvertedIndex] = {}
    for f in FORMATS:
        ixs[f], payload["phases"][f"load_{f}"] = phase(
            lambda f=f: InvertedIndex.load(str(paths[f]), k1=args.k1, b=args.b)
        )
        payload["phases"][f"load_{f}"].update(
            is_mapped=ixs[f].is_mapped, is_packed=ixs[f].is_packed, heap_bytes=ixs[f].heap_bytes
        )
    files = {f: paths[f].stat().st_size for f in FORMATS}
    payload["size"] = sizes(ixs["v2"], ixs["v3"], est, files)
    payload["phase"] = "loaded"
    keep(args.out, payload)

    # --- identity: every judged query, both formats ---
    split = split_for(args.dataset)
    queries, _ = judged_queries(d, split)
    qids = sorted(queries)
    texts = [queries[q] for q in qids]
    answers = {f: ixs[f].profile_batch(texts, k=args.k) for f in FORMATS}
    payload["identity"] = {"split": split, "k": args.k, **compare(answers["v2"], answers["v3"])}
    payload["phase"] = "identity"
    keep(args.out, payload)
    del answers

    # --- time ---
    timed = list(range(len(texts)))
    if args.max_queries and len(timed) > args.max_queries:
        timed = sorted(random.Random(args.seed).sample(timed, args.max_queries))
    tq = [texts[i] for i in timed]
    raw: dict[str, Any] = {"timed_qids": [qids[i] for i in timed]}
    payload["memory_before_timing"] = memory()
    raw["rounds"] = timed_rounds(ixs, tq, args.k, args.rounds)
    payload["rounds"] = rounds_summary(raw["rounds"])
    payload["phase"] = "rounds"
    keep(args.out, payload, raw)
    if args.paired_passes:
        raw["paired"] = paired_times(ixs, tq, args.k, args.paired_passes)
        payload["paired"] = paired_summary(raw["paired"])
    payload["default_format"] = default_format(
        max(payload["rounds"]["ratio_by_first"].values(), default=None)
    )
    payload["disk"]["at_end"] = disk(watched)
    payload["phase"] = "done"
    keep(args.out, payload, raw)

    r, s, i = payload["rounds"], payload["size"], payload["identity"]
    print(
        f"{args.dataset}: v3 file {s['v3_over_v2']:.3f} of v2; packed minus estimate "
        f"{s['packed_minus_estimate']} bytes; top-k mismatches {i['top_k_mismatches']} "
        f"of {i['queries']}; v3/v2 time by first {r['ratio_by_first']}"
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "dataset", help="a BEIR dataset name (nq, msmarco, ...), 'convert' or 'outcome'"
    )
    ap.add_argument("src", nargs="?", type=Path, help="convert: the version-2 file to read")
    ap.add_argument("--dst", type=Path, help="convert: where to write the version-3 file")
    ap.add_argument("--no-check", action="store_true", help="convert: skip the round trip")
    ap.add_argument("--out", help="results/<out>.json")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument(
        "--index-dir", type=Path, default=None, help="default: <data-root>/../packed_ab"
    )
    ap.add_argument("--limit", type=int, default=0, help="index only the first N documents")
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--paired-passes", type=int, default=2)
    ap.add_argument("--max-queries", type=int, default=0, help="time a seeded sample (0 = all)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.dataset == "outcome":
        # score the committed runs; the prose keys of an existing outcome are kept

        def read(name: str) -> dict[str, Any] | None:
            path = RESULTS_DIR / f"{name}.json"
            return json.loads(path.read_text()) if path.exists() else None

        out = outcome(
            read("packed_postings_prediction"),
            read("packed_v3_plan"),
            read("packed_ab_nq") or {},
            read("packed_ab_msmarco") or {},
            read("packed_demo_file"),
            read("raw_path_check"),
        )
        repeat_plan = read("packed_v3_repeat_plan")
        if repeat_plan is not None:
            out["repeat"] = repeat_outcome(
                repeat_plan,
                read("packed_ab_nq_repeat"),
                read("packed_ab_msmarco_repeat"),
                read("raw_path_check_repeat"),
            )
        fix_plan = read("packed_v3_fix_check_plan")
        if fix_plan is not None:
            out["fix_check"] = score_fix_check(fix_plan, read("fix_check_v3"), read("fix_check_v2"))
        path = RESULTS_DIR / "packed_v3_outcome.json"
        if path.exists():
            out.update({k: v for k, v in json.loads(path.read_text()).items() if k not in out})
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{out['held']} of {out['of']} held; missed {out['missed']}; {out['default_format']}")
        return
    if args.dataset == "convert":
        if not args.src or not args.dst or not args.out:
            ap.error("convert needs the source file, --dst and --out")
        payload = {
            "bench": "packed_ab convert",
            "machine": machine(),
            **convert(args.src, args.dst, check=not args.no_check),
        }
        keep(args.out, {**payload, "phase": "done"})
        print(
            f"{args.src.name}: {payload['v2_file_bytes']} -> {payload['v3_file_bytes']} bytes "
            f"({payload['v3_over_v2']:.3f}); round trip {payload.get('round_trip')}"
        )
        return
    if not args.out:
        ap.error("--out is required")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
