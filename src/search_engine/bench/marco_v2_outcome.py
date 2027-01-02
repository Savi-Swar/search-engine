"""Score the MS MARCO v2 runs against their predictions.

    uv run python -m search_engine.bench.marco_v2_outcome        # the 50M prefix
    uv run python -m search_engine.bench.marco_v2_outcome full   # the whole collection
    uv run python -m search_engine.bench.marco_v2_outcome ties   # its rerun with the arms
    uv run python -m search_engine.bench.marco_v2_outcome norms --cleared-head SHA
        # the arms with PR 148's norms

reads ``results/<name>_prediction.json`` and ``results/<name>.json``
(``marco_v2_scale``, ``marco_v2_full`` or ``marco_v2_ties``) and writes the computed part of
``results/<name>_outcome.json``, keeping the notes written by hand in an
existing file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shlex
import sys
from collections.abc import Callable
from typing import Any

from search_engine.bench.parts_build import GIB, growth
from search_engine.bench.wiki_outcome import RESULTS, claim_held, next_size

COMPUTED = (
    "claims",
    "held",
    "of",
    "missed",
    "not_scored",
    "values",
    "reported",
    "cpu",
    "next_size",
)


def values(run: dict[str, Any]) -> dict[str, Any]:
    """What the claims are about, from one whole run of ``bench.marco_v2_scale``.
    A memory value is None where the run could not measure it (a part's peak
    needs the kernel's mark reset between parts; the merge's anonymous memory
    is read only on Linux)."""
    b, ix, parts, r = run["build_summary"], run["index"], run["parts"], run["retrieval"]
    own = bool(parts) and all(p.get("peak_is_part") for p in parts)
    anon = b.get("merge_anon_peak_bytes")
    return {
        "whole": run.get("phase") == "done" and ix["docs"] == run.get("limit"),
        "passages": ix["docs"],
        "dev_kept": r["dev"]["kept"],
        "dev2_kept": r["dev2"]["kept"],
        "postings": ix["postings"],
        "file_gb": ix["file_bytes"] / 1e9,
        "part_peak_gib": b["part_peak_rss_bytes"] / GIB if own else None,
        "growth": growth(parts),
        "merge_anon_gib": None if anon is None else anon / GIB,
        "build_peak_gib": b["peak_rss_bytes"] / GIB if own else None,
        "build_s": b["add_build_save_s"],
        "dev_mrr100": r["dev"]["rr100"],
        "dev_r1000": r["dev"]["r1000"],
        "query_ms_k10": run["query_time"]["k10"]["mean_ms_median"],
    }


def full_values(run: dict[str, Any]) -> dict[str, Any]:
    """``values`` and what the whole-collection prediction
    (results/marco_v2_full_prediction.json) also reads."""
    b, r = run["build_summary"], run["retrieval"]
    return {
        **values(run),
        "dev_r100": r["dev"]["r100"],
        "dev2_mrr100": r["dev2"]["rr100"],
        "dev2_r100": r["dev2"]["r100"],
        "dev2_r1000": r["dev2"]["r1000"],
        "merge_s": b["merge_s"],
        "merge_low_available_gib": low_available(run),
        "disk_free_after_merge_gb": free_after_merge(run),
    }


def low_available(run: dict[str, Any]) -> float | None:
    """The machine's least available memory sampled during the merge, in GiB
    (runs before the sampler read /proc/meminfo have none)."""
    v = run["phases"]["merge"].get("sampled_low_mem_available_bytes")
    return None if v is None else v / GIB


def free_after_merge(run: dict[str, Any]) -> float | None:
    """Free bytes on the runner's root file system after the merge, in GB."""
    v = run["disk"].get("after_merge", {}).get("paths", {}).get("/", {}).get("free_bytes")
    return None if v is None else v / 1e9


def held(c: dict[str, Any], value: float | None) -> bool | None:
    """As ``claim_held``, except that a claim worded 'is above' its low end
    needs the value strictly above it."""
    ok = claim_held(c, value)
    if ok and "is above" in c["claim"]:
        return bool(value is not None and value > c["low"])
    return ok


def score(
    prediction: dict[str, Any],
    run: dict[str, Any],
    read: Callable[[dict[str, Any]], dict[str, Any]] = values,
) -> list[dict[str, Any]]:
    v = read(run)
    return [{**c, "value": v[c["id"]], "held": held(c, v[c["id"]])} for c in prediction["claims"]]


def rank_correlation(xs: list[float]) -> float:
    """Spearman's correlation of a series with its own order (ties share a rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in order[i : j + 1]:
            ranks[k] = (i + j) / 2
        i = j + 1
    n = len(xs)
    m = (n - 1) / 2
    num = sum((r - m) * (i - m) for i, r in enumerate(ranks))
    den = (sum((r - m) ** 2 for r in ranks) * sum((i - m) ** 2 for i in range(n))) ** 0.5
    return num / den if den else 0.0


def thirds(xs: list[float]) -> list[list[float]]:
    """Three runs in order; the last takes the remainder (33, 33, 34 of 100)."""
    n = len(xs) // 3
    return [xs[:n], xs[n : 2 * n], xs[2 * n :]]


def series(parts: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """A per-part reading in GiB: first, largest and where, the thirds'
    means and rank correlations, and the correlation over all parts."""
    xs = [p[key] / GIB for p in parts]
    cut = thirds(xs)
    top = max(range(len(xs)), key=lambda i: xs[i])
    return {
        "parts": len(xs),
        "first_gib": xs[0],
        "largest_gib": xs[top],
        "largest_part": parts[top]["part"],
        "thirds_sizes": [len(c) for c in cut],
        "thirds_mean_gib": [sum(c) / len(c) for c in cut],
        "thirds_rank_correlation": [rank_correlation(c) for c in cut],
        "rank_correlation": rank_correlation(xs),
    }


def reported(run: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    """Readings the prediction lists as reported, not scored."""
    parts, b, r = run["parts"], run["build_summary"], run["retrieval"]
    ref = prediction["reference"]
    return {
        "part_peaks": series(parts, "peak_rss_bytes"),
        "held_after_part": series(parts, "anon_bytes"),
        "merge_added_gib": (b["merge_anon_peak_bytes"] - parts[-1]["anon_bytes"]) / GIB,
        "held_after_last_part_gib": parts[-1]["anon_bytes"] / GIB,
        "files_used": sum(1 for n in run["corpus"]["passages_by_file"].values() if n),
        "fetched_during_build": len(run["corpus"]["fetched_during_build"]),
        "fetch_gb": run["corpus"]["prefetched_gz_bytes"] / 1e9,
        "fetch_s": run["corpus"]["download_s"],
        "over_reference": {
            s: {
                m: r[s][key] / ref[s][m]
                for m, key in (("mrr100", "rr100"), ("r100", "r100"), ("r1000", "r1000"))
            }
            for s in ("dev", "dev2")
        },
    }


def full_reported(run: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    """``reported`` and what the whole-collection prediction also lists as
    reported, not scored. The merge's anonymous memory is resident memory: a
    page swapped out is not in it, so its peak plus the swap's peak bounds what
    the merge held (the two peaks were sampled apart, so it is a bound)."""
    b, m, r = run["build_summary"], run["phases"]["merge"], run["retrieval"]
    ref = prediction["reference"]
    stages = ("start", "after_download", "after_parts", "after_merge", "end")
    return {
        **reported(run, prediction),
        "below_reference": {
            s: {
                m_: ref[s][m_] - r[s][key]
                for m_, key in (("mrr100", "rr100"), ("r100", "r100"), ("r1000", "r1000"))
            }
            for s in ("dev", "dev2")
        },
        "queries_reordered_by_ties": {
            s: r[s]["queries_reordered_by_ties"] for s in ("dev", "dev2")
        },
        "queries_with_fewer_hits": {s: r[s]["queries_with_fewer_hits"] for s in ("dev", "dev2")},
        "query_ms_k100": run["query_time"]["k100"]["mean_ms_median"],
        "parts_s": b["parts_s"],
        "parts_gb": b["parts_bytes"] / 1e9,
        "build_peak_gib": b["peak_rss_bytes"] / GIB,
        "machine_memory_gib": run["machine"]["memory_gb"],
        "merge_swap_peak_gib": m["sampled_peak_swap_bytes"] / GIB,
        "merge_low_swap_free_gib": m["sampled_low_swap_free_bytes"] / GIB,
        "merge_anon_plus_swap_bound_gib": (
            b["merge_anon_peak_bytes"] + m["sampled_peak_swap_bytes"]
        )
        / GIB,
        "merge_anon_bytes_per_doc": b["merge_anon_peak_bytes"] / run["index"]["docs"],
        "disk_free_gb": {s: run["disk"][s]["paths"]["/"]["free_bytes"] / 1e9 for s in stages},
    }


def outcome(prediction: dict[str, Any], run: dict[str, Any], full: bool = False) -> dict[str, Any]:
    if not values(run)["whole"]:
        raise ValueError("the run is not whole: its phase is not done, or it has too few passages")
    read = full_values if full else values
    claims = score(prediction, run, read)
    return {
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "values": read(run),
        "reported": (full_reported if full else reported)(run, prediction),
        "cpu": run["machine"]["cpu"],
        "next_size": None if full else next_size(prediction["next_size_rule"], run),
    }


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["norms"]:
        norms_main(args[1:])
        return
    if args not in ([], ["full"], ["ties"]):
        raise SystemExit("usage: marco_v2_outcome [full | ties | norms --cleared-head SHA]")
    which = args[0] if args else ""
    name = {"": "marco_v2_scale", "full": "marco_v2_full", "ties": "marco_v2_ties"}[which]
    prediction = json.loads((RESULTS / f"{name}_prediction.json").read_text())
    run = json.loads((RESULTS / f"{name}.json").read_text())
    path = RESULTS / f"{name}_outcome.json"
    notes = json.loads(path.read_text()) if path.exists() else {}
    if which == "ties":
        with gzip.open(RESULTS / f"{name}_raw.json.gz") as f:
            raw = json.loads(f.read())
        computed = ties_outcome(prediction, run, raw)
        out = {**computed, **{k: v for k, v in notes.items() if k not in computed}}
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        print(f"{out['held']} of {out['of']} held; missed {out['missed']}")
        return
    out = {
        **outcome(prediction, run, which == "full"),
        **{k: v for k, v in notes.items() if k not in COMPUTED},
    }
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    nxt = out["next_size"]["go"] if out["next_size"] else "none"
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}; next {nxt}")


def arm_claim(claim_id: str) -> tuple[str, str, str]:
    """``exact_anserini_dev2_mrr100`` -> (``exact_anserini``, ``dev2``, ``mrr100``)."""
    norms, order, name, kind = claim_id.split("_")
    return f"{norms}_{order}", name, kind


def score_ties(prediction: dict[str, Any], run: dict[str, Any]) -> list[dict[str, Any]]:
    """The tie-order and norms prediction (results/marco_v2_ties_prediction.json)
    scored on a run of ``bench.marco_v2_scale --arms``."""
    arms = run["arms"]
    out = []
    for c in prediction["claims"]:
        arm, name, kind = arm_claim(c["id"])
        key = "r1000" if kind == "r1000" else "rr100"
        value = arms[arm][name][key]
        if kind == "above":
            ok: bool | None = value > arms[c["low_arm"]][name]["rr100"]
        elif kind == "shift":
            ok = abs(value - arms[c["near_arm"]][name]["rr100"]) <= c["tolerance"]
        else:
            ok = claim_held(c, value)
        out.append({**c, "value": value, "held": ok})
    return out


PAIRS = (
    ("exact_trec", "exact_anserini"),
    ("exact_trec", "lucene_trec"),
    ("exact_anserini", "lucene_anserini"),
    ("exact_trec", "lucene_anserini"),
)


def ties_values(prediction: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """Each arm's metrics on each set, how far its MRR@100 is under Anserini's,
    and the share of the exact_trec arm's gap to Anserini that the arm closes."""
    ref = prediction["reference"]
    base = run["arms"]["exact_trec"]
    out: dict[str, Any] = {}
    for arm, sets in run["arms"].items():
        for name, m in sets.items():
            gap = ref[name]["mrr100"] - base[name]["rr100"]
            out.setdefault(arm, {})[name] = {
                "queries": m["kept"],
                "mrr100": m["rr100"],
                "r100": m["r100"],
                "r1000": m["r1000"],
                "mrr100_under_reference": ref[name]["mrr100"] - m["rr100"],
                "r1000_minus_reference": m["r1000"] - ref[name]["r1000"],
                "share_of_gap_closed": (m["rr100"] - base[name]["rr100"]) / gap,
            }
    return out


def ties_changed(raw: dict[str, Any]) -> dict[str, Any]:
    """Per set and pair of arms, the queries whose reciprocal rank (in the
    first 100) goes up, down or stays from the first arm to the second."""
    out: dict[str, Any] = {}
    for name in ("dev", "dev2"):
        for a, b in PAIRS:
            xs, ys = raw["arms"][a][name]["rr100"], raw["arms"][b][name]["rr100"]
            up = sum(y > x for x, y in zip(xs, ys, strict=True))
            down = sum(y < x for x, y in zip(xs, ys, strict=True))
            out.setdefault(name, {})[f"{a}->{b}"] = {
                "up": up,
                "down": down,
                "same": len(xs) - up - down,
            }
    return out


def resort_check(raw: dict[str, Any], k1: float) -> dict[str, Any]:
    """Whether the kept hits are enough to re-sort a query without a rebuild,
    checked without the judgments (which the results do not hold): for each
    query with a judged passage in trec_eval's first 100, the passage at that
    rank of the kept hits in trec_eval's order is judged; re-sorted into
    Anserini's order, its rank must give the reciprocal rank the run measured
    in that arm, or a higher one if another judged passage came first."""
    from search_engine.bench.tie_orders import anserini_order
    from search_engine.evaluation import trec_order

    out: dict[str, Any] = {}
    for norms in ("exact", "lucene"):
        for name in ("dev", "dev2"):
            hits = raw["hits"][norms][name]
            trec = raw["arms"][f"{norms}_trec"][name]["rr100"]
            ans = raw["arms"][f"{norms}_anserini"][name]["rr100"]
            checked = equal = 0
            for i, (pids, scores) in enumerate(zip(hits["pid"], hits["score"], strict=True)):
                if trec[i] == 0:
                    continue
                kept = list(zip(pids, scores, strict=True))
                judged = [p for p, _s in trec_order(kept)][round(1 / trec[i]) - 1]
                rank = [p for p, _s in anserini_order(kept, k1)].index(judged) + 1
                checked += 1
                equal += abs((1 / rank if rank <= 100 else 0.0) - ans[i]) < 1e-12
            out.setdefault(norms, {})[name] = {"queries": checked, "same_reciprocal_rank": equal}
    return out


def kept_hits_summary(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for norms in ("exact", "lucene"):
        for name in ("dev", "dev2"):
            lens = [len(p) for p in raw["hits"][norms][name]["pid"]]
            out.setdefault(norms, {})[name] = {
                "queries": len(lens),
                "mean": sum(lens) / len(lens),
                "min": min(lens),
                "max": max(lens),
            }
    return out


def ties_outcome(
    prediction: dict[str, Any], run: dict[str, Any], raw: dict[str, Any]
) -> dict[str, Any]:
    """The computed part of results/marco_v2_ties_outcome.json."""
    if run["phase"] != "done" or "arms" not in run:
        raise ValueError("the run did not finish its arms")
    claims = score_ties(prediction, run)
    full = json.loads((RESULTS / "marco_v2_full.json").read_text())
    return {
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "values": ties_values(prediction, run),
        "changed": ties_changed(raw),
        "resort_check": resort_check(raw, run["bm25"]["k1"]),
        "kept_hits": kept_hits_summary(raw),
        # no hash of either index file was kept: this compares what was recorded
        "same_index_sizes_as_full_run": {
            k: run["index"][k] == full["index"][k]
            for k in ("docs", "terms", "postings", "blocks", "total_len", "file_bytes", "sections")
        },
        "build_s": run["build_summary"]["add_build_save_s"],
        "peak_gib": run["build_summary"]["peak_rss_bytes"] / GIB,
        "search_s": {k: v["wall_s"] for k, v in run["phases"].items() if k.startswith("search_")},
        "cpu": run["machine"]["cpu"],
        "full_run_cpu": full["machine"]["cpu"],
    }


# ---------------------------------------------------------------- the norm rerun

NORMS = "marco_v2_norms"
NORM_ARMS = ("lucene_trec", "lucene_anserini")
ROUNDS = 0.00005


def norm_claim_held(c: dict[str, Any], arms: dict[str, Any]) -> tuple[float, bool]:
    """One claim of results/marco_v2_norms_prediction.json on a run's arms."""
    value = arms[c["arm"]][c["set"]][c["metric"]]
    test = c["test"]
    if test == "equal":
        return value, value == c["is"]
    if test == "near":
        return value, abs(value - c["reference"]) <= c["tolerance"]
    if test == "near_arm":
        return value, abs(value - arms[c["near_arm"]][c["set"]][c["metric"]]) <= c["tolerance"]
    if test == "rounds":
        return value, abs(value - c["reference"]) < ROUNDS
    raise ValueError(f"unknown test {test!r} in claim {c['id']}")


def norms_validity(
    prediction: dict[str, Any], run: dict[str, Any], cleared_head: str
) -> dict[str, Any]:
    """Whether the run counts: finished, the frozen command's arguments, at
    the cleared head with a clean tree."""
    if not re.fullmatch(r"[0-9a-f]{40}", cleared_head):
        raise ValueError("--cleared-head must be a full 40-character lowercase SHA")
    frozen = shlex.split(
        prediction["command"].split(" -m search_engine.bench.marco_v2_scale ", 1)[1]
    )
    problems = []
    if run.get("phase") != "done" or "arms" not in run:
        problems.append("the run did not finish its arms")
    if run.get("argv") != frozen:
        problems.append(f"argv {run.get('argv')} is not the frozen command's {frozen}")
    if run.get("commit") != cleared_head:
        problems.append(f"commit {run.get('commit')} is not the cleared head {cleared_head}")
    if run.get("commit_dirty") is not False:
        problems.append(f"commit_dirty is {run.get('commit_dirty')}, not false")
    return {"valid": not problems, "problems": problems, "cleared_head": cleared_head}


def norms_outcome(
    prediction: dict[str, Any], run: dict[str, Any], ties: dict[str, Any], cleared_head: str
) -> dict[str, Any]:
    """The computed part of results/marco_v2_norms_outcome.json. A run that
    does not count scores nothing."""
    validity = norms_validity(prediction, run, cleared_head)
    if not validity["valid"]:
        return {
            "validity": validity,
            "counts": False,
            "claims": [],
            "held": 0,
            "of": 0,
            "missed": [],
        }
    claims = []
    for c in prediction["claims"]:
        value, ok = norm_claim_held(c, run["arms"])
        claims.append({**c, "value": value, "held": ok})
    by_id = {c["id"]: c for c in claims}
    row = prediction["row"]
    ref = prediction["reference"]
    return {
        "validity": validity,
        "counts": True,
        "claims": claims,
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "row_decision": {"name": row["name"], "met": all(by_id[i]["held"] for i in row["met_if"])},
        "values": {
            arm: {
                s: {
                    "mrr100": m["rr100"],
                    "r100": m["r100"],
                    "r1000": m["r1000"],
                    "mrr100_minus_reference": m["rr100"] - ref[s]["mrr100"],
                    "r1000_minus_reference": m["r1000"] - ref[s]["r1000"],
                }
                for s, m in sets.items()
            }
            for arm, sets in run["arms"].items()
        },
        "norm_arms_moved": {
            arm: {
                s: run["arms"][arm][s]["rr100"] - ties["arms"][arm][s]["rr100"]
                for s in ("dev", "dev2")
            }
            for arm in NORM_ARMS
        },
        "build_s": run["build_summary"]["add_build_save_s"],
        "peak_gib": run["build_summary"]["peak_rss_bytes"] / GIB,
        "cpu": run["machine"]["cpu"],
    }


def norms_main(args: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="marco_v2_outcome norms")
    ap.add_argument("--cleared-head", required=True)
    ns = ap.parse_args(args)
    prediction = json.loads((RESULTS / f"{NORMS}_prediction.json").read_text())
    run = json.loads((RESULTS / f"{NORMS}.json").read_text())
    ties = json.loads((RESULTS / "marco_v2_ties.json").read_text())
    path = RESULTS / f"{NORMS}_outcome.json"
    notes = json.loads(path.read_text()) if path.exists() else {}
    computed = norms_outcome(prediction, run, ties, ns.cleared_head)
    out = {**computed, **{k: v for k, v in notes.items() if k not in computed}}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"counts {out['counts']}; {out['held']} of {out['of']} held; missed {out['missed']}")


if __name__ == "__main__":
    main()
