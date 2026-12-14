"""Score the bounded-memory build (``search_engine.parts``) against its plan.

``scripts/parts-build-check.sh`` builds a corpus twice on one machine, in one
go and in parts, and compares the two files. This module reads the three JSON
files of each corpus's check, computes the values the plan's claims are about,
and writes ``results/parts_build_outcome.json``.

    uv run python -m search_engine.bench.parts_build outcome
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from search_engine.bench.index_scale import claim_held
from search_engine.bench.util import RESULTS_DIR

DATASETS = ("nq", "msmarco")
QUALITY = ("queries", "depth", "mrr@10", "mrr@10_trec_ties", "ndcg@10", "recall@1000")
GIB = 2**30
WIKI_PASSAGES = 21_015_324


def growth(parts: list[dict[str, Any]]) -> float | None:
    """The largest peak of a later part over the first part's, over the parts
    as large as the first (a short last part is left out). None with fewer
    than two such parts or where the peak is not each part's own."""
    full = [p for p in parts if p["docs"] == parts[0]["docs"]] if parts else []
    if len(full) < 2 or not all(p.get("peak_is_part") for p in full):
        return None
    return max(p["peak_rss_bytes"] for p in full[1:]) / full[0]["peak_rss_bytes"]


def part_sizes_known(parts: list[dict[str, Any]]) -> bool:
    """Whether each part's ``file_bytes`` is its file's size. The check's
    first runs (2026-12-14) wrote the process's file-backed resident memory
    over it, the two sharing a name; a run with the memory readings of Linux
    (``anon_bytes``) and no ``rss_file_bytes`` is one of those."""
    return not any("anon_bytes" in p and "rss_file_bytes" not in p for p in parts)


def quality_same(parts: dict[str, Any], one_go: dict[str, Any]) -> bool | None:
    """Whether the merged file's quality run gave exactly the numbers of the
    committed one-build run, with exact lengths and with Lucene's norms."""
    if "quality" not in parts:
        return None
    return all(
        parts["quality"][norms][key] == one_go["quality"][norms][key]
        for norms in ("exact_lengths", "lucene_norms")
        for key in QUALITY
    )


def values(one: dict[str, Any], parts: dict[str, Any], committed: dict[str, Any]) -> dict[str, Any]:
    """The values of one corpus's claims, keyed by the claim id without its
    corpus suffix. ``one`` and ``parts`` are the check's two builds on one
    machine; ``committed`` is the one-build run already in ``results/``."""
    a, b = one["build_summary"], parts["build_summary"]
    anon = b["merge_anon_peak_bytes"]
    whole = [
        parts["phase"] == "done",
        one["phase"] == "done",
        parts["index"]["docs"] == committed["index"]["docs"],
        parts["index"]["postings"] == committed["index"]["postings"],
    ]
    return {
        "whole": all(whole),
        "identical": parts["same_as"]["identical"],
        "quality_same": quality_same(parts, committed),
        "part_peak_gib": b["part_peak_rss_bytes"] / GIB,
        "merge_anon_gib": None if anon is None else anon / GIB,
        "peak_over_one_build": b["peak_rss_bytes"] / a["peak_rss_bytes"],
        "growth": growth(parts["parts"]),
        "time_over_one_build": b["add_build_save_s"] / a["add_build_save_s"],
        "parts_over_file": b["parts_bytes"] / parts["index"]["file_bytes"]
        if part_sizes_known(parts["parts"])
        else None,
    }


def score(plan: dict[str, Any], runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every claim of the plan with its value and whether it held. A claim's
    id ends in its corpus (``growth_msmarco``); ``runs[corpus]`` holds that
    corpus's ``one``, ``parts`` and ``committed`` JSON. A claim with ``is``
    holds when the value equals it; the others by ``low``/``high``."""
    by_ds = {ds: values(**r) for ds, r in runs.items()}
    out = []
    for c in plan["claims"]:
        key, _, ds = c["id"].rpartition("_")
        value = by_ds[ds][key]
        equal = None if value is None else value == c.get("is")
        held = equal if "is" in c else claim_held(c, value)
        out.append({**c, "value": value, "held": held})
    return out


def wiki_decision(
    plan: dict[str, Any], runs: dict[str, dict[str, Any]], claims: list[dict[str, Any]]
) -> dict[str, Any]:
    """The plan's rule for the 21M-passage run: go on a standard runner when
    both merged files are identical, no part's peak grew past the rule's
    factor, and the merge's anonymous memory, scaled by documents from the
    corpus where it is larger a document, stays under the rule's limit."""
    rule = plan["wiki_rule"]
    by_id = {c["id"]: c for c in claims}
    per_doc = {}
    for ds, r in runs.items():
        anon = r["parts"]["build_summary"]["merge_anon_peak_bytes"]
        per_doc[ds] = None if anon is None else anon / r["parts"]["index"]["docs"]
    known = [v for v in per_doc.values() if v is not None]
    est = max(known) * rule["passages"] / GIB if len(known) == len(per_doc) else None
    growths = [by_id[f"growth_{ds}"]["value"] for ds in runs]
    checks = {
        "identical": all(by_id[f"identical_{ds}"]["value"] is True for ds in runs),
        "growth_within": None
        if None in growths
        else all(g <= rule["growth_at_most"] for g in growths),
        "merge_fits": None if est is None else est <= rule["merge_anon_limit_gib"],
    }
    return {
        "passages": rule["passages"],
        "merge_anon_bytes_per_doc": per_doc,
        "estimated_merge_anon_gib": est,
        "merge_anon_limit_gib": rule["merge_anon_limit_gib"],
        "growth_at_most": rule["growth_at_most"],
        "checks": checks,
        "go": None if None in checks.values() else all(checks.values()),
    }


def rerun_outcome(
    plan: dict[str, Any], first: dict[str, dict[str, Any]], rerun: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """The rerun's claims scored on the rerun, and every value of both runs
    side by side, so a value that moved between two runs of one command on
    two runners is in the open."""
    claims = score(plan, rerun)
    return {
        "plan": "results/parts_build_rerun_plan.json",
        "runs": {
            ds: {
                "one": f"results/parts_one_{ds}_rerun.json",
                "convert": f"results/parts_convert_{ds}_rerun.json",
                "parts": f"results/parts_build_{ds}_rerun.json",
            }
            for ds in rerun
        },
        "cpu": {ds: r["parts"]["machine"].get("cpu") for ds, r in rerun.items()},
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "of": len(claims),
        "values": {
            ds: {"first": values(**first[ds]), "rerun": values(**rerun[ds])} for ds in rerun
        },
    }


def outcome(
    plan: dict[str, Any],
    runs: dict[str, dict[str, Any]],
    rerun_plan: dict[str, Any] | None = None,
    rerun: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """What ``results/parts_build_outcome.json`` holds: the plan's claims
    scored on the first runs, and under ``rerun`` the rerun's when given,
    with the 21M rule worked on the rerun's values as well."""
    claims = score(plan, runs)
    extra = {}
    if rerun_plan is not None and rerun is not None:
        extra["rerun"] = rerun_outcome(rerun_plan, runs, rerun)
        # The rule is read from the first runs (``wiki_run`` below); what it
        # would have said on the rerun's values is reported beside it.
        extra["rerun"]["wiki_run"] = wiki_decision(plan, rerun, score(plan, rerun))
    return {
        "plan": "results/parts_build_plan.json",
        "runs": {
            ds: {
                "one": f"results/parts_one_{ds}.json",
                "convert": f"results/parts_convert_{ds}.json",
                "parts": f"results/parts_build_{ds}.json",
                "committed": f"results/index_scale_{ds}.json",
            }
            for ds in runs
        },
        "cpu": {ds: r["parts"]["machine"].get("cpu") for ds, r in runs.items()},
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "of": len(claims),
        "wiki_run": wiki_decision(plan, runs, claims),
        **extra,
    }


def read(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def committed_runs(tag: str = "") -> dict[str, dict[str, Any]]:
    return {
        ds: {
            "one": read(f"parts_one_{ds}{tag}"),
            "parts": read(f"parts_build_{ds}{tag}"),
            "committed": read(f"index_scale_{ds}"),
        }
        for ds in DATASETS
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["outcome"])
    ap.parse_args()
    # the rerun is scored once its plan and every one of its files are there
    names = ["parts_build_rerun_plan"]
    names += [f"parts_{kind}_{ds}_rerun" for ds in DATASETS for kind in ("one", "build")]
    again = all((RESULTS_DIR / f"{n}.json").exists() for n in names)
    out = outcome(
        read("parts_build_plan"),
        committed_runs(),
        read("parts_build_rerun_plan") if again else None,
        committed_runs("_rerun") if again else None,
    )
    path = RESULTS_DIR / "parts_build_outcome.json"
    if path.exists():  # the notes of an existing outcome file are kept
        out.update({k: v for k, v in json.loads(path.read_text()).items() if k not in out})
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}; go {out['wiki_run']['go']}")


if __name__ == "__main__":
    main()
