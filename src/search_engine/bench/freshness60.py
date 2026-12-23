"""Scores the Live index row's run ("updates visible within 60 s", DESIGN.md
section 10) against its frozen prediction.

    uv run --no-sync python -m search_engine.bench.freshness60 outcome [NAME] [--prediction P]

reads ``results/<NAME>.json`` (default ``freshness60``, written by
``bench/freshness_explore.py blocks``) and the frozen
``results/freshness60_prediction.json``, and writes
``results/<NAME>_outcome.json``: every claim's value, bound and whether it
held, the row decision, and one line per block. Prose keys already in the
outcome file (``reading``, ``disclosures``, ``run``) are kept.

How a claim is read from the blocks:

- "in each tiered block" (or current): the claim must hold in every block of
  that arm, so an ``lt`` claim takes the largest value over the arm's blocks
  and a ``gt`` claim the smallest;
- a block the prediction's order names that the run lacks, or a block without
  the value, makes the claim's value missing, and a missing value is not held;
- a due-to-seen value exists only for a block in which every document was
  seen (an unseen document has no due-to-seen; ``seen_all`` counts it);
- ``seen_all`` sums unseen documents over all blocks, and is missing unless
  every predicted block is there;
- ``validity`` says whether the file is the scored run at all: no
  ``config_check`` difference, phase ``done``, every block there, the run's
  recorded commit equal to ``--cleared-head`` (a full 40-character SHA), and
  ``commit_dirty`` false (no tracked file differed from the commit at the
  start, staged or not); it never changes a claim, and ``counts`` repeats it;
- the search p99 claims time only searches answered 200, so
  ``tiered_search_failed`` counts the others (non-200, timeout, error, never
  sent) in the worst tiered block, and must be 0.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).resolve().parents[3] / "results"
PREDICTION = "freshness60_prediction"  # frozen once pushed
PROSE_KEYS = ("reading", "disclosures", "run")


def unseen(block: dict) -> int:
    return block["docs"] - block["docs_seen"]


def due_to_seen(stat: str) -> Callable[[dict], float | None]:
    def get(block: dict) -> float | None:
        if unseen(block):
            return None
        v = block["visible_s"]["scheduled_to_seen"]
        return None if v is None else v[stat]

    return get


def search_p99(block: dict) -> float | None:
    s = block["search_ms"]["service"]
    return None if s is None else s["p99"]


def search_failed(block: dict) -> float | None:
    """Searches scheduled in the block's write window without a 200 answer
    (non-200, timeout, error, never sent); missing in a file without it. A
    count that is not a non-negative int (a string, a bool, -1) is refused."""
    n = block["search_ms"].get("n_failed")
    if n is None:
        return None
    if type(n) is not int or n < 0:
        raise ValueError(f"block {block.get('block')}: n_failed {n!r} is not a count")
    return n


# (id, arm or None for every block, value of one block, comparison, bound).
# The bounds and comparisons must equal the frozen prediction's (checked).
CLAIMS: list[tuple[str, str | None, Callable[[dict], float | None], str, float]] = [
    ("seen_all", None, unseen, "eq", 0),
    ("tiered_max_60", "tiered", due_to_seen("max"), "lt", 60),
    ("tiered_p99_2", "tiered", due_to_seen("p99"), "lt", 2.0),
    ("tiered_search_p99_100", "tiered", search_p99, "lt", 100),
    ("tiered_search_p99", "tiered", search_p99, "lt", 50),
    ("current_control", "current", due_to_seen("p99"), "gt", 8.0),
    ("tiered_search_failed", "tiered", search_failed, "eq", 0),
]
ROW = ["seen_all", "tiered_max_60", "tiered_search_p99_100", "tiered_search_failed"]
OPS: dict[str, Callable[[float, float], bool]] = {
    "eq": lambda a, b: a == b,
    "lt": lambda a, b: a < b,
    "gt": lambda a, b: a > b,
}


def expected_order(prediction: dict) -> list[str]:
    """The block order the prediction states ("current, tiered, tiered,
    current; 120 s of writes each, ...")."""
    return [x.strip() for x in prediction["run"]["blocks"].split(";")[0].split(",")]


def blocks_present(run: dict, order: list[str]) -> list[dict | None]:
    """The run's block for each predicted position, or None: it must be there,
    in that place, and run the predicted arm. A run file with two blocks of
    one number, or a block outside the order's places, is refused (it is not
    the predicted design); a block that never finished is None."""
    nos = [b["block"] for b in run.get("blocks", [])]
    if len(nos) != len(set(nos)):
        raise ValueError(f"run file repeats a block number: {nos}")
    extra = [n for n in nos if n not in range(len(order))]
    if extra:
        raise ValueError(f"run file has blocks {extra} outside the order's {len(order)}")
    by_no = {b["block"]: b for b in run.get("blocks", [])}
    return [
        b if (b := by_no.get(i)) is not None and b["arm"] == arm else None
        for i, arm in enumerate(order)
    ]


def value(
    claim_arm: str | None,
    get: Callable[[dict], float | None],
    op: str,
    blocks: list[dict | None],
    order: list[str],
) -> float | None:
    picked = [b for b, arm in zip(blocks, order, strict=True) if claim_arm in (None, arm)]
    if not picked or any(b is None for b in picked):
        return None
    vals = [get(b) for b in picked if b is not None]
    if any(v is None for v in vals):
        return None
    xs = [float(v) for v in vals if v is not None]
    if claim_arm is None:
        return sum(xs)
    return min(xs) if op == "gt" else max(xs)


def check_claims(prediction: dict) -> None:
    """The prediction's claims are CLAIMS (ids, comparisons and bounds) and
    its row decision is ROW; anything else is a scorer that does not match."""
    mine = [(c[0], c[3], c[4]) for c in CLAIMS]
    theirs = [(c["id"], c["op"], c["bound"]) for c in prediction["claims"]]
    if mine != theirs:
        raise ValueError(f"prediction claims {theirs} differ from the scorer's {mine}")
    if prediction["row_decision"]["met_if_all_hold"] != ROW:
        raise ValueError("prediction row decision differs from the scorer's")


COMPARED = (
    "writer_threads",
    "search_threads",
    "queries",
    "warm",
    "docs",
    "base",
    "preload",
    "seconds",
    "write_rate",
    "batch",
    "search_rate",
    "refresh_interval",
    "refresher",
    "probe_ms",
    "drain",
    "arms",
    "order",
    "server_cpus",
    "client_cpus",
    "cs_only",
    "seed",
)


def command_args(prediction: dict) -> dict[str, Any]:
    """The harness options of the prediction's command line (``run.command``,
    a shell line whose last step runs ``freshness_explore blocks``), parsed by
    the harness's own parser."""
    import shlex

    from search_engine.bench import freshness_explore as fx

    step = prediction["run"]["command"].split("&&")[-1]
    words = shlex.split(step)
    i = words.index("search_engine.bench.freshness_explore")
    return vars(fx.parser().parse_args(words[i + 1 :]))


def config_check(run: dict, prediction: dict) -> list[str]:
    """Where the run's setup differs from the prediction's command line
    (reported, not a claim); also an unfinished run."""
    c, want = run.get("config", {}), command_args(prediction)
    out = [f"{k}: run {c.get(k)!r}, predicted {want[k]!r}" for k in COMPARED if c.get(k) != want[k]]
    if run.get("order") != expected_order(prediction):
        out.append(f"order: run {run.get('order')}, predicted {expected_order(prediction)}")
    if run.get("phase") != "done":
        out.append(f"phase: {run.get('phase')!r}, not 'done'")
    return out


def block_line(i: int, arm: str, b: dict | None) -> dict[str, Any]:
    if b is None:
        return {"block": i, "arm": arm, "missing": True}
    v = b["visible_s"]["scheduled_to_seen"] or {}
    s = b["search_ms"]["service"] or {}
    u = b.get("upkeep", {})
    return {
        "block": i,
        "arm": arm,
        "docs": b["docs"],
        "docs_seen": b["docs_seen"],
        "due_to_seen_s": {k: v.get(k) for k in ("p50", "p99", "max")},
        "search_service_ms": {k: s.get(k) for k in ("p50", "p99", "max")},
        "searches": {
            "scheduled": b["search_ms"]["n_scheduled"],
            "ok": b["search_ms"]["n_ok"],
            "failed": b["search_ms"].get("failed"),
        },
        "refreshes": u.get("refreshes"),
        "merges": u.get("merges"),
        "merge_errors": u.get("merge_errors"),
        "segments_max": b["events"].get("segments_max"),
        "errors": b.get("errors", {}),
    }


VALIDITY = (
    "The result counts only if config_check is empty (which includes phase 'done'), every "
    "block of the order is there, the run's commit is the cleared head (a full 40-character "
    "SHA), and the checkout was clean at the start (commit_dirty false: no tracked file "
    "differed from the commit, staged or not; untracked files do not count)."
)
NOTES = [
    "The validity rule and the counts flag were added after the prediction was frozen "
    "(commit 226544b, tightened later the same day); they are stricter than the frozen "
    "text and change no claim, bound or row decision.",
    "The frozen run.outcome command has no --cleared-head: produce the outcome with "
    "--cleared-head and the reviewed commit's full SHA, or counts is false.",
    "When every document is seen before the end of a block's 120 s window, the prober "
    "and the client refresher stop first, so the window's last moments run under "
    "lighter load (background searches go on to the end of the window).",
]


def validity(
    run: dict, issues: list[str], blocks: list[dict | None], cleared_head: str | None
) -> dict[str, Any]:
    """Whether this run file is the scored run: ``VALIDITY`` in code."""
    commit = run.get("commit")
    reasons = list(issues)
    missing = [i for i, b in enumerate(blocks) if b is None]
    if missing:
        reasons.append(f"blocks missing or misplaced: {missing}")
    if cleared_head is None:
        reasons.append("no cleared head given (--cleared-head)")
    elif not re.fullmatch(r"[0-9a-f]{40}", cleared_head):
        reasons.append(f"cleared head {cleared_head!r} is not a full 40-character SHA")
    elif commit != cleared_head:
        reasons.append(f"commit {commit!r} is not the cleared head {cleared_head!r}")
    dirty = run.get("commit_dirty")
    if dirty is not False:
        reasons.append(
            "checkout dirty at the start (a tracked file differed from the commit)"
            if dirty is True
            else f"commit_dirty is {dirty!r}, not false"
        )
    return {
        "valid": not reasons,
        "rule": VALIDITY,
        "commit": commit,
        "commit_source": run.get("commit_source"),
        "commit_dirty": run.get("commit_dirty"),
        "cleared_head": cleared_head,
        "reasons": reasons,
    }


def score(run: dict, prediction: dict, cleared_head: str | None = None) -> dict[str, Any]:
    check_claims(prediction)
    order = expected_order(prediction)
    blocks = blocks_present(run, order)
    bounds = {c["id"]: (c["op"], c["bound"]) for c in prediction["claims"]}
    claims = {}
    for cid, arm, get, _, _ in CLAIMS:
        op, bound = bounds[cid]
        v = value(arm, get, op, blocks, order)
        claims[cid] = {
            "value": v,
            "op": op,
            "bound": bound,
            "held": v is not None and OPS[op](v, bound),
        }
    issues = config_check(run, prediction)
    valid = validity(run, issues, blocks, cleared_head)
    return {
        "claims": claims,
        "held": sum(c["held"] for c in claims.values()),
        "of": len(claims),
        "row_decision": {"met_if_all_hold": ROW, "met": all(claims[c]["held"] for c in ROW)},
        # whether this file is the scored run at all (validity.valid; see notes)
        "counts": valid["valid"],
        "blocks": [
            block_line(i, arm, b) for i, (b, arm) in enumerate(zip(blocks, order, strict=True))
        ],
        "config_check": issues,
        "commit": run.get("commit"),
        "validity": valid,
        "notes": NOTES,
    }


def outcome(
    name: str = "freshness60",
    prediction: Path | None = None,
    results: Path = RESULTS,
    cleared_head: str | None = None,
) -> Path:
    pred_path = prediction or results / f"{PREDICTION}.json"
    pred = json.loads(pred_path.read_text())
    run = json.loads((results / f"{name}.json").read_text())
    path = results / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {k: v for k, v in old.items() if k in PROSE_KEYS}
    out["prediction"] = pred_path.name
    out.update(score(run, pred, cleared_head))
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("outcome")
    o.add_argument("name", nargs="?", default="freshness60")
    o.add_argument("--prediction", type=Path, default=None, help="default: the frozen file")
    o.add_argument("--results-dir", type=Path, default=RESULTS)
    o.add_argument(
        "--cleared-head", default=None, help="the reviewed commit the run must be at (full SHA)"
    )
    args = ap.parse_args(argv)
    print(outcome(args.name, args.prediction, args.results_dir, args.cleared_head))


if __name__ == "__main__":
    main(sys.argv[1:])
