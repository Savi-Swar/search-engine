"""The +7 row: our cross-encoder over our SPLADE's top 100, all 13 BEIR datasets.

The target is +7 nDCG@10 points over our BM25, mean over the 13 public BEIR
datasets, with SPLADE self-training plus a cross-encoder reranker fine-tuned
on MS MARCO. SPLADE alone (v4, ``results/splade13_outcome.json``) is +4.12.
The reranker is MiniLM-L12 (``pins.MINILM_L12``) trained by MarginMSE on the
pinned MS MARCO margin data (``bench/train_reranker.py``) for ``STEPS`` steps
in one Kaggle session; it rescores each judged query's SPLADE top 100
(``bench/rerank13.py``) and the scored list is the cross-encoder's order alone.

Inputs, all in ``results/``:

- ``TRAIN``: the training record (steps done, loss log, the weights' sha256);
- ``RERANK_FILES``: rerank rows, one per dataset across the three sessions
  (every dataset exactly once, every row from the trained model);
- ``SPLADE13``: splade13's outcome, whose per-dataset SPLADE nDCG@10 the first
  stage here must repeat (``first_stage_repeat``);
- ``BM25_FILE``: BM25 per query on all 13 (``bench/bm25_by_query.py``).

Deltas and the interval of the 13-dataset mean are
``bench/compare_splade.compare``'s paired bootstrap over queries.

    uv run python -m search_engine.bench.rerank13_score outcome rerank13

scores ``CLAIMS`` against ``results/rerank13_prediction.json`` (frozen once
pushed) into ``results/rerank13_outcome.json``, keeping its prose keys.

    python -m search_engine.bench.rerank13_score session NAME PREDICTION [ADDENDUM] \
        --phase P --eval E --result R --kernel K --steps N --slices S [--cap S]

is the push script's check before a scored session: the session ``NAME``
(A, B or C) as the prediction and its dated addendum plan it
(``session_plan``) must match what is about to be pushed, and it prints the
session's ``cap_s`` (``CAP_S``), which a ``--cap`` given by hand must equal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from search_engine.bench.splade13 import ALL, OPS

STEPS = 25_000
TRAIN = "rerank13_a_train"
RERANK_FILES = ("rerank13_a_rerank", "rerank13_b_rerank", "rerank13_c_rerank")
SPLADE13 = "splade13_outcome"
BM25_FILE = "bm25_by_query"
TARGET = 7.0
# splade13's slice size (``beir_splade13_big_*.json`` settings: slice_docs
# 200000); the prediction keeps splade13's settings, and its time plan reads
# splade13's slice timings
SLICES = "--slice-docs 200000"

CLAIMS = (
    ("target", "mean over the 13 datasets, points over BM25 (the row: 7.0)", "ge", TARGET),
    ("mean13_low", "mean over the 13 datasets, points over BM25", "ge", 4.5),
    ("mean13_high", "mean over the 13 datasets, points over BM25", "le", 9.0),
    ("ci13_low", "lower end of the 13-dataset mean's 95% interval", "gt", 3.5),
    ("over_first_stage", "mean over 13, reranked minus SPLADE's own first stage", "ge", 1.5),
    ("datasets_above_bm25", "datasets whose reranked nDCG@10 is above BM25's", "ge", 10),
    ("nq", "NQ", "ge", 22.0),
    ("fever", "FEVER", "ge", 10.0),
    ("trec_covid", "TREC-COVID", "ge", 8.0),
    ("fiqa", "FiQA", "ge", 9.0),
    ("dbpedia", "DBPedia", "ge", 10.0),
    ("hotpotqa", "HotpotQA", "ge", 4.0),
    ("touche", "Touche-2020", "le", -8.0),
    ("arguana_vs_first", "ArguAna, reranked minus SPLADE's first stage", "le", 0.0),
    ("first_stage_repeat", "largest |first stage - splade13's SPLADE| nDCG@10", "le", 0.003),
    ("one_model", "rerank rows not from the trained model", "eq", 0),
    ("steps_done", "training steps done", "eq", STEPS),
)
BY_DATASET = {
    "nq": "nq",
    "fever": "fever",
    "trec_covid": "trec-covid",
    "fiqa": "fiqa",
    "dbpedia": "dbpedia-entity",
    "hotpotqa": "hotpotqa",
    "touche": "touche2020",
}


def rerank_rows(payloads: list[dict]) -> list[dict]:
    """Every dataset of ``ALL`` exactly once across the session files, in
    ``ALL``'s order."""
    got: dict[str, dict] = {}
    for p in payloads:
        for r in p["results"]:
            if r["dataset"] in got:
                raise SystemExit(f"{r['dataset']} reranked in more than one file")
            got[r["dataset"]] = r
    missing = [n for n in ALL if n not in got]
    extra = sorted(set(got) - set(ALL))
    if missing or extra:
        raise SystemExit(f"rerank rows: missing {missing}, not in the 13: {extra}")
    return [got[n] for n in ALL]


def first_stage(rows: list[dict]) -> dict:
    """The rows' first stage (SPLADE's own top 100, cut at the rerank depth) as
    a results payload ``compare`` reads."""
    return {
        "results": [
            {
                "dataset": r["dataset"],
                "ndcg@10": r["first_stage_ndcg@10"],
                "ndcg@10_by_query": r["first_stage_ndcg@10_by_query"],
            }
            for r in rows
        ]
    }


def claim_values(train: dict, reranks: list[dict], splade13: dict, bm25: dict) -> tuple[dict, dict]:
    from search_engine.bench.compare_splade import compare

    rows = rerank_rows(reranks)
    base = {"ranker": "bm25", "results": [r for r in bm25["results"] if r["dataset"] in ALL]}
    cmp = compare(base, {"results": rows}, None)
    fs = compare(base, first_stage(rows), None)
    delta = {d["dataset"]: d["delta_points"] for d in cmp["datasets"]}
    fs_delta = {d["dataset"]: d["delta_points"] for d in fs["datasets"]}
    if set(delta) != set(ALL) or set(fs_delta) != set(ALL):
        raise SystemExit(f"compared {sorted(delta)}, need all 13")
    splade = {d["dataset"]: d["candidate_ndcg@10"] for d in splade13["datasets"]}
    repeat = {r["dataset"]: abs(r["first_stage_ndcg@10"] - splade[r["dataset"]]) for r in rows}
    sha = train.get("model_sha256")
    values = {
        "target": cmp["mean_delta_points"],
        "mean13_low": cmp["mean_delta_points"],
        "mean13_high": cmp["mean_delta_points"],
        "ci13_low": cmp["mean_ci95_points"][0],
        "over_first_stage": cmp["mean_delta_points"] - fs["mean_delta_points"],
        "datasets_above_bm25": sum(1 for n in ALL if delta[n] > 0),
        "arguana_vs_first": delta["arguana"] - fs_delta["arguana"],
        "first_stage_repeat": max(repeat.values()),
        "one_model": sum(1 for r in rows if sha is None or r.get("model_sha256") != sha),
        "steps_done": train.get("steps_done"),
    }
    values.update({cid: delta[name] for cid, name in BY_DATASET.items()})
    detail = {
        "model_sha256": sha,
        "mean13": cmp["mean_delta_points"],
        "mean13_ci95": cmp["mean_ci95_points"],
        "first_stage_mean13": fs["mean_delta_points"],
        "first_stage_mean13_ci95": fs["mean_ci95_points"],
        "datasets": [
            {
                **d,
                "first_stage_delta_points": fs_delta[d["dataset"]],
                "first_stage_repeat": repeat[d["dataset"]],
            }
            for d in cmp["datasets"]
        ],
        "pairs": sum(r["pairs"] for r in rows),
        "score_s": sum(r["score_s"] for r in rows),
        "training": {
            k: train.get(k)
            for k in ("steps_done", "settings", "base", "base_revision", "train_s", "steps_per_s")
        }
        | {"last_loss": (train.get("log") or [{}])[-1].get("loss")},
    }
    return values, detail


def score(train: dict, reranks: list[dict], splade13: dict, bm25: dict) -> tuple[list[dict], dict]:
    values, detail = claim_values(train, reranks, splade13, bm25)
    out = []
    for cid, what, op, bound in CLAIMS:
        v = values[cid]
        out.append(
            {
                "id": cid,
                "what": what,
                "value": v,
                "op": op,
                "bound": bound,
                "held": v is not None and OPS[op](v, bound),
            }
        )
    return out, detail


def row_met(claims: list[dict]) -> bool:
    """The decision rule: the row is met when the 13-dataset mean is at least
    ``TARGET`` and the run counts (one model, all steps, the first stage
    repeated)."""
    held = {c["id"]: c["held"] for c in claims}
    return all(held[k] for k in ("target", "one_model", "steps_done", "first_stage_repeat"))


PROSE = ("reading", "against_my_expectations", "decisions", "limits", "runs")


def outcome(name: str = "rerank13", results: Path | None = None) -> dict:
    """Score the input files in ``results`` (``results/`` by default) into
    ``<name>_outcome.json``, keeping its prose keys."""
    from search_engine.bench.util import RESULTS_DIR, save

    res = results or RESULTS_DIR
    load = lambda n: json.loads((res / f"{n}.json").read_text())  # noqa: E731
    claims, detail = score(
        load(TRAIN), [load(f) for f in RERANK_FILES], load(SPLADE13), load(BM25_FILE)
    )
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {
        "prediction": f"results/{name}_prediction.json",
        "inputs": [f"results/{n}.json" for n in (TRAIN, *RERANK_FILES, SPLADE13, BM25_FILE)],
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "row_met": row_met(claims),
        "claims": claims,
        **detail,
    }
    out.update({k: old[k] for k in PROSE if k in old})
    if results is None:
        save(f"{name}_outcome", out)
    else:
        path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}; row met: {out['row_met']}")
    print(f"mean13 {out['mean13']:+.2f} {[round(x, 2) for x in out['mean13_ci95']]}")
    return out


def session_plan(pred: dict, addendum: dict | None, name: str) -> dict:
    """Session ``name`` as planned: the prediction's ``experiment.sessions``
    entry and ``time_plan.sessions`` entry, then the addendum's
    ``sessions[name]`` changes on top (the addendum is dated and pushed before
    the pin; the frozen prediction itself is never edited)."""
    found = [x for x in pred["experiment"]["sessions"] if x["name"] == name]
    if len(found) != 1:
        raise SystemExit(f"session {name!r}: {len(found)} entries in the prediction")
    plan = (
        dict(found[0])
        | dict(pred["time_plan"]["sessions"][name])
        | {"steps": pred["experiment"]["steps"], "slices": SLICES}
    )
    if addendum is not None:
        plan |= addendum.get("sessions", {}).get(name, {})
    return plan


def check_push(
    plan: dict,
    phase: str,
    eval_: str,
    result: str,
    kernel: str,
    cap: int | None,
    steps: int,
    slices: str,
) -> list[str]:
    """What about a push differs from the session's plan (empty: it may go).
    Every scored session carries the planned ``STEPS`` (only A trains, but a
    pushed kernel then always reads 25000) and splade13's ``SLICES``."""
    problems = []
    fields = (
        ("phase", phase),
        ("eval", eval_),
        ("result", result),
        ("kernel", kernel),
        ("steps", steps),
        ("slices", slices),
    )
    for key, got in fields:
        if got != plan[key]:
            problems.append(f"{key} {got!r}, planned {plan[key]!r}")
    if not isinstance(plan.get("cap_s"), int) or plan["cap_s"] <= 0:
        problems.append(f"no cap_s planned (got {plan.get('cap_s')!r})")
    elif cap is not None and cap != plan["cap_s"]:
        problems.append(f"CAP_S {cap}, planned {plan['cap_s']}")
    return problems


def session_main(argv: list[str]) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="rerank13_score session")
    ap.add_argument("name")
    ap.add_argument("prediction", type=Path)
    ap.add_argument("addendum", type=Path, nargs="?")
    for flag in ("--phase", "--eval", "--result", "--kernel"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--slices", required=True)
    a = ap.parse_args(argv)
    pred = json.loads(a.prediction.read_text())
    add = json.loads(a.addendum.read_text()) if a.addendum else None
    plan = session_plan(pred, add, a.name)
    problems = check_push(plan, a.phase, a.eval, a.result, a.kernel, a.cap, a.steps, a.slices)
    if problems:
        raise SystemExit(f"session {a.name} does not match its plan: " + "; ".join(problems))
    print(plan["cap_s"])


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "session":
        session_main(sys.argv[2:])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "outcome":
        name = sys.argv[2] if len(sys.argv) > 2 else "rerank13"
        outcome(name, Path(sys.argv[3]) if len(sys.argv) > 3 else None)
        return
    raise SystemExit(
        "usage: python -m search_engine.bench.rerank13_score outcome [NAME [DIR]]"
        " | session NAME PREDICTION [ADDENDUM] --phase P --eval E --result R --kernel K"
        " --steps N --slices S [--cap S]"
    )


if __name__ == "__main__":
    main()
