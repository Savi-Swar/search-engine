"""Learned sparse retrieval on all 13 public BEIR datasets: the roadmap row.

The target is a SPLADE model trained here that beats our BM25 by 4 nDCG@10
points on average over the 13 public BEIR datasets. Until now every model was
scored on the six smallest only (``SMALL``); the seven large corpora (``BIG``,
0.38M to 5.4M documents) need their documents encoded on a GPU in slices
(``bench/beir_splade.py --shard``) and scored slice by slice.

Two models are candidates:

- ``short``: the training-length ablation's 256-token arm, 3,300 steps
  (``results/beir_splade_abl_d256.json``, model.safetensors sha256
  ``SHORT_SHA``), +3.38 over BM25 on ``SMALL``;
- ``long``: the run that ablation's decision rule set, the same recipe trained
  on 256-token documents for a whole session (``results/beir_splade_v4.json``).

The one with the higher mean on ``SMALL`` (``long`` on a tie) is encoded on
``BIG``. So ``SMALL`` picks the model, and the seven large datasets are held
out from that choice; both means are reported.

Inputs, all in ``results/``: ``SHORT``, ``LONG``, ``BIG_FILE`` (the seven
large datasets' rows for the chosen model, plus ``shard_check``: queries whose
top 100 differ between slice-by-slice scoring and one index, on the datasets
it names) and ``BM25_FILE`` (BM25 per query on all 13, from
``bench/bm25_by_query.py``). Deltas and the 95% interval of the 13-dataset
mean are ``bench/compare_splade.py``'s paired bootstrap over queries.

    uv run python -m search_engine.bench.splade13 outcome splade13

scores ``CLAIMS`` against ``results/splade13_prediction.json`` (frozen once
pushed) into ``results/splade13_outcome.json``, keeping its prose keys.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

SMALL = ("scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid")
BIG = ("quora", "touche2020", "nq", "dbpedia-entity", "hotpotqa", "fever", "climate-fever")
ALL = SMALL + BIG
Q_LEN = 64
SHORT = "beir_splade_abl_d256"
LONG = "beir_splade_v4"
BIG_FILE = "beir_splade13_big"
BM25_FILE = "bm25_by_query"
# the training kernel's results name no model hash; this file records the
# fetched model.safetensors' sha256 for ``LONG`` (added 2026-12-19)
LONG_MODEL = "splade_v4_model"
SHORT_SHA = "4b324e896b65fd06207c37653ebfae84ee35fc8c8dfd7066c58cd949c3831662"

# (id, what, op, bound); values in nDCG@10 points against our BM25
CLAIMS = (
    ("long_vs_short_low", "long's mean on SMALL minus short's", "ge", -1.0),
    ("long_vs_short_high", "long's mean on SMALL minus short's", "le", 1.5),
    ("mean13_low", "chosen model, mean over the 13 datasets", "ge", 1.5),
    ("mean13_high", "chosen model, mean over the 13 datasets", "le", 5.0),
    ("target_missed", "chosen model, mean over the 13 datasets (the target is 4.0)", "lt", 4.0),
    ("ci13_low", "lower end of the 13-dataset mean's 95% interval", "gt", 0.0),
    ("big7", "chosen model, mean over the 7 large datasets (held out)", "ge", 1.0),
    ("nq", "NQ", "ge", 8.0),
    ("fever", "FEVER", "ge", 4.0),
    ("dbpedia", "DBPedia", "ge", 3.0),
    ("hotpotqa", "HotpotQA", "ge", -2.0),
    ("climate_fever", "Climate-FEVER", "ge", 0.0),
    ("quora_low", "Quora", "ge", -3.0),
    ("quora_high", "Quora", "le", 6.0),
    ("touche", "Touche-2020", "le", -10.0),
    ("shards_exact", "queries whose top 100 differ, slices against one index", "eq", 0),
    ("big_model", "large datasets encoded by another model than the chosen one", "eq", 0),
)
OPS = {
    "eq": lambda v, b: v == b,
    "ge": lambda v, b: v >= b,
    "le": lambda v, b: v <= b,
    "gt": lambda v, b: v > b,
    "lt": lambda v, b: v < b,
}
BY_DATASET = {
    "nq": "nq",
    "fever": "fever",
    "dbpedia": "dbpedia-entity",
    "hotpotqa": "hotpotqa",
    "climate_fever": "climate-fever",
    "quora_low": "quora",
    "quora_high": "quora",
    "touche": "touche2020",
}


def rows(payload: dict, names: tuple[str, ...]) -> list[dict]:
    """The rows of ``names`` at ``Q_LEN``, one per dataset, in ``names``' order."""
    got = {
        r["dataset"]: r
        for r in payload["results"]
        if r["dataset"] in names and r.get("q_len", Q_LEN) == Q_LEN
    }
    missing = [n for n in names if n not in got]
    if missing:
        raise SystemExit(f"no rows at q_len {Q_LEN} for {missing}")
    return [got[n] for n in names]


def model_sha(payload: dict) -> str | None:
    shas = {r.get("model_sha256") for r in payload["results"]} | {payload.get("model_sha256")}
    shas.discard(None)
    if len(shas) > 1:
        raise SystemExit(f"rows from more than one model: {sorted(shas)}")
    return next(iter(shas), None)


def mean_small(payload: dict, bm25: dict) -> float:
    from search_engine.bench.compare_splade import compare

    return compare(bm25, {"results": rows(payload, SMALL)}, Q_LEN)["mean_delta_points"]


def long_model_sha(long: dict, long_sha: str | None) -> str | None:
    """``LONG``'s model: its rows' hash, else the one recorded in ``LONG_MODEL``."""
    sha = model_sha(long)
    if long_sha is not None and sha is not None and sha != long_sha:
        raise SystemExit(f"long's rows name model {sha}, {LONG_MODEL} names {long_sha}")
    return sha or long_sha


def choose(short: dict, long: dict, bm25: dict, long_sha: str | None = None) -> dict:
    s, lg = mean_small(short, bm25), mean_small(long, bm25)
    pick = "long" if lg >= s else "short"
    sha = long_model_sha(long, long_sha) if pick == "long" else SHORT_SHA
    if sha is None:
        raise SystemExit(f"long was chosen and its model's sha256 is unknown ({LONG_MODEL})")
    return {"short_small": s, "long_small": lg, "chosen": pick, "chosen_sha256": sha}


def claim_values(
    short: dict, long: dict, big: dict, bm25: dict, long_sha: str | None = None
) -> tuple[dict, dict]:
    """Claim values, and the comparison they come from."""
    from search_engine.bench.compare_splade import compare

    pick = choose(short, long, bm25, long_sha)
    chosen = long if pick["chosen"] == "long" else short
    cand = {"results": rows(chosen, SMALL) + rows(big, BIG)}
    cmp = compare({"ranker": "bm25", "results": rows(bm25, ALL)}, cand, Q_LEN)
    delta = {d["dataset"]: d["delta_points"] for d in cmp["datasets"]}
    if set(delta) != set(ALL):
        raise SystemExit(f"compared {sorted(delta)}, need all 13")
    values = {
        "long_vs_short_low": pick["long_small"] - pick["short_small"],
        "long_vs_short_high": pick["long_small"] - pick["short_small"],
        "mean13_low": cmp["mean_delta_points"],
        "mean13_high": cmp["mean_delta_points"],
        "target_missed": cmp["mean_delta_points"],
        "ci13_low": cmp["mean_ci95_points"][0],
        "big7": statistics.mean(delta[n] for n in BIG),
        "shards_exact": big["shard_check"]["mismatched_queries"],
        "big_model": int(model_sha(big) != pick["chosen_sha256"]),
    }
    values.update({cid: delta[name] for cid, name in BY_DATASET.items()})
    detail = {
        **pick,
        "small6": statistics.mean(delta[n] for n in SMALL),
        "big7": values["big7"],
        "mean13": cmp["mean_delta_points"],
        "mean13_ci95": cmp["mean_ci95_points"],
        "datasets": cmp["datasets"],
        "shard_check": big["shard_check"],
    }
    return values, detail


def score(
    short: dict, long: dict, big: dict, bm25: dict, long_sha: str | None = None
) -> tuple[list[dict], dict]:
    values, detail = claim_values(short, long, big, bm25, long_sha)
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
                "held": OPS[op](v, bound),
            }
        )
    return out, detail


PROSE = ("reading", "against_my_expectations", "decisions", "limits", "runs")


def outcome(name: str = "splade13", results: Path | None = None) -> dict:
    """Score the four input files in ``results`` (``results/`` by default) into
    ``<name>_outcome.json``, keeping its prose keys."""
    from search_engine.bench.util import RESULTS_DIR

    res = results or RESULTS_DIR
    load = lambda n: json.loads((res / f"{n}.json").read_text())  # noqa: E731
    lm = res / f"{LONG_MODEL}.json"
    long_sha = json.loads(lm.read_text())["model_sha256"] if lm.exists() else None
    claims, detail = score(load(SHORT), load(LONG), load(BIG_FILE), load(BM25_FILE), long_sha)
    path = res / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {
        "prediction": f"results/{name}_prediction.json",
        "inputs": [f"results/{n}.json" for n in (SHORT, LONG, LONG_MODEL, BIG_FILE, BM25_FILE)],
        "held": sum(c["held"] for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if not c["held"]],
        "claims": claims,
        **detail,
    }
    out.update({k: old[k] for k in PROSE if k in old})
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{out['held']} of {out['of']} held; missed {out['missed']}")
    return out


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "outcome":
        name = sys.argv[2] if len(sys.argv) > 2 else "splade13"
        outcome(name, Path(sys.argv[3]) if len(sys.argv) > 3 else None)
        return
    raise SystemExit("usage: python -m search_engine.bench.splade13 outcome [NAME [DIR]]")


if __name__ == "__main__":
    main()
