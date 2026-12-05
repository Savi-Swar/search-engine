"""In-domain judge specificity from constructed negatives, and a lower bound on
attributable citation precision that needs no human labels.

The answer eval's 0.901 is the fraction of our (sentence, cited abstract)
pairs the model judge accepts. Error rates measured on public human labels do
not transfer to our pairs (bench/corrected_precision.py), so this measures the
judge's specificity on our own distribution instead: each of our cited
sentences is paired with abstracts that cannot support it by construction,
because they are other papers.

The rule below was fixed and committed before any judging.

Negatives, one per family for each cited pair (sentence s of question q, cited
abstract d):

- ``retrieved``: the highest-ranked abstract among q's own BM25 top-k (the
  passages the answer model saw) that no sentence of q's answer cites. The
  answer model could have cited it by mistake, so this is the most realistic
  family.
- ``neighbour``: d's nearest BM25 neighbour (query: d's title and abstract)
  over the pool of every abstract retrieved for any question, excluding all of
  q's retrieved abstracts: another paper on a nearby topic.
- ``random``: a uniformly random pool abstract outside q's retrieved set
  (``random.Random(seed)``, pairs in file order): the easy control.

A same-paper negative (a passage of d that does not contain the claim) cannot
be built: every passage is a whole abstract, the only text of d we have.

Analysis, also fixed before judging. Let a be the judge's accept rate on our
pairs (the committed verdicts) and sp_f its rejection rate on family f. If the
judge rejects our truly unattributable pairs at rate sp_f and accepts truly
attributable ones at a rate r <= 1, then a = p r + (1 - p)(1 - sp_f), so

    p >= (a - (1 - sp_f)) / sp_f,

with no assumption about recall. The reported bound is the minimum of that over
the three families (the least favourable), floored at 0. Its interval is a
percentile bootstrap over questions: a question's pairs and their negatives are
resampled together, and the minimum is taken inside each resample. The quoted
floor is the lower end of the 95% interval.

Caveats that go with the number: the negatives are other papers, while a real
attribution error usually cites the right paper for a claim it does not make,
so the judge may reject real errors less often than constructed ones, and then
the bound is too high. A negative that happens to support its sentence counts
as a false accept, which lowers sp_f and the bound (the safe direction). The
judge is a model, not a human label.

    uv run python -m search_engine.bench.judge_negatives --export eval/judge_negatives/items.json.gz
    uv run python -m search_engine.bench.judge_negatives --judge-model qwen2.5:7b-instruct \\
        --out judge_negatives_qwen7b
    uv run python -m search_engine.bench.judge_negatives --bound
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
INPUTS = ROOT / "eval" / "answers" / "inputs_answer_eval.json.gz"
PAIRS = "answer_eval_7b_judge_llama8b"
ITEMS = ROOT / "eval" / "judge_negatives" / "items.json.gz"
FAMILIES = ("retrieved", "neighbour", "random")
# judge result file -> the field of PAIRS holding that judge's verdicts on our pairs
JUDGES = {
    "judge_negatives_qwen7b": "model_supported",
    "judge_negatives_llama8b": "rejudged_supported",
}


def build(inputs: dict, pairs: list[dict], seed: int = 0) -> dict:
    """The negatives for every cited pair, by the rule in the module docstring."""
    from search_engine._core import InvertedIndex

    qs = {q["id"]: q for q in inputs["questions"]}
    pool: dict[str, dict] = {}
    for q in inputs["questions"]:
        for p in q["passages"]:
            pool.setdefault(p["doc_id"], p)
    ids = sorted(pool)
    ix = InvertedIndex()
    for d in ids:
        ix.add(d, f"{pool[d]['title']} {pool[d]['text']}")
    ix.build()
    cited: dict[str, set[str]] = defaultdict(set)
    for p in pairs:
        cited[p["qid"]].add(p["doc_id"])
    rng = random.Random(seed)
    items, skipped = [], defaultdict(int)
    for n, p in enumerate(pairs):
        q = qs[p["qid"]]
        own = [x["doc_id"] for x in q["passages"]]
        assert p["doc_id"] in own, (p["qid"], p["doc_id"])
        d = pool[p["doc_id"]]
        outside = set(own)
        negs = {
            "retrieved": next((x for x in own if x not in cited[p["qid"]]), None),
            "neighbour": next(
                (
                    x
                    for x, _ in ix.search(f"{d['title']} {d['text']}", k=len(own) + 50)
                    if x not in outside
                ),
                None,
            ),
            "random": None,
        }
        while negs["random"] is None:
            x = ids[rng.randrange(len(ids))]
            negs["random"] = x if x not in outside else None
        items.append(
            {
                "pair": n,
                "qid": p["qid"],
                "sentence": p["sentence"],
                "cited": p["doc_id"],
                "positive": {k: d[k] for k in ("doc_id", "text", "title")},
            }
        )
        for f, x in negs.items():
            if x is None:
                skipped[f] += 1
                items[-1][f] = None
            else:
                items[-1][f] = {k: pool[x][k] for k in ("doc_id", "text", "title")}
    return {
        "rule": "bench/judge_negatives.py module docstring",
        "pairs_file": f"results/{PAIRS}.json",
        "inputs_file": str(INPUTS.relative_to(ROOT)),
        "seed": seed,
        "pool_abstracts": len(ids),
        "skipped": dict(skipped),
        "items": items,
    }


def run(items_path: Path, out: str, limit: int | None) -> None:
    """Judge every item: the original pair (a reproduction check) and its negatives."""
    from search_engine.answer import Passage, default_llm, supports
    from search_engine.bench.util import machine, save

    with gzip.open(items_path, "rt") as f:
        frozen = json.load(f)
    items = frozen["items"][:limit] if limit else frozen["items"]
    llm = default_llm()
    t0 = time.perf_counter()
    verdicts = []
    for k, it in enumerate(items, 1):
        v = {"pair": it["pair"], "qid": it["qid"]}
        for f in ("positive", *FAMILIES):
            v[f] = None if it[f] is None else supports(llm, it["sentence"], Passage(**it[f]))
        verdicts.append(v)
        if k % 50 == 0:
            print(f"{k}/{len(items)} judged, {time.perf_counter() - t0:.0f} s", flush=True)
    payload = {
        "machine": machine(),
        "judge": llm.name,
        "judge_kind": "model",
        "items_file": str(items_path),
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "seconds": time.perf_counter() - t0,
        "specificity": {
            f: 1
            - sum(v[f] for v in verdicts if v[f] is not None)
            / max(1, sum(v[f] is not None for v in verdicts))
            for f in FAMILIES
        },
        "verdicts": verdicts,
    }
    print(f"{llm.name}: specificity {payload['specificity']}")
    print(f"wrote {save(out, payload)}")


def lower_bound(accept: float, specificity: float) -> float:
    """p >= (a - (1 - sp)) / sp, floored at 0; 0 when sp is 0."""
    if specificity <= 0:
        return 0.0
    return max(0.0, (accept - (1 - specificity)) / specificity)


def _stats(groups: list[tuple[list[bool], dict[str, list[bool]]]]) -> dict:
    acc = [x for g, _ in groups for x in g]
    a = sum(acc) / len(acc)
    sp = {}
    for f in FAMILIES:
        xs = [x for _, n in groups for x in n[f]]
        sp[f] = 1 - sum(xs) / len(xs)
    per = {f: lower_bound(a, sp[f]) for f in FAMILIES}
    return {
        "accept_rate": a,
        "specificity": sp,
        "bound_per_family": per,
        "bound": min(per.values()),
    }


def bound(
    accepts: dict[str, list[bool]],
    negatives: dict[str, dict[str, list[bool]]],
    resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """``accepts``: the judge's verdicts on our pairs, by question. ``negatives``:
    by question, the judge's verdicts on each family's negatives (True = accepted)."""
    qids = sorted(accepts)
    groups = [(accepts[q], {f: negatives.get(q, {}).get(f, []) for f in FAMILIES}) for q in qids]
    point = _stats(groups)
    rng = random.Random(seed)
    boots, per = [], defaultdict(list)
    for _ in range(resamples):
        s = _stats([groups[rng.randrange(len(groups))] for _ in groups])
        boots.append(s["bound"])
        for f in FAMILIES:
            per[f].append(s["bound_per_family"][f])

    def ci(xs: list[float]) -> list[float]:
        xs = sorted(xs)
        return [xs[int(len(xs) * (1 - level) / 2)], xs[int(len(xs) * (1 + level) / 2) - 1]]

    return {
        **point,
        "bootstrap95": ci(boots),
        "bootstrap95_per_family": {f: ci(per[f]) for f in FAMILIES},
        "questions": len(qids),
        "pairs": sum(len(a) for a in accepts.values()),
        "negatives": {f: sum(len(g[1][f]) for g in groups) for f in FAMILIES},
        "resamples": resamples,
        "seed": seed,
    }


def bounds(resamples: int = 10_000) -> dict:
    pairs = json.loads((RESULTS / f"{PAIRS}.json").read_text())["pairs"]
    out: dict = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rule": "bench/judge_negatives.py module docstring, committed before judging",
        "pairs_file": f"results/{PAIRS}.json",
        "judge_kind": "model",
        "items_file": str(ITEMS.relative_to(ROOT)),
        "judges": {},
    }
    with gzip.open(ITEMS, "rt") as f:
        frozen = json.load(f)
    out["pool_abstracts"] = frozen["pool_abstracts"]
    out["items_sha256"] = hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    for name, field in JUDGES.items():
        path = RESULTS / f"{name}.json"
        if not path.exists():
            print(f"skip {name}: not found")
            continue
        res = json.loads(path.read_text())
        accepts: dict[str, list[bool]] = defaultdict(list)
        for p in pairs:
            accepts[p["qid"]].append(bool(p[field]))
        negs: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        same = 0
        for v in res["verdicts"]:
            same += v["positive"] == bool(pairs[v["pair"]][field])
            for f in FAMILIES:
                if v[f] is not None:
                    negs[v["qid"]][f].append(bool(v[f]))
        out["judges"][name] = {
            "judge": res["judge"],
            "verdicts_file": f"results/{name}.json",
            # the rerun of the original pairs in the same kernel, against the committed verdicts
            "positive_reproduced": same / len(res["verdicts"]),
            **bound(dict(accepts), negs, resamples),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", type=Path, help="write the frozen negatives (.json.gz) and exit")
    ap.add_argument("--items", type=Path, default=ITEMS)
    ap.add_argument("--judge-model", help="SE_LLM_MODEL for the judge")
    ap.add_argument("--out", help="results name for the judge's verdicts")
    ap.add_argument("--limit", type=int, help="judge only the first N pairs (smoke test)")
    ap.add_argument("--bound", action="store_true", help="write results/judge_negatives_bound.json")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args()
    if args.export:
        with gzip.open(INPUTS, "rt") as f:
            inputs = json.load(f)
        pairs = json.loads((RESULTS / f"{PAIRS}.json").read_text())["pairs"]
        frozen = build(inputs, pairs)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 so the file's bytes (and its sha256) depend only on the content
        with open(args.export, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as g:
            g.write(json.dumps(frozen, sort_keys=True).encode())
        print(
            f"wrote {args.export}: {len(frozen['items'])} pairs, pool {frozen['pool_abstracts']}, "
            f"skipped {frozen['skipped']}"
        )
        return
    if args.bound:
        out = bounds(args.resamples)
        (RESULTS / "judge_negatives_bound.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out["judges"], indent=1))
        return
    if args.judge_model:
        os.environ["SE_LLM_MODEL"] = args.judge_model
    run(args.items, args.out or "judge_negatives", args.limit)


if __name__ == "__main__":
    main()
