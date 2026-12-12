"""Constructed negatives for v2's final sentences, frozen before any judge runs.

DESIGN.md 2.6 ("From a judged rate to a bound") and its "Running it" note fix
the rule; this module is that text as code. For each final sentence of v2's
in-corpus answers (single-hop, both parts, and multi-hop), and for each
passage it cites, at most one negative per family, seed 15:

- ``retrieved``: the highest-ranked passage shown to that answer's drafting
  call that the sentence does not cite. This depends only on the sentence, so
  every cited passage has the same one: it is stored once, and c copies of one
  pair would be one judgement under the all-reject rule anyway. A sentence
  that cites every passage it was shown has none (c missing).
- ``neighbour``: the top BM25 hit in the corpus index for the cited
  abstract's title and text that is neither that abstract nor among the
  passages shown.
- ``random``: a uniform draw, independent for each cited passage (so two
  may coincide), from the abstracts shown to any drafting call of the
  in-corpus questions, excluding those shown to this question.

A missing negative is recorded as missing. ``answer_v2_bound`` counts a
sentence with no negative in a family as not rejected there, which can only
raise the bound. Out-of-corpus answers get no negatives: they never enter the
pooled rate. Neither do v1's: the plan reports v1 by flag rates and kappa.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable

FAMILIES = ("retrieved", "neighbour", "random")
IN_CORPUS = ("single", "single_new", "multihop")
SEED = 15

Search = Callable[[str, int], list[str]]


def _dedup(xs: list[str]) -> list[str]:
    return list(dict.fromkeys(xs))


def build(
    answers: dict[str, list[dict]],
    search: Search,
    titles: dict[str, str],
    texts: dict[str, str],
    seed: int = SEED,
    sets: tuple[str, ...] = IN_CORPUS,
) -> dict:
    """``answers``: v2's answer records by set, as ``answer_eval_v2`` stores
    them (``retrieved`` is the passages shown to the drafting call, in order;
    each sentence's ``citations`` are doc ids)."""
    records = [(kind, r) for kind in sets for r in answers.get(kind, [])]
    pool = sorted({d for _, r in records for d in r["retrieved"]})
    rng = random.Random(seed)
    items, missing = [], Counter()
    for kind, r in records:
        shown = list(r["retrieved"])
        outside = set(shown)
        for si, s in enumerate(r["sentences"]):
            cited = _dedup(s["citations"])
            uncited = [d for d in shown if d not in cited]
            candidates = [d for d in pool if d not in outside]
            negs: dict[str, list[str]] = {f: [] for f in FAMILIES}
            negs["retrieved"] = uncited[:1]
            for d in cited:
                hits = search(f"{titles[d]} {texts[d]}", len(shown) + 2)
                nb = next((x for x in hits if x != d and x not in outside), None)
                if nb is not None:
                    negs["neighbour"].append(nb)
                if candidates:
                    negs["random"].append(candidates[rng.randrange(len(candidates))])
            missing["retrieved"] += 0 if negs["retrieved"] else len(cited)
            for f in ("neighbour", "random"):
                missing[f] += len(cited) - len(negs[f])
            items.append(
                {
                    "set": kind,
                    "qid": r["id"],
                    "sentence": si,
                    "text": s["text"],
                    "cited": cited,
                    "negatives": negs,
                }
            )
    return {
        "rule": "bench/answer_v2_negatives.py module docstring (DESIGN.md 2.6, 'Running it')",
        "seed": seed,
        "sets": list(sets),
        "pool_abstracts": len(pool),
        "final_sentences": len(items),
        "cited_passages": sum(len(i["cited"]) for i in items),
        "missing": {f: missing[f] for f in FAMILIES},
        "items": items,
    }


def bound_input(
    items: list[dict],
    flagged: dict[tuple[str, str, int], bool],
    accepted: dict[tuple[str, str, int], dict[str, list[bool]]],
) -> dict[str, list[dict]]:
    """One judge's verdicts as ``answer_v2_bound.bound`` reads them, keyed by
    question (``set/qid``): ``flagged`` per sentence, and per family the judge's
    accept verdict on each of that sentence's negatives, in item order."""
    out: dict[str, list[dict]] = {}
    for it in items:
        key = (it["set"], it["qid"], it["sentence"])
        verdicts = accepted[key]
        for f in FAMILIES:
            if len(verdicts.get(f, [])) != len(it["negatives"][f]):
                raise ValueError(f"{key}: {f} verdicts do not match its negatives")
        out.setdefault(f"{it['set']}/{it['qid']}", []).append(
            {"flagged": flagged[key], "negatives": {f: list(verdicts.get(f, [])) for f in FAMILIES}}
        )
    return out


def main() -> None:
    """Build the negatives from v2's stored answers and write them, gzip with
    mtime 0 so the same answers give the same bytes:

        uv run python -m search_engine.bench.answer_v2_negatives \\
            --answers answer_v2_1000_v2_single answer_v2_1000_v2_rest
    """
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from search_engine.bench.answer_eval import DATA, EVAL_DIR, build_index, load_corpus
    from search_engine.bench.answer_v2_questions import write_gzip_json
    from search_engine.bench.util import RESULTS_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True, help="results/<name>.json of v2 runs")
    ap.add_argument("--out", type=Path, default=EVAL_DIR.parent / "answer_v2" / "negatives.json.gz")
    ap.add_argument("--corpus", type=int, default=100_000)
    args = ap.parse_args()

    answers: dict[str, list[dict]] = {}
    files = {}
    for name in args.answers:
        path = RESULTS_DIR / f"{name}.json"
        raw = path.read_bytes()
        payload = json.loads(raw)
        if payload.get("layer") != "v2":
            raise SystemExit(f"{path}: layer {payload.get('layer')!r}, not v2")
        for kind, recs in payload["answers"].items():
            if kind in answers:
                raise SystemExit(f"{path}: set {kind} is in two answer files")
            answers[kind] = recs
        files[name] = hashlib.sha256(raw).hexdigest()
    missing = [k for k in IN_CORPUS if k not in answers]
    if missing:
        raise SystemExit(f"no answers for {missing}")
    titles, texts = load_corpus(args.corpus)
    ix = build_index(texts, titles, DATA / "indexes" / f"arxiv_cs_{args.corpus}.idx")
    out = build(answers, lambda q, k: [d for d, _ in ix.search(q, k=k)], titles, texts)
    out["answers_files"] = files
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_gzip_json(args.out, out)
    print(f"wrote {args.out}: {out['final_sentences']} sentences, missing {out['missing']}")


if __name__ == "__main__":
    main()
