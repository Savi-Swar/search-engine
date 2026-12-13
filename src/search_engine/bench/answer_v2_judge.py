"""Session 3 of the 1,000-question evaluation: one judge's verdicts, in a file of its own.

DESIGN.md 2.6 ("Running it", step 3) has both judges judge v1's cited pairs,
v2's cited pairs and v2's negatives; the 2026-12-13 addendum "after session 2"
adds the planner-off ablation's cited pairs. This module runs one judge over
all of them and writes ``results/<out>.json``. The answer files are read, never
written: every verdict points back to its file, set, question, sentence and
passage, and the file records the sha256 of everything it read, so the two
judges' files can be checked against the same committed inputs.

    uv run python -m search_engine.bench.answer_v2_judge --judge qwen2.5:7b-instruct \\
        --answers answer_v2_1000_v1 answer_v2_1000_v2_single answer_v2_1000_v2_rest \\
        answer_v2_1000_v2_noplan_single --out answer_v2_1000_judged_qwen7b

The judge's question is the one every earlier run used
(``search_engine.answer.supports``): does this passage support this sentence.
A cited pair is "supported" or not; a negative is "accepted" (the judge says it
supports the sentence, which it should not) or not.
"""

from __future__ import annotations

from collections.abc import Callable

from search_engine.answer import LLM, Passage, supports

FAMILIES = ("retrieved", "neighbour", "random")


def judge_pairs(
    judge: Callable[[str, str], bool], answers: dict[str, dict], progress: Callable | None = None
) -> list[dict]:
    """Every (final sentence, cited passage) pair of every answer file, in file,
    set, record, sentence and citation order. ``judge(text, doc_id)`` is True
    when the judge says the passage supports the sentence."""
    out = []
    for name, payload in answers.items():
        for kind, records in payload["answers"].items():
            for r in records:
                for i, s in enumerate(r["sentences"]):
                    for d in s["citations"]:
                        out.append(
                            {
                                "file": name,
                                "set": kind,
                                "id": r["id"],
                                "sentence": i,
                                "doc_id": d,
                                "supported": judge(s["text"], d),
                            }
                        )
                        if progress:
                            progress()
    return out


def judge_negatives(
    judge: Callable[[str, str], bool], negatives: dict, progress: Callable | None = None
) -> list[dict]:
    """Every constructed negative, per item and family, in the file's order;
    ``accepted`` is True when the judge says the negative supports the sentence."""
    out = []
    for it in negatives["items"]:
        accepted = {}
        for fam in FAMILIES:
            accepted[fam] = []
            for d in it["negatives"][fam]:
                accepted[fam].append(judge(it["text"], d))
                if progress:
                    progress()
        out.append(
            {"set": it["set"], "qid": it["qid"], "sentence": it["sentence"], "accepted": accepted}
        )
    return out


def check_items_match(negatives: dict, answers: dict[str, dict]) -> list[str]:
    """Each negatives item must be a final sentence of the v2 answers given,
    with the same text and citations, and every v2 in-corpus final sentence
    must have an item. Returns what differs (empty when they match)."""
    finals = {}
    for payload in answers.values():
        if payload.get("layer") != "v2" or payload.get("max_hops", 2) != 2:
            continue
        for kind, records in payload["answers"].items():
            if kind == "out_of_corpus":
                continue
            for r in records:
                for i, s in enumerate(r["sentences"]):
                    finals[(kind, r["id"], i)] = (s["text"], s["citations"])
    bad = []
    seen = set()
    for it in negatives["items"]:
        key = (it["set"], it["qid"], it["sentence"])
        seen.add(key)
        if finals.get(key) != (it["text"], it["cited"]):
            bad.append(f"negatives item {key} is not that v2 final sentence")
    bad += [f"v2 final sentence {key} has no negatives item" for key in sorted(set(finals) - seen)]
    return bad


def bound_input(judged: dict, answers: dict[str, dict]) -> dict[str, list[dict]]:
    """This judge's verdicts on the in-corpus final sentences of ``answers``
    (v2's files, by name), in ``answer_v2_bound``'s input shape:
    ``{"set/question": [{"flagged", "negatives"}, ...]}``. A sentence is flagged
    when the judge supports none of its cited passages, so a sentence citing
    nothing is flagged too; its negatives are the judge's verdicts on the
    sentence's negatives item (none if it has no item)."""
    support: dict[tuple, list[bool]] = {}
    for p in judged["pairs"]:
        support.setdefault((p["file"], p["set"], p["id"], p["sentence"]), []).append(p["supported"])
    negs = {(n["set"], n["qid"], n["sentence"]): n["accepted"] for n in judged["negatives"]}
    out: dict[str, list[dict]] = {}
    for name, payload in answers.items():
        for kind, records in payload["answers"].items():
            if kind == "out_of_corpus":
                continue
            for r in records:
                for i, s in enumerate(r["sentences"]):
                    got = support.get((name, kind, r["id"], i), [])
                    if len(got) != len(s["citations"]):
                        raise ValueError(f"{name} {kind}/{r['id']}#{i}: {len(got)} verdicts")
                    out.setdefault(f"{kind}/{r['id']}", []).append(
                        {"flagged": not any(got), "negatives": negs.get((kind, r["id"], i), {})}
                    )
    return out


def main() -> None:
    import argparse
    import gzip
    import hashlib
    import json
    import time
    from pathlib import Path

    from search_engine.bench.answer_eval import load_corpus
    from search_engine.bench.answer_eval_v2 import ollama
    from search_engine.bench.util import RESULTS_DIR, machine, save

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="Ollama judge model")
    ap.add_argument("--answers", nargs="+", required=True, help="results/<name>.json to judge")
    ap.add_argument(
        "--negatives",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "eval" / "answer_v2" / "negatives.json.gz",
    )
    ap.add_argument("--corpus", type=int, default=100_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files, answers = {}, {}
    for name in args.answers:
        raw = (RESULTS_DIR / f"{name}.json").read_bytes()
        files[name] = hashlib.sha256(raw).hexdigest()
        answers[name] = json.loads(raw)
    neg_raw = args.negatives.read_bytes()
    negatives = json.loads(gzip.decompress(neg_raw))
    bad = check_items_match(negatives, answers)
    if bad:
        raise SystemExit(f"{len(bad)} negatives items differ from the answers: {bad[:3]}")
    titles, texts = load_corpus(args.corpus)
    llm: LLM = ollama(args.judge)

    def judge(text: str, doc_id: str) -> bool:
        return supports(llm, text, Passage(doc_id, texts[doc_id], titles[doc_id]))

    calls = 0
    t0 = time.perf_counter()

    def progress() -> None:
        nonlocal calls
        calls += 1
        if calls % 500 == 0:
            print(
                f"{args.judge}: {calls} judge calls, {time.perf_counter() - t0:.0f} s", flush=True
            )

    pairs = judge_pairs(judge, answers, progress)
    negs = judge_negatives(judge, negatives, progress)
    payload = {
        "machine": machine(),
        "judge": llm.name,
        "judge_kind": "model",
        "digests": {llm.name: getattr(llm, "digest", lambda: None)()},
        "answers_files": files,
        "negatives_file": {
            "path": "eval/answer_v2/negatives.json.gz",
            "sha256": hashlib.sha256(neg_raw).hexdigest(),
        },
        "judge_calls": calls,
        "seconds": time.perf_counter() - t0,
        "pairs": pairs,
        "negatives": negs,
    }
    print(f"wrote {save(args.out, payload)}: {len(pairs)} pairs, {len(negs)} negatives items")


if __name__ == "__main__":
    main()
