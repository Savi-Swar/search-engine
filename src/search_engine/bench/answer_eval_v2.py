"""Answer layer v1 vs v2 on single-hop, multi-hop and out-of-corpus questions.

    uv run python -m search_engine.bench.answer_eval_v2 --generate        # question sets
    uv run python -m search_engine.bench.answer_eval_v2 --layer v1 --out answer_v2_eval_v1
    uv run python -m search_engine.bench.answer_eval_v2 --layer v2 --out answer_v2_eval_v2
    uv run python -m search_engine.bench.answer_eval_v2 --layer v2 --verifier qwen2.5:3b-instruct \\
        --out answer_v2_eval_v2_verifier3b

Corpus and retrieval as in ``answer_eval.py`` (first 100k arXiv cs.* abstracts,
BM25). Three question sets in ``eval/answers/``:

- ``questions.jsonl``: one question per sampled abstract (single hop, the
  existing 200-question set).
- ``questions_1k.jsonl``: the same kind of question for 1,000 sampled
  abstracts (``--generate --n-single 1000``; the sample with the v1 eval's seed,
  so its first 200 abstracts are the 200-question set's).
- ``questions_multihop.jsonl``: for an abstract and its nearest BM25
  neighbour, the model writes one question that needs both (``--generate``).
- ``questions_out_of_corpus.jsonl``: questions written from abstracts outside
  cs.*, asked against the cs.* index, where a refusal is usually right.

Every final sentence is judged against each passage it cites by the judge
model (``--judge``; default the 7B model). Reported per set: abstention
(model "I don't know" plus v2 refusals), citation precision over (sentence,
cited passage) pairs, the **unsupported-claim rate** (final sentences that no
cited passage supports, over all final sentences), and for the multi-hop set
how often both source abstracts were retrieved and cited. All of it is
model-judged; the judge's calibration is in ``results/answer_eval*.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from search_engine.answer import LLM, Passage, answer, default_llm, supports
from search_engine.answer_v2 import answer_v2
from search_engine.bench.answer_eval import (
    DATA,
    EVAL_DIR,
    build_index,
    generate_questions,
    load_corpus,
)
from search_engine.bench.util import machine, save

MULTI_SYSTEM = (
    "You are given two research abstracts. Write one specific question that can only "
    "be answered using facts from both abstracts, for example comparing their methods "
    "or results. Output only the question."
)
OOC_SYSTEM = (
    "Write one specific question that this abstract answers, as a researcher would "
    "type it into a search box. Output only the question."
)
SETS = {
    "single": "questions.jsonl",
    "single_1k": "questions_1k.jsonl",
    "multihop": "questions_multihop.jsonl",
    "out_of_corpus": "questions_out_of_corpus.jsonl",
}


def ollama(model: str) -> LLM:
    # Never fall through to a paid backend because a key happens to be set.
    os.environ["SE_LLM_MODEL"] = model
    return default_llm("ollama")


def first_line(s: str) -> str:
    return s.strip().splitlines()[0].strip().strip('"') if s.strip() else ""


def generate_multihop(llm: LLM, ix, titles, texts, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in rng.sample(sorted(texts), 4 * n):
        j = next((d for d, _ in ix.search(f"{titles[i]} {texts[i]}", k=3) if d != i), None)
        if j is None:
            continue
        user = (
            f"Abstract A: {titles[i]}. {texts[i][:1200]}\n\n"
            f"Abstract B: {titles[j]}. {texts[j][:1200]}"
        )
        q = first_line(llm.complete(MULTI_SYSTEM, user, max_tokens=100))
        if q:
            out.append(
                {
                    "id": f"m{len(out):03d}",
                    "question": q,
                    "source_docs": [i, j],
                    "provenance": llm.name,
                }
            )
        if len(out) == n:
            break
    return out


def generate_out_of_corpus(llm: LLM, n: int, seed: int) -> list[dict]:
    from search_engine.bench.embed import _iter_rows

    pool = []
    for i, primary, text in _iter_rows():
        if not primary.startswith("cs.") and "." in primary:
            pool.append((i, primary, text))
        if len(pool) >= 20 * n:
            break
    rng = random.Random(seed)
    out = []
    for i, primary, text in rng.sample(pool, n):
        q = first_line(llm.complete(OOC_SYSTEM, text[:1500], max_tokens=80))
        if q:
            out.append(
                {
                    "id": f"o{len(out):03d}",
                    "question": q,
                    "source_doc": i,
                    "source_category": primary,
                    "provenance": llm.name,
                }
            )
    return out


def evaluate(rows: list[dict], records: list[dict], kind: str) -> dict:
    sentences = [s for r in records for s in r["sentences"]]
    pairs = [p for s in sentences for p in s["judged"]]
    unsupported = [s for s in sentences if not any(p["supported"] for p in s["judged"])]
    out = {
        "questions": len(records),
        "abstained": sum(r["abstained"] for r in records),
        "refused_after_verification": sum(r.get("refused", False) for r in records),
        "answered": sum(not r["abstained"] for r in records),
        "final_sentences": len(sentences),
        "cited_pairs": len(pairs),
        "citation_precision_model_judged": (
            sum(p["supported"] for p in pairs) / len(pairs) if pairs else None
        ),
        "unsupported_claim_rate_model_judged": (
            len(unsupported) / len(sentences) if sentences else None
        ),
        "dropped_by_verifier": sum(len(r.get("unsupported_dropped", [])) for r in records),
    }
    if kind == "multihop":
        both_retrieved = both_cited = 0
        for row, r in zip(rows, records, strict=True):
            src = set(row["source_docs"])
            both_retrieved += src <= set(r["retrieved"])
            cited = {c for s in r["sentences"] for c in s["citations"]}
            both_cited += src <= cited
        out["both_sources_retrieved"] = both_retrieved / len(records) if records else None
        out["both_sources_cited"] = both_cited / len(records) if records else None
    return out


def load_set(kind: str, limit: int | None) -> list[dict]:
    path = EVAL_DIR / SETS[kind]
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return rows[:limit] if limit else rows


def rejudge(name: str, judge_model: str, titles: dict, texts: dict) -> None:
    """Judge (or re-judge) the stored answers of ``results/<name>.json`` with
    ``judge_model`` and write the verdicts and per-set metrics back into it."""
    from search_engine.bench.util import RESULTS_DIR

    path = RESULTS_DIR / f"{name}.json"
    payload = json.loads(path.read_text())
    judge_llm = ollama(judge_model)
    report = {}
    for kind, records in payload["answers"].items():
        for r in records:
            for s in r["sentences"]:
                s["judged"] = [
                    {
                        "doc_id": d,
                        "supported": supports(
                            judge_llm, s["text"], Passage(d, texts[d], titles[d])
                        ),
                    }
                    for d in s["citations"]
                ]
        by_id = {row["id"]: row for row in load_set(kind, None)}
        rows = [by_id[r["id"]] for r in records]
        report[kind] = evaluate(rows, records, kind)
        print(kind, json.dumps(report[kind]))
    payload["sets"] = report
    payload["judge"] = judge_llm.name
    payload["judge_kind"] = "model"
    payload.setdefault("digests", {})[judge_llm.name] = judge_llm.digest()
    payload["judged_machine"] = machine()
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=["v1", "v2"], default="v2")
    ap.add_argument("--model", default="qwen2.5:7b-instruct", help="drafting model")
    ap.add_argument("--verifier", default=None, help="v2 verifier; default the drafting model")
    ap.add_argument(
        "--judge",
        default="none",
        help="judge model, or none to store unjudged answers for --rejudge (one Ollama model "
        "loaded at a time: draft with one model, unload it, then judge with another)",
    )
    ap.add_argument("--rejudge", metavar="RESULTS", help="judge the answers in results/<name>.json")
    ap.add_argument("--corpus", type=int, default=100_000)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument(
        "--sets", nargs="+", default=["single", "multihop", "out_of_corpus"], choices=list(SETS)
    )
    ap.add_argument("--limit", type=int, default=None, help="questions per set")
    ap.add_argument("--generate", action="store_true", help="write the multi-hop and OOC sets")
    ap.add_argument("--n-single", type=int, default=0, help="also write questions_1k.jsonl")
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["single_1k", "multihop", "out_of_corpus"],
        help="with --generate: only these sets (default: multihop and out_of_corpus, plus "
        "single_1k if --n-single)",
    )
    ap.add_argument(
        "--shard",
        default="0/1",
        help="with --generate: I/N writes every N-th single-hop question from the I-th "
        "into questions_1k.part<I>.jsonl, for a parallel matrix",
    )
    ap.add_argument("--n-multihop", type=int, default=100)
    ap.add_argument("--n-ooc", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="answer_v2_eval")
    args = ap.parse_args()

    titles, texts = load_corpus(args.corpus)
    if args.rejudge:
        rejudge(args.rejudge, args.judge, titles, texts)
        return
    ix = build_index(texts, titles, DATA / "indexes" / f"arxiv_cs_{args.corpus}.idx")
    llm = ollama(args.model)
    if args.generate:
        only = set(args.only or (["single_1k"] if args.n_single else []))
        only |= set() if args.only else {"multihop", "out_of_corpus"}

        def write(name: str, rows: list[dict]) -> None:
            (EVAL_DIR / name).write_text("".join(json.dumps(q) + "\n" for q in rows))
            print(f"wrote {len(rows)} questions to {name}")

        if "single_1k" in only:
            i, m = (int(x) for x in args.shard.split("/"))
            # seed 7 is answer_eval's: the first 200 sampled abstracts are its set's
            qs = generate_questions(llm, texts, titles, args.n_single, seed=7, shard=(i, m))
            write(SETS["single_1k"] if m == 1 else f"questions_1k.part{i}.jsonl", qs)
        if "multihop" in only:
            write(
                SETS["multihop"],
                generate_multihop(llm, ix, titles, texts, args.n_multihop, args.seed),
            )
        if "out_of_corpus" in only:
            write(SETS["out_of_corpus"], generate_out_of_corpus(llm, args.n_ooc, args.seed))
        return

    verifier = ollama(args.verifier) if args.verifier else llm
    judge_llm = (
        None if args.judge == "none" else llm if args.judge == args.model else ollama(args.judge)
    )
    os.environ["SE_LLM_MODEL"] = args.model

    def retrieve(q: str, k: int) -> list[Passage]:
        return [Passage(d, texts[d], titles[d]) for d, _ in ix.search(q, k=k)]

    info = machine()
    t0 = time.perf_counter()
    report: dict = {}
    all_records: dict = {}
    for kind in args.sets:
        rows = load_set(kind, args.limit)
        records = []
        for row in rows:
            q = row["question"]
            if args.layer == "v1":
                passages = retrieve(q, args.k)
                a = answer(q, passages, llm)
                extra: dict = {"queries": [q]}
            else:
                a = answer_v2(q, retrieve, llm, verifier, k=args.k)
                extra = {
                    "queries": a.queries,
                    "refused": a.refused,
                    "unsupported_dropped": a.unsupported,
                }
            sentences = []
            for s in a.sentences:
                judged = (
                    [
                        {
                            "doc_id": a.passages[c - 1].doc_id,
                            "supported": supports(judge_llm, s.text, a.passages[c - 1]),
                        }
                        for c in s.citations
                    ]
                    if judge_llm is not None
                    else None
                )
                sentences.append(
                    {
                        "text": s.text,
                        "citations": [a.passages[c - 1].doc_id for c in s.citations],
                        "judged": judged,
                    }
                )
            records.append(
                {
                    "id": row["id"],
                    "question": q,
                    "abstained": a.abstained,
                    "retrieved": [p.doc_id for p in a.passages],
                    "sentences": sentences,
                    "raw": a.raw,
                    **extra,
                }
            )
        report[kind] = evaluate(rows, records, kind) if judge_llm else None
        all_records[kind] = records
        print(kind, json.dumps(report[kind]))

    payload = {
        "machine": info,
        "layer": args.layer,
        "llm": llm.name,
        "verifier": verifier.name if args.layer == "v2" else None,
        "judge": judge_llm.name if judge_llm else None,
        "judge_kind": "model",  # a language model, not a human label
        "digests": {
            m.name: getattr(m, "digest", lambda: None)()
            for m in {llm, verifier, judge_llm}
            if m is not None
        },
        "question_limit": args.limit,
        "corpus": f"first {args.corpus:,} arXiv cs.* abstracts",
        "retrieval": f"BM25 top-{args.k} per query",
        "sets": report,
        "seconds": time.perf_counter() - t0,
        "answers": all_records,
    }
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
