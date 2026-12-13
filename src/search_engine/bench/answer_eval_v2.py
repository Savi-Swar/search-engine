"""Answer layer v1 vs v2 on single-hop, multi-hop and out-of-corpus questions.

    uv run python -m search_engine.bench.answer_eval_v2 --generate        # the 800 new questions
    uv run python -m search_engine.bench.answer_eval_v2 --export-inputs   # freeze them with top-5
    uv run python -m search_engine.bench.answer_eval_v2 --layer v1 --out answer_v2_eval_v1
    uv run python -m search_engine.bench.answer_eval_v2 --layer v2 --out answer_v2_eval_v2
    uv run python -m search_engine.bench.answer_eval_v2 --layer v2 --verifier qwen2.5:3b-instruct \\
        --out answer_v2_eval_v2_verifier3b
    uv run python -m search_engine.bench.answer_eval_v2 --layer v2 --max-hops 1 --judge none \\
        --sets single --out answer_v2_1000_v2_noplan_single  # planner off (DESIGN.md addendum)

Corpus and retrieval as in ``answer_eval.py`` (first 100k arXiv cs.* abstracts,
BM25). Four question sets in ``eval/answers/``, written by
``bench/answer_v2_questions.py`` by the rules DESIGN.md 2.6 fixes:

- ``questions.jsonl``: one question per sampled abstract (single hop, the
  existing 200-question set).
- ``questions_single_new.jsonl``: 400 more by the same procedure, written by
  the 7B model from disjoint abstracts (``--generate``).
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
import time
from pathlib import Path

from search_engine.answer import LLM, Passage, answer, default_llm, supports
from search_engine.answer_v2 import answer_v2
from search_engine.bench.answer_eval import DATA, EVAL_DIR, build_index, load_corpus
from search_engine.bench.answer_v2_questions import (
    export_inputs,
    generate_all,
    ooc_pool,
    sha256_lines,
    write_gzip_json,
    write_jsonl,
)
from search_engine.bench.util import machine, save

INPUTS = EVAL_DIR / "inputs_answer_v2.json.gz"
GENERATION = EVAL_DIR / "generation_answer_v2.json"
SETS = {
    "single": "questions.jsonl",
    "single_new": "questions_single_new.jsonl",
    "multihop": "questions_multihop.jsonl",
    "out_of_corpus": "questions_out_of_corpus.jsonl",
}


def ollama(model: str) -> LLM:
    # Never fall through to a paid backend because a key happens to be set.
    os.environ["SE_LLM_MODEL"] = model
    return default_llm("ollama")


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
        "--max-hops",
        type=int,
        default=2,
        help="v2's planner: up to this many sub-queries; 1 turns it off, so the question is the "
        "only query and the draft reads the frozen top-k (the planner-off ablation)",
    )
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--limit", type=int, default=None, help="questions per set")
    ap.add_argument(
        "--generate",
        action="store_true",
        help="write the 400 new single-hop, 250 multi-hop and 150 out-of-corpus questions",
    )
    ap.add_argument(
        "--export-inputs",
        type=Path,
        nargs="?",
        const=INPUTS,
        help=f"freeze every set's questions with their BM25 top-k (default {INPUTS.name})",
    )
    ap.add_argument("--out", default="answer_v2_eval")
    args = ap.parse_args()
    if args.max_hops < 1:
        ap.error("--max-hops must be at least 1")
    if args.layer != "v2" and args.max_hops != 2:
        ap.error("--max-hops is v2's planner setting; v1 has no planner")

    titles, texts = load_corpus(args.corpus)
    if args.rejudge:
        rejudge(args.rejudge, args.judge, titles, texts)
        return
    ix = build_index(texts, titles, DATA / "indexes" / f"arxiv_cs_{args.corpus}.idx")

    def search(q: str, k: int) -> list[str]:
        return [d for d, _ in ix.search(q, k=k)]

    if args.export_inputs:
        sets = {kind: load_set(kind, None) for kind in SETS}
        frozen = export_inputs(sets, search, titles, texts, args.k)
        frozen["corpus"] = f"first {args.corpus:,} arXiv cs.* abstracts"
        frozen["question_files"] = {
            kind: {"path": SETS[kind], "sha256": sha256_lines(rows)} for kind, rows in sets.items()
        }
        write_gzip_json(args.export_inputs, frozen)  # same inputs, same bytes, any path
        print(f"wrote {args.export_inputs}: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
        return
    llm = ollama(args.model)
    if args.generate:
        from search_engine.bench.embed import _iter_rows

        existing = load_set("single", None)
        sets, record = generate_all(llm, search, titles, texts, ooc_pool(_iter_rows()), existing)
        for kind, rows in sets.items():
            write_jsonl(EVAL_DIR / SETS[kind], rows)
        record["digests"] = {llm.name: getattr(llm, "digest", lambda: None)()}
        record["files"] = {
            kind: {"path": SETS[kind], "sha256": sha256_lines(rows)} for kind, rows in sets.items()
        }
        record["machine"] = machine()
        GENERATION.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record["counts"]))
        return

    verifier = ollama(args.verifier) if args.verifier else llm
    judge_llm = (
        None if args.judge == "none" else llm if args.judge == args.model else ollama(args.judge)
    )
    os.environ["SE_LLM_MODEL"] = args.model

    hits: list[dict] = []  # this question's searches, in order (DESIGN.md 2.6, "Running it")

    def retrieve(q: str, k: int) -> list[Passage]:
        ids = [d for d, _ in ix.search(q, k=k)]
        hits.append({"query": q, "k": k, "ids": ids})
        return [Passage(d, texts[d], titles[d]) for d in ids]

    info = machine()
    t0 = time.perf_counter()
    report: dict = {}
    all_records: dict = {}
    for kind in args.sets:
        rows = load_set(kind, args.limit)
        records = []
        for row in rows:
            q = row["question"]
            hits.clear()
            if args.layer == "v1":
                passages = retrieve(q, args.k)
                a = answer(q, passages, llm)
                extra: dict = {"queries": [q]}
            else:
                a = answer_v2(q, retrieve, llm, verifier, k=args.k, max_hops=args.max_hops)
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
                    "query_hits": list(hits),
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
        "max_hops": args.max_hops if args.layer == "v2" else None,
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
