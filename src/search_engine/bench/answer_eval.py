"""Citation precision of the answer layer over the arXiv CS corpus.

    uv run python -m search_engine.bench.answer_eval --n 200

Pipeline: BM25 over the 100k arXiv abstracts (title + abstract) -> top-5
passages -> answer layer -> every (sentence, cited passage) pair is judged for
support. Judging is done by the same local model with a yes/no entailment
prompt, so the headline number is *model-judged* citation precision; the
pairs are also written to ``eval/answers/judgements_<out>.jsonl``, and
``bench/export_judgements.py`` merges every committed run into
``eval/answers/judgements_todo.jsonl`` for human labelling. The README says
which number is which.

Questions come from ``eval/answers/questions.jsonl`` (one ``{"id", "question"}``
per line). If that file is missing, ``--generate`` writes it by asking the
model for one question per sampled abstract (and records that provenance).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.answer import LLM, Passage, answer, default_llm, supports, to_json
from search_engine.bench.util import machine, save

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
EVAL_DIR = ROOT / "eval" / "answers"
GEN_SYSTEM = (
    "Write one specific question that this abstract answers, as a researcher would type "
    "it into a search box. Output only the question."
)


def load_corpus(limit: int) -> tuple[dict[str, str], dict[str, str]]:
    from search_engine.bench.embed import _iter_rows

    titles: dict[str, str] = {}
    texts: dict[str, str] = {}
    for i, primary, text in _iter_rows():
        if not primary.startswith("cs."):
            continue
        title, _, abstract = text.partition(". ")
        titles[i] = title
        texts[i] = abstract or text
        if len(texts) >= limit:
            break
    return titles, texts


def build_index(texts: dict[str, str], titles: dict[str, str], cache: Path) -> InvertedIndex:
    if cache.exists():
        return InvertedIndex.load(str(cache))
    ix = InvertedIndex()
    for i, t in texts.items():
        ix.add(i, f"{titles[i]} {t}")
    ix.build()
    cache.parent.mkdir(parents=True, exist_ok=True)
    ix.save(str(cache))
    return ix


def generate_questions(
    llm: LLM, texts: dict[str, str], titles: dict[str, str], n: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    ids = rng.sample(sorted(texts), n)
    out = []
    for k, i in enumerate(ids):
        q = llm.complete(
            GEN_SYSTEM, f"Title: {titles[i]}\n\nAbstract: {texts[i][:1500]}", max_tokens=80
        )
        q = q.strip().splitlines()[0].strip().strip('"')
        out.append({"id": f"q{k:03d}", "question": q, "source_doc": i, "provenance": llm.name})
    return out


def judge(llm: LLM, sentence: str, passage: Passage) -> bool:
    return supports(llm, sentence, passage)


def calibration_items(
    ix: InvertedIndex, texts: dict[str, str], titles: dict[str, str], n: int, seed: int
) -> list[dict]:
    """The judge-calibration inputs: for n sampled abstracts, a sentence from the
    middle, with (a) its own abstract, which contains it, so the answer must be
    yes; (b) a random other abstract, which must be no; (c) the abstract's
    nearest BM25 neighbour, a topically related hard negative."""
    rng = random.Random(seed + 1)
    ids = [i for i in rng.sample(sorted(texts), 8 * n) if texts[i].count(". ") >= 2][:n]
    others = rng.sample(sorted(texts), n)

    def p(d: str) -> dict:
        return {"doc_id": d, "text": texts[d], "title": titles[d]}

    items = []
    for i, o in zip(ids, others, strict=True):
        sents = texts[i].split(". ")
        sentence = sents[len(sents) // 2].strip().rstrip(".") + "."
        nn = next((d for d, _ in ix.search(f"{titles[i]} {texts[i]}", k=2) if d != i), o)
        items.append({"sentence": sentence, "own": p(i), "random": p(o), "neighbour": p(nn)})
    return items


def calibrate_judge(llm: LLM, items: list[dict]) -> dict:
    """How good is the model judge on ``calibration_items``? A judge that fails
    (a) or (b) is broken; (c) is where a lenient judge shows."""
    pos = neg = hard = 0
    for it in items:
        s = it["sentence"]
        pos += judge(llm, s, Passage(**it["own"]))
        neg += not judge(llm, s, Passage(**it["random"]))
        hard += not judge(llm, s, Passage(**it["neighbour"]))
    n = len(items)
    return {
        "n": n,
        "true_positive_rate_contained": pos / n,
        "true_negative_rate_random": neg / n,
        "true_negative_rate_bm25_neighbour": hard / n,
    }


def export_inputs(args: argparse.Namespace, llm: LLM | None) -> dict:
    """Everything the eval reads from the corpus and the index, frozen: the
    questions, each question's BM25 top-k passages and the calibration items.
    A run from this file (``--inputs``) needs no corpus or index, so the
    language-model part can run on another machine (the Kaggle T4 kernel,
    ``scripts/kaggle_answer_eval.py``) on exactly the passages a local run sees."""
    titles, texts = load_corpus(args.corpus)
    ix = build_index(texts, titles, DATA / "indexes" / f"arxiv_cs_{args.corpus}.idx")
    qpath = EVAL_DIR / "questions.jsonl"
    if args.generate or not qpath.exists():
        assert llm is not None, "generating questions needs a model"
        qs = generate_questions(llm, texts, titles, args.n, args.seed)
        qpath.write_text("".join(json.dumps(q) + "\n" for q in qs))
    questions = [json.loads(line) for line in qpath.read_text().splitlines() if line.strip()][
        : args.n
    ]
    for q in questions:
        q["passages"] = [
            {"doc_id": d, "text": texts[d], "title": titles[d]}
            for d, _ in ix.search(q["question"], k=args.k)
        ]
    return {
        "corpus": f"arXiv cs.* abstracts, first {args.corpus:,} of the 2021 snapshot",
        "retrieval": f"BM25 top-{args.k}",
        "k": args.k,
        "seed": args.seed,
        "questions": questions,
        "calibration": calibration_items(ix, texts, titles, args.calibrate, args.seed)
        if args.calibrate
        else [],
    }


def rejudge(path: Path, judge_llm: LLM, out: str) -> None:
    """Judge the (sentence, passage) pairs of an earlier run again with another
    model and report agreement with the recorded verdicts. This is how the
    README's judge-sensitivity numbers are produced."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    agree = supported = 0
    for r in rows:
        ok = judge(judge_llm, r["sentence"], Passage(r["doc_id"], r["passage"]))
        r["rejudged_supported"] = ok
        agree += ok == r["model_supported"]
        supported += ok
    payload = {
        "machine": machine(),
        "judge": judge_llm.name,
        "judge_kind": "model",
        "source": str(path),
        "cited_pairs": len(rows),
        "citation_precision_model_judged": supported / len(rows) if rows else None,
        "agreement_with_source_judge": agree / len(rows) if rows else None,
        "pairs": rows,
    }
    print(
        f"{len(rows)} pairs rejudged by {judge_llm.name}: precision "
        f"{payload['citation_precision_model_judged']:.3f}, agreement with the original "
        f"judge {payload['agreement_with_source_judge']:.3f}"
    )
    print(f"wrote {save(out, payload)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--corpus", type=int, default=100_000)
    ap.add_argument("--k", type=int, default=5, help="passages given to the answer model")
    ap.add_argument("--generate", action="store_true", help="(re)generate questions.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--calibrate", type=int, default=50, help="judge calibration pairs (0 = skip)")
    ap.add_argument("--model", help="answer model (SE_LLM_MODEL), e.g. qwen2.5:7b-instruct")
    ap.add_argument("--judge-model", help="judge model; default: same as the answer model")
    ap.add_argument("--out", default="answer_eval", help="results/<out>.json")
    ap.add_argument(
        "--rejudge", type=Path, help="judge the pairs in this judgements file with --judge-model"
    )
    ap.add_argument(
        "--export-inputs",
        type=Path,
        help="write the questions, retrieved passages and calibration items (.json.gz) and exit",
    )
    ap.add_argument("--inputs", type=Path, help="run from an --export-inputs file (no corpus)")
    args = ap.parse_args()

    if args.export_inputs:
        frozen = export_inputs(args, None)
        args.export_inputs.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.export_inputs, "wt") as f:
            json.dump(frozen, f, sort_keys=True)
        print(
            f"wrote {args.export_inputs}: {len(frozen['questions'])} questions, "
            f"{len(frozen['calibration'])} calibration items"
        )
        return

    if args.rejudge:
        os.environ["SE_LLM_MODEL"] = args.judge_model or args.model or ""
        if not os.environ["SE_LLM_MODEL"]:
            del os.environ["SE_LLM_MODEL"]
        rejudge(args.rejudge, default_llm(), args.out)
        return

    if args.model:
        os.environ["SE_LLM_MODEL"] = args.model
    llm = default_llm()
    if args.judge_model:
        os.environ["SE_LLM_MODEL"] = args.judge_model
        judge_llm = default_llm()
    else:
        judge_llm = llm
    if args.inputs:
        with gzip.open(args.inputs, "rt") as f:
            frozen = json.load(f)
        frozen["inputs_file"] = str(args.inputs)
    else:
        frozen = export_inputs(args, llm)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    questions = frozen["questions"][: args.n]
    items = frozen["calibration"][: args.calibrate]
    calibration = calibrate_judge(judge_llm, items) if items else None
    if calibration:
        print(f"judge calibration: {calibration}")

    records = []
    todo = []
    t0 = time.perf_counter()

    def write(partial: bool) -> Path:
        elapsed = time.perf_counter() - t0
        # One file per run; export_judgements merges all runs into the
        # labelling file, so no run overwrites another's pairs.
        jname = f"judgements_{args.out}.jsonl"
        (EVAL_DIR / jname).write_text("".join(json.dumps(t) + "\n" for t in todo))
        payload = summarize(
            questions[: len(records)], records, llm, judge_llm, calibration, frozen, elapsed
        )
        payload["partial"] = partial
        return save(args.out, payload)

    for n_done, q in enumerate(questions, 1):
        passages = [Passage(**p) for p in q["passages"]]
        a = answer(q["question"], passages, llm)
        judged = []
        for s in a.sentences:
            for c in s.citations:
                ok = judge(judge_llm, s.text, passages[c - 1])
                judged.append(
                    {"sentence": s.text, "doc_id": passages[c - 1].doc_id, "model_supported": ok}
                )
                todo.append(
                    {
                        "qid": q["id"],
                        "sentence": s.text,
                        "doc_id": passages[c - 1].doc_id,
                        "passage": passages[c - 1].text[:1500],
                        "model_supported": ok,
                        "human_supported": None,
                    }
                )
        records.append(
            {
                **to_json(a),
                "qid": q["id"],
                "retrieved": [p.doc_id for p in passages],
                "judged": judged,
            }
        )
        if n_done % 10 == 0 and n_done < len(questions):
            write(partial=True)
    path = write(partial=False)
    payload = json.loads(path.read_text())
    print(
        f"{len(questions)} questions, {payload['abstained']} abstentions, "
        f"{payload['cited_pairs']} cited pairs, model-judged citation precision "
        f"{payload['citation_precision_model_judged']:.3f}, source doc in top-{frozen['k']}: "
        f"{payload['retrieval_hit_rate_source_doc_in_top_k']:.3f}, {payload['seconds']:.0f}s"
    )
    print(f"wrote {path}")


def summarize(
    questions: list[dict],
    records: list[dict],
    llm: LLM,
    judge_llm: LLM,
    calibration: dict | None,
    frozen: dict,
    elapsed: float,
) -> dict:
    pairs = [j for r in records for j in r["judged"]]
    pairs_total = len(pairs)
    pairs_supported = sum(j["model_supported"] for j in pairs)
    abstained = sum(r["abstained"] for r in records)

    precision = pairs_supported / pairs_total if pairs_total else 0.0
    first_ok = first_n = 0
    sentences_any = sentences_n = 0
    for r in records:
        for s in r["sentences"]:
            js = [j for j in r["judged"] if j["sentence"] == s["text"]]
            if not js:
                continue
            sentences_n += 1
            sentences_any += any(j["model_supported"] for j in js)
            first_n += 1
            first_ok += js[0]["model_supported"]
    source_hit = sum(
        1 for q, r in zip(questions, records, strict=True) if q.get("source_doc") in r["retrieved"]
    )
    payload = {
        "machine": machine(),
        "llm": llm.name,
        "judge": judge_llm.name,
        "judge_kind": "model",
        "judge_calibration": calibration,
        "answer_prompt": answer.__module__ + ".SYSTEM",
        "corpus": frozen["corpus"],
        "retrieval": frozen["retrieval"],
        "inputs_file": frozen.get("inputs_file"),
        "digests": {m.name: getattr(m, "digest", lambda: None)() for m in {llm, judge_llm}},
        "num_questions": len(questions),
        "abstained": abstained,
        "cited_pairs": pairs_total,
        "citation_precision_model_judged": precision,
        "first_citation_precision_model_judged": first_ok / first_n if first_n else None,
        "sentences_with_a_supported_citation": sentences_any / sentences_n if sentences_n else None,
        "sentences_kept": sentences_n,
        "sentences_dropped_uncited": sum(len(r["dropped_uncited"]) for r in records),
        "retrieval_hit_rate_source_doc_in_top_k": source_hit / len(questions)
        if questions
        else None,
        "seconds": elapsed,
        "answers": records,
    }
    return payload


if __name__ == "__main__":
    main()
