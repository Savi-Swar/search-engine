"""Collect every model-judged (sentence, cited passage) pair from the committed
answer-eval runs into one file for human labelling.

    uv run python -m search_engine.bench.export_judgements

Reads ``results/answer_eval*.json`` and writes ``eval/answers/judgements_todo.jsonl``:
one line per distinct (question, sentence, cited document), with the passage
text, every run that judged it and that run's model verdict, and an empty
``human_supported`` field to fill in. Identical pairs from different runs (a
rejudge of the same answers) appear once with all their verdicts. Needs the
arXiv snapshot in ``data/arxiv`` for passage text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from search_engine.bench.util import RESULTS_DIR

EVAL_DIR = RESULTS_DIR.parent / "eval" / "answers"


def collect(paths: list[Path]) -> list[dict]:
    pairs: dict[tuple[str, str, str], dict] = {}
    for path in paths:
        run = json.loads(path.read_text())
        for a in run.get("answers", []):
            for j in a.get("judged", []):
                key = (a["qid"], j["sentence"], j["doc_id"])
                p = pairs.setdefault(
                    key,
                    {
                        "qid": a["qid"],
                        "question": a["question"],
                        "sentence": j["sentence"],
                        "doc_id": j["doc_id"],
                        "model_verdicts": [],
                        "human_supported": None,
                    },
                )
                p["model_verdicts"].append(
                    {
                        "run": path.stem,
                        "llm": run["llm"],
                        "judge": run["judge"],
                        "supported": j["model_supported"],
                    }
                )
    return list(pairs.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=EVAL_DIR / "judgements_todo.jsonl")
    ap.add_argument("--no-text", action="store_true", help="skip loading passage text")
    args = ap.parse_args()
    paths = sorted(RESULTS_DIR.glob("answer_eval*.json"))
    pairs = collect(paths)
    if not args.no_text:
        from search_engine.bench.answer_eval import load_corpus

        titles, texts = load_corpus(100_000)
        for p in pairs:
            p["title"] = titles.get(p["doc_id"], "")
            p["passage"] = texts.get(p["doc_id"], "")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    judged = sum(len(p["model_verdicts"]) for p in pairs)
    print(f"{len(paths)} runs, {judged} judged pairs, {len(pairs)} distinct; wrote {args.out}")


if __name__ == "__main__":
    main()
