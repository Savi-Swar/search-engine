"""Score the 21M Wikipedia run against its prediction.

    uv run python -m search_engine.bench.wiki_outcome

reads ``results/wiki_scale_prediction.json`` and ``results/wiki_scale.json``
and writes the computed part of ``results/wiki_scale_outcome.json``, keeping
the notes written by hand in an existing file.

    uv run python -m search_engine.bench.wiki_outcome topics OURS THEIRS

compares DPR's ``nq-test.qa.csv`` (OURS, the questions the run scored) with
Pyserini's ``dpr-nq-test`` topics (THEIRS, anserini-tools'
``topics/topics.dpr.nq.test.jsonl``) and writes
``results/nq_topics_check.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from search_engine.bench.parts_build import GIB, growth

RESULTS = Path(__file__).resolve().parents[3] / "results"
COMPUTED = ("claims", "held", "of", "missed", "not_scored", "values", "cpu", "next_size")


def values(run: dict[str, Any]) -> dict[str, Any]:
    """What the claims are about, from one whole run of ``bench.wiki_scale``.
    A memory value is None where the run could not measure it: a part's peak
    is the part's own only where the kernel's mark was reset between parts,
    and the merge's anonymous memory is read only on Linux."""
    b, ix, parts = run["build_summary"], run["index"], run["parts"]
    own = bool(parts) and all(p.get("peak_is_part") for p in parts)
    anon = b.get("merge_anon_peak_bytes")
    return {
        "whole": run.get("phase") == "done" and not run.get("limit"),
        "passages": ix["docs"],
        "questions": run["retrieval"]["questions"],
        "postings": ix["postings"],
        "file_gb": ix["file_bytes"] / 1e9,
        "part_peak_gib": b["part_peak_rss_bytes"] / GIB if own else None,
        "growth": growth(parts),
        "merge_anon_gib": None if anon is None else anon / GIB,
        "build_peak_gib": b["peak_rss_bytes"] / GIB if own else None,
        "build_s": b["add_build_save_s"],
        "top20": run["retrieval"]["top20"],
        "top100": run["retrieval"]["top100"],
        "query_ms_k10": run["query_time"]["k10"]["mean_ms_median"],
    }


def claim_held(c: dict[str, Any], value: float | None) -> bool | None:
    """None when the value was not measured. ``is``: equal. ``reference`` and
    ``tolerance``: no further from the reference than the tolerance.
    Otherwise inside ``low``..``high``, either of which may be absent."""
    if value is None:
        return None
    if "is" in c:
        return value == c["is"]
    if "reference" in c:
        return abs(value - c["reference"]) <= c["tolerance"]
    return c.get("low", float("-inf")) <= value <= c.get("high", float("inf"))


def score(prediction: dict[str, Any], run: dict[str, Any]) -> list[dict[str, Any]]:
    v = values(run)
    return [
        {**c, "value": v[c["id"]], "held": claim_held(c, v[c["id"]])} for c in prediction["claims"]
    ]


def next_size(rule: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """The prediction's rule for the next size: the merge's anonymous memory a
    passage, measured here, times the next collection's passages, against the
    limit. Without the memory reading there is no decision."""
    anon, docs = run["build_summary"].get("merge_anon_peak_bytes"), run["index"]["docs"]
    if anon is None:
        return {"passages": rule["passages"], "go": None}
    per_doc = anon / docs
    estimate = per_doc * rule["passages"] / GIB
    return {
        "passages": rule["passages"],
        "merge_anon_bytes_per_doc": per_doc,
        "estimated_merge_anon_gib": estimate,
        "merge_anon_limit_gib": rule["merge_anon_limit_gib"],
        "go": estimate <= rule["merge_anon_limit_gib"],
    }


def outcome(prediction: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    if not values(run)["whole"]:
        raise ValueError("the run is not whole: its phase is not done, or it had a limit")
    claims = score(prediction, run)
    return {
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "of": len(claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "values": values(run),
        "cpu": run["machine"]["cpu"],
        "next_size": next_size(prediction["next_size_rule"], run),
    }


TOPICS_URL = (
    "https://raw.githubusercontent.com/castorini/anserini-tools/master/topics/"
    "topics.dpr.nq.test.jsonl"
)


def topics_check(ours: Path, theirs: Path) -> dict[str, Any]:
    """Whether the two files hold the same questions with the same answers, in order."""
    from search_engine import dpr

    a = dpr.load_questions(ours)
    with theirs.open(encoding="utf-8") as f:
        b = [json.loads(line) for line in f if line.strip()]
    qa, qb = [q for q, _ in a], [r["question"] for r in b]

    def digest(xs: list[str]) -> str:
        return hashlib.sha256("\n".join(xs).encode()).hexdigest()

    return {
        "ours_file": ours.name,
        "ours_file_sha256": hashlib.sha256(ours.read_bytes()).hexdigest(),
        "theirs_file": theirs.name,
        "theirs_file_sha256": hashlib.sha256(theirs.read_bytes()).hexdigest(),
        "ours_questions": len(qa),
        "theirs_questions": len(qb),
        "questions_sha256": {"ours": digest(qa), "theirs": digest(qb)},
        "same_questions_in_order": qa == qb,
        "same_question_set": sorted(qa) == sorted(qb),
        "same_answers_in_order": [list(x) for _, x in a] == [r["answer"] for r in b],
    }


def main() -> None:
    if sys.argv[1:2] == ["topics"]:
        ours, theirs, *source = sys.argv[2:]
        out = {"theirs_url": TOPICS_URL, "source": " ".join(source)}
        out.update(topics_check(Path(ours), Path(theirs)))
        (RESULTS / "nq_topics_check.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))
        return
    prediction = json.loads((RESULTS / "wiki_scale_prediction.json").read_text())
    run = json.loads((RESULTS / "wiki_scale.json").read_text())
    path = RESULTS / "wiki_scale_outcome.json"
    notes = json.loads(path.read_text()) if path.exists() else {}
    out = {**outcome(prediction, run), **{k: v for k, v in notes.items() if k not in COMPUTED}}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(
        f"{out['held']} of {out['of']} held; missed {out['missed']}; next {out['next_size']['go']}"
    )


if __name__ == "__main__":
    main()
