"""Answer layer v2: multi-hop retrieval, sentence verification, refusal.

v1 (:mod:`search_engine.answer`) retrieves once for the question, asks the
model for a cited answer and drops sentences without a valid citation. Its
weak spots, measured in ``bench/answer_eval.py``: a question about two things
gets passages about one; and a sentence can carry a citation the passage does
not support, which v1 cannot see.

v2 adds three steps around the same drafting prompt:

1. **Plan.** The model is asked whether the question needs facts about more
   than one thing; if so it lists up to ``max_hops`` short search queries.
   Each is retrieved separately and the passage lists are interleaved, so both
   halves of a comparison reach the drafting step.
2. **Verify.** Every drafted sentence is checked against its cited passages
   with the same yes/no entailment prompt the eval's judge uses
   (:func:`search_engine.answer.supports`); a sentence stays if at least one
   cited passage supports it, and its citations are cut to the ones that do.
3. **Refuse.** If no sentence survives, the answer is a refusal ("not
   supported by the retrieved passages"), not a weaker answer.

The verifier is a model too, so verification moves errors rather than removing
them; ``bench/answer_eval_v2.py`` measures the result with a judge that is a
different model from the verifier, and reports the unsupported-claim rate next
to the abstention rate (a layer that refuses everything has no unsupported
claims).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from search_engine.answer import LLM, Answer, Passage, Sentence, answer, supports, to_json

PLAN_SYSTEM = """You prepare search queries for a question about research papers.
If the question asks about one thing, output the question unchanged on one line.
If answering needs facts about two or more different things (for example a
comparison, or a method and the problem it was applied to), output one short
search query per thing, one per line, at most {max_hops} lines. Output only the
queries."""

REFUSAL = "Not supported by the retrieved passages."

Retriever = Callable[[str, int], list[Passage]]


@dataclass
class AnswerV2(Answer):
    queries: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)  # drafted, cited, failed verification
    refused: bool = False  # drafted something, none of it verified


def plan(question: str, llm: LLM, max_hops: int = 2) -> list[str]:
    raw = llm.complete(PLAN_SYSTEM.format(max_hops=max_hops), question, max_tokens=80)
    queries = []
    for line in raw.splitlines():
        q = line.strip().lstrip("-*0123456789.) ").strip().strip('"')
        if q and q.lower() not in {x.lower() for x in queries}:
            queries.append(q)
    queries = queries[:max_hops]
    return queries or [question]


def interleave(lists: Sequence[Sequence[Passage]], limit: int) -> list[Passage]:
    """Round-robin merge without duplicate documents, at most ``limit``."""
    out: list[Passage] = []
    seen: set[str] = set()
    for rank in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if rank < len(x) and x[rank].doc_id not in seen:
                seen.add(x[rank].doc_id)
                out.append(x[rank])
                if len(out) == limit:
                    return out
    return out


def verify(draft: Answer, verifier: LLM) -> tuple[list[Sentence], list[str]]:
    kept: list[Sentence] = []
    unsupported: list[str] = []
    for s in draft.sentences:
        good = [c for c in s.citations if supports(verifier, s.text, draft.passages[c - 1])]
        if good:
            kept.append(Sentence(s.text, good))
        else:
            unsupported.append(s.text)
    return kept, unsupported


def answer_v2(
    question: str,
    retrieve: Retriever,
    llm: LLM,
    verifier: LLM | None = None,
    k: int = 5,
    max_hops: int = 2,
    max_passages: int = 8,
    max_sentences: int = 4,
) -> AnswerV2:
    """Plan, retrieve per query, draft with v1's prompt, verify, refuse if
    nothing is supported. ``verifier`` defaults to the drafting model."""
    verifier = verifier or llm
    queries = plan(question, llm, max_hops) if max_hops > 1 else [question]
    if len(queries) == 1:
        passages = retrieve(queries[0], k)
    else:
        passages = interleave([retrieve(q, k) for q in queries], max_passages)
    draft = answer(question, passages, llm, max_sentences)
    if draft.abstained:
        return AnswerV2(
            question, [], draft.passages, draft.raw, draft.dropped, True, queries=queries
        )
    kept, unsupported = verify(draft, verifier)
    refused = not kept
    return AnswerV2(
        question,
        kept,
        draft.passages,
        draft.raw,
        draft.dropped,
        abstained=refused,
        queries=queries,
        unsupported=unsupported,
        refused=refused,
    )


def to_json_v2(a: AnswerV2) -> dict:
    out = to_json(a)
    out.update(
        {
            "answer": REFUSAL if a.refused else out["answer"],
            "queries": a.queries,
            "unsupported_dropped": a.unsupported,
            "refused": a.refused,
        }
    )
    return out
