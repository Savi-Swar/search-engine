from search_engine.answer import JUDGE_SYSTEM, Passage
from search_engine.answer_v2 import (
    PLAN_SYSTEM,
    REFUSAL,
    answer_v2,
    interleave,
    plan,
    to_json_v2,
)

CORPUS = {
    "a": Passage("a", "BERT is pretrained with masked language modelling.", "BERT"),
    "b": Passage("b", "GPT-2 is pretrained with next-token prediction.", "GPT-2"),
    "c": Passage("c", "Dropout regularises neural networks.", "Dropout"),
}


def retrieve(q: str, k: int) -> list[Passage]:
    words = set(q.lower().replace("?", "").split())
    scored = [(len(words & set(p.text.lower().split())), p) for p in CORPUS.values()]
    return [p for s, p in sorted(scored, key=lambda x: -x[0]) if s][:k]


class Scripted:
    """Plans by splitting on ' and ', drafts a fixed answer, judges by word overlap."""

    name = "scripted"

    def __init__(self, draft: str) -> None:
        self.draft = draft
        self.calls: list[str] = []

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        if system.startswith(PLAN_SYSTEM[:40]):
            self.calls.append("plan")
            q = user.rstrip("?")
            return "\n".join(f"{part} pretraining" for part in q.split(" and ")[-2:])
        if system == JUDGE_SYSTEM:
            self.calls.append("judge")
            passage, sentence = user.split("Sentence:\n")
            key = sentence.split()[0].lower()
            return "yes" if key in passage.lower() else "no"
        self.calls.append("draft")
        return self.draft


def test_plan_splits_and_dedupes() -> None:
    llm = Scripted("")
    assert plan("How do BERT and GPT-2 differ?", llm) == [
        "How do BERT pretraining",
        "GPT-2 differ pretraining",
    ]

    class Echo:
        name = "echo"

        def complete(self, system, user, max_tokens=600):
            return "1. same query\n- same query\n\n"

    assert plan("q", Echo()) == ["same query"]


def test_interleave_round_robin_without_duplicates() -> None:
    a, b, c = CORPUS["a"], CORPUS["b"], CORPUS["c"]
    assert [p.doc_id for p in interleave([[a, c], [b, a]], 8)] == ["a", "b", "c"]
    assert [p.doc_id for p in interleave([[a, c], [b]], 2)] == ["a", "b"]


def test_multi_hop_retrieves_both_and_drops_unsupported() -> None:
    draft = (
        "BERT uses masked language modelling [1]. "
        "GPT-2 uses next-token prediction [2]. "
        "Transformers were invented in 1950 [1]."
    )
    llm = Scripted(draft)
    a = answer_v2("How do BERT and GPT-2 differ", retrieve, llm, k=1)
    assert len(a.queries) == 2
    assert {p.doc_id for p in a.passages} == {"a", "b"}
    assert [s.text for s in a.sentences] == [
        "BERT uses masked language modelling [1].",
        "GPT-2 uses next-token prediction [2].",
    ]
    assert a.unsupported == ["Transformers were invented in 1950 [1]."]
    assert not a.refused and not a.abstained
    assert llm.calls.count("judge") == 3


def test_refuses_when_nothing_verifies() -> None:
    a = answer_v2("dropout", retrieve, Scripted("Bananas are yellow [1]."), max_hops=1)
    assert a.refused and a.abstained and a.sentences == []
    out = to_json_v2(a)
    assert out["answer"] == REFUSAL and out["unsupported_dropped"] == ["Bananas are yellow [1]."]


def test_model_abstention_is_not_a_refusal() -> None:
    a = answer_v2(
        "dropout", retrieve, Scripted("I don't know based on these passages."), max_hops=1
    )
    assert a.abstained and not a.refused


def test_citations_cut_to_supporting_passages() -> None:
    llm = Scripted("BERT uses masking [1][2].")
    a = answer_v2("How do BERT and GPT-2 differ", retrieve, llm, k=1)
    assert a.sentences[0].citations == [1]
