import argparse

from search_engine.bench.answer_eval import summarize


class Named:
    def __init__(self, name: str) -> None:
        self.name = name


def test_summarize_counts_pairs_sentences_and_abstentions():
    questions = [
        {"id": "q0", "source_doc": "a"},
        {"id": "q1", "source_doc": "z"},
        {"id": "q2", "source_doc": "c"},
    ]
    records = [
        {
            "qid": "q0",
            "abstained": False,
            "retrieved": ["a", "b"],
            "sentences": [{"text": "S1 [1][2]", "citations": ["a", "b"]}],
            "judged": [
                {"sentence": "S1 [1][2]", "doc_id": "a", "model_supported": True},
                {"sentence": "S1 [1][2]", "doc_id": "b", "model_supported": False},
            ],
            "dropped_uncited": ["no cite"],
        },
        {
            "qid": "q1",
            "abstained": True,
            "retrieved": ["x"],
            "sentences": [],
            "judged": [],
            "dropped_uncited": [],
        },
        {
            "qid": "q2",
            "abstained": False,
            "retrieved": ["c"],
            "sentences": [{"text": "S2 [1]", "citations": ["c"]}],
            "judged": [{"sentence": "S2 [1]", "doc_id": "c", "model_supported": False}],
            "dropped_uncited": [],
        },
    ]
    args = argparse.Namespace(corpus=10, k=5)
    p = summarize(questions, records, Named("ans"), Named("judge"), None, args, 1.5)
    assert p["num_questions"] == 3 and p["abstained"] == 1
    assert p["cited_pairs"] == 3 and abs(p["citation_precision_model_judged"] - 1 / 3) < 1e-9
    assert p["first_citation_precision_model_judged"] == 0.5
    assert p["sentences_with_a_supported_citation"] == 0.5 and p["sentences_kept"] == 2
    assert p["sentences_dropped_uncited"] == 1
    assert abs(p["retrieval_hit_rate_source_doc_in_top_k"] - 2 / 3) < 1e-9
    assert p["llm"] == "ans" and p["judge"] == "judge" and p["seconds"] == 1.5
