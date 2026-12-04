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
    frozen = {"corpus": "10 abstracts", "retrieval": "BM25 top-5"}
    p = summarize(questions, records, Named("ans"), Named("judge"), None, frozen, 1.5)
    assert p["num_questions"] == 3 and p["abstained"] == 1
    assert p["cited_pairs"] == 3 and abs(p["citation_precision_model_judged"] - 1 / 3) < 1e-9
    assert p["first_citation_precision_model_judged"] == 0.5
    assert p["sentences_with_a_supported_citation"] == 0.5 and p["sentences_kept"] == 2
    assert p["sentences_dropped_uncited"] == 1
    assert abs(p["retrieval_hit_rate_source_doc_in_top_k"] - 2 / 3) < 1e-9
    assert p["llm"] == "ans" and p["judge"] == "judge" and p["seconds"] == 1.5


class ScriptedLLM:
    """Answers with one sentence citing passage 1; the judge says yes only when
    the passage contains the sentence's key word."""

    name = "scripted"

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        if max_tokens == 3:  # the judge prompt
            passage = user.split("Sentence:")[0]
            return "yes" if "cholesterol" in passage else "no"
        return "Statins lower cholesterol [1]."


def test_run_from_frozen_inputs_needs_no_corpus(tmp_path, monkeypatch):
    import gzip
    import json
    import sys

    from search_engine.bench import answer_eval, util

    def p(d, text):
        return {"doc_id": d, "text": text, "title": d.upper()}

    frozen = {
        "corpus": "two abstracts",
        "retrieval": "BM25 top-2",
        "k": 2,
        "seed": 7,
        "questions": [
            {
                "id": "q000",
                "question": "What do statins do?",
                "source_doc": "a",
                "passages": [p("a", "Statins lower cholesterol."), p("b", "Aspirin.")],
            },
            {
                "id": "q001",
                "question": "What does aspirin do?",
                "source_doc": "b",
                "passages": [p("b", "Aspirin thins blood."), p("a", "Statins.")],
            },
        ],
        "calibration": [
            {
                "sentence": "Statins lower cholesterol.",
                "own": p("a", "Statins lower cholesterol."),
                "random": p("b", "Aspirin thins blood."),
                "neighbour": p("c", "Statins and cholesterol in trials."),
            }
        ],
    }
    inputs = tmp_path / "inputs.json.gz"
    with gzip.open(inputs, "wt") as f:
        json.dump(frozen, f)
    monkeypatch.setattr(answer_eval, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(answer_eval, "default_llm", lambda *a, **k: ScriptedLLM())
    monkeypatch.setattr(answer_eval, "load_corpus", lambda *a: 1 / 0)  # must not be called
    monkeypatch.setattr(
        sys, "argv", ["answer_eval", "--inputs", str(inputs), "--n", "2", "--out", "t"]
    )
    answer_eval.main()
    out = json.loads((tmp_path / "t.json").read_text())
    assert out["num_questions"] == 2 and out["cited_pairs"] == 2
    assert out["citation_precision_model_judged"] == 0.5  # q001 cites a passage without it
    assert out["retrieval_hit_rate_source_doc_in_top_k"] == 1.0
    assert out["judge_calibration"]["true_negative_rate_bm25_neighbour"] == 0.0
    assert out["inputs_file"] == str(inputs) and out["corpus"] == "two abstracts"
    assert (tmp_path / "judgements_t.jsonl").read_text().count("\n") == 2
