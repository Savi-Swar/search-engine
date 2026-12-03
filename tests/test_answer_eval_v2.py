from search_engine.bench.answer_eval_v2 import evaluate


def test_evaluate_rates_and_multihop_coverage() -> None:
    rows = [{"id": "m0", "source_docs": ["a", "b"]}, {"id": "m1", "source_docs": ["c", "d"]}]
    records = [
        {
            "abstained": False,
            "retrieved": ["a", "b", "x"],
            "sentences": [
                {"text": "s1", "citations": ["a"], "judged": [{"doc_id": "a", "supported": True}]},
                {
                    "text": "s2",
                    "citations": ["b", "x"],
                    "judged": [
                        {"doc_id": "b", "supported": False},
                        {"doc_id": "x", "supported": False},
                    ],
                },
            ],
            "unsupported_dropped": ["s3"],
        },
        {"abstained": True, "refused": True, "retrieved": ["c"], "sentences": []},
    ]
    out = evaluate(rows, records, "multihop")
    assert out["questions"] == 2 and out["abstained"] == 1 and out["answered"] == 1
    assert out["refused_after_verification"] == 1 and out["dropped_by_verifier"] == 1
    assert out["final_sentences"] == 2 and out["cited_pairs"] == 3
    assert abs(out["citation_precision_model_judged"] - 1 / 3) < 1e-9
    assert out["unsupported_claim_rate_model_judged"] == 0.5
    assert out["both_sources_retrieved"] == 0.5 and out["both_sources_cited"] == 0.5
    empty = evaluate([], [], "single")
    assert empty["citation_precision_model_judged"] is None
