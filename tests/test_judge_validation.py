import pytest

from search_engine.bench.judge_validation import (
    MAX_PASSAGE,
    alce_items,
    attribution_bench_items,
    confusion,
)


def _pair(text, title, passage, score):
    cite = {"title": title, "text": passage, "citation_precision_score": score}
    return {"text": text, "citations": [cite]}


def _alce(score_a, score_b):
    run1 = {
        "q1": {"sentences": [_pair("S [1].", "T", "P", score_a), _pair("U [2].", "T2", "Q", 1.0)]}
    }
    run2 = {"q1": {"sentences": [_pair("S [1].", "T", "P", score_b)]}}
    return {"asqa": {"run1": run1, "run2": run2}}


def test_alce_supported_means_full_support_and_duplicates_collapse():
    items, info = alce_items(_alce(2, 2))
    assert info == {"distinct_pairs": 2, "dropped_conflicting": 0}
    by = {i["sentence"]: i for i in items}
    assert by["S [1]."]["human_supported"] is True
    assert by["U [2]."]["human_supported"] is False  # partial support is not support


def test_alce_conflicting_scores_are_dropped():
    items, info = alce_items(_alce(2, 0))
    assert info["dropped_conflicting"] == 1
    assert [i["sentence"] for i in items] == ["U [2]."]


def test_attribution_bench_filters_licence_evidence_and_window():
    def row(i, src, refs, label="attributable", claim="c"):
        return {
            "id": i,
            "src_dataset": src,
            "references": refs,
            "claim": claim,
            "attribution_label": label,
        }

    rows = [
        row("a", "ExpertQA", ["e1", "e2"]),
        row("b", "LFQA", ["e"]),  # no licence upstream
        row("c", "BEGIN", ["e"]),
        row("d", "HAGRID", []),  # no evidence
        row("e", "HAGRID", ["x" * (MAX_PASSAGE + 1)]),  # would be truncated
        row("f", "HAGRID", ["e"], label="not attributable"),
        row("a", "ExpertQA", ["e1"]),  # duplicate id
    ]
    items, skipped = attribution_bench_items(rows)
    assert [(i["qid"], i["human_supported"]) for i in items] == [("a", True), ("f", False)]
    assert items[0]["passage"] == "e1\n\ne2"
    assert skipped == {
        "source LFQA": 1,
        "source BEGIN": 1,
        "no evidence": 1,
        "evidence longer than the judge window": 1,
        "duplicate id": 1,
    }


def test_confusion_against_human_labels():
    human = [True, True, True, False, False, False]
    judge = [True, True, False, True, False, False]
    m = confusion(human, judge)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"]["value"] == pytest.approx(2 / 3)
    assert m["recall"]["value"] == pytest.approx(2 / 3)
    assert m["specificity"]["value"] == pytest.approx(2 / 3)
    assert m["cohen_kappa"] == pytest.approx(1 / 3)
    lo, hi = m["precision"]["wilson95"]
    assert lo < 2 / 3 < hi


def test_run_writes_metrics_per_source(tmp_path, monkeypatch):
    import gzip
    import json

    import search_engine.bench.judge_validation as jv

    items = [
        {
            "id": "v0",
            "source": "ALCE-asqa",
            "sentence": "a",
            "title": "t",
            "passage": "yes",
            "human_score": 2,
            "human_supported": True,
        },
        {
            "id": "v1",
            "source": "ALCE-asqa",
            "sentence": "b",
            "title": "t",
            "passage": "no",
            "human_score": 1,
            "human_supported": False,
        },
        {
            "id": "v2",
            "source": "HAGRID",
            "sentence": "c",
            "title": "",
            "passage": "yes",
            "human_score": "not attributable",
            "human_supported": False,
        },
    ]
    path = tmp_path / "items.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump({"items": items, "sources": {}, "selection": {}}, f)

    class Scripted:
        name = "scripted"

        def complete(self, system, user, max_tokens=None):
            return "yes" if "yes" in user.split("Sentence:")[0] else "no"

    saved = {}
    monkeypatch.setattr(jv, "default_llm", lambda: Scripted())
    monkeypatch.setattr(jv, "save", lambda name, p: saved.setdefault(name, p) and name)
    jv.run(path, "out", None)
    m = saved["out"]["metrics"]
    assert (m["all"]["tp"], m["all"]["fp"], m["all"]["tn"]) == (1, 1, 1)
    assert m["ALCE"]["n"] == 2 and m["HAGRID"]["n"] == 1
    # with partial support counted as support, v1 is human-supported: no true negatives left
    assert saved["out"]["metrics_alce_partial_as_supported"]["tn"] == 0


def test_scifact_support_only_counts_and_window():
    from search_engine.bench.judge_validation import scifact_items

    corpus = {
        1: {"title": "T1", "abstract": ["A short", "abstract."]},
        2: {"title": "T2", "abstract": ["x" * (MAX_PASSAGE + 1)]},
        3: {"title": "T3", "abstract": ["Other."]},
    }
    claims = [
        {"id": 7, "split": "train", "claim": "c1", "cited_doc_ids": [1, 2],
         "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}},
        {"id": 8, "split": "dev", "claim": "c2", "cited_doc_ids": [1, 3],
         "evidence": {"1": [{"sentences": [1], "label": "CONTRADICT"}]}},
    ]  # fmt: skip
    items, skipped = scifact_items(claims, corpus)
    got = [(i["qid"], i["human_score"], i["human_supported"]) for i in items]
    assert got == [
        ("scifact-train-7-1", "SUPPORT", True),
        ("scifact-dev-8-1", "CONTRADICT", False),
        ("scifact-dev-8-3", "NOINFO", False),  # cited, no rationale: not supported
    ]
    assert items[0]["passage"] == "A short abstract." and items[0]["title"] == "T1"
    assert skipped == {"abstract longer than the judge window": 1}


def test_expertqa_labels_markers_and_single_evidence():
    from search_engine.bench.judge_validation import expertqa_items

    def claim(text, support, evidence):
        return {"claim_string": text, "support": support, "evidence": evidence}

    rows = [
        {
            "metadata": {"field": "Physics and Astronomy"},
            "answers": {
                "rr_gs_gpt4": {
                    "claims": [
                        claim("Light bends [1].", "Complete", ["[1] https://a.b\n\nLight bends."]),
                        claim("Mass warps [2].", "Partial", ["[2] https://d.e\n\nIt warps."]),
                        claim("Two sources [1][2].", "Complete", ["e1", "e2"]),
                        claim("Unsure.", "N/A", ["e"]),
                        claim("Link only [3].", "Complete", ["[3] https://only.url"]),
                    ]
                },
            },
        },
        {"metadata": {"field": "Law"}, "answers": {"gpt4": {"claims": None}}},
    ]
    items, skipped = expertqa_items(rows)
    got = [(i["sentence"], i["passage"], i["human_supported"], i["science"]) for i in items]
    assert got == [
        ("Light bends.", "Light bends.", True, True),
        ("Mass warps.", "It warps.", False, True),  # partial support is not support
    ]
    assert skipped == {
        "not exactly one cited evidence": 1,
        "label N/A": 1,
        "empty evidence": 1,
    }
