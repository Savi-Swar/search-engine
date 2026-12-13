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


def test_generate_then_export_inputs_through_the_cli(tmp_path, monkeypatch) -> None:
    """--generate writes the three new sets and the generation record, and
    --export-inputs freezes all four sets with their top-k, byte-for-byte
    reproducibly. Corpus, index and model are fakes; the wiring is real."""
    import gzip
    import hashlib
    import json
    import sys

    import search_engine.bench.answer_eval_v2 as ev
    import search_engine.bench.answer_v2_questions as aq
    import search_engine.bench.embed as embed

    ids = [f"d{i:02d}" for i in range(60)]
    titles = {d: f"Title {d}" for d in ids}
    texts = {d: f"Abstract of {d}." for d in ids}

    class Index:
        def search(self, q, k):
            named = [d for d in ids if d in q]
            rest = [d for d in ids if d not in named]
            if q.startswith("Title "):
                i = ids.index(named[0])
                return [(ids[(i + j) % len(ids)], 1.0) for j in range(k)]
            return [(d, 1.0) for d in (named + rest)[:k]]

    class Model:
        name = "fake"

        def complete(self, system, user, max_tokens=600):
            d = next(x for x in ids + [f"o{i:02d}" for i in range(20)] if x in user)
            return f"What does {d} show?"

        def digest(self):
            return "sha256:fake"

    (tmp_path / "questions.jsonl").write_text(
        json.dumps({"id": "q000", "question": "What does d00 show?", "source_doc": "d00"}) + "\n"
    )
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(ev, "GENERATION", tmp_path / "generation_answer_v2.json")
    monkeypatch.setattr(ev, "load_corpus", lambda n: (titles, texts))
    monkeypatch.setattr(ev, "build_index", lambda *a: Index())
    monkeypatch.setattr(ev, "ollama", lambda m: Model())
    monkeypatch.setattr(ev, "machine", lambda: {"fake": True})
    monkeypatch.setattr(
        embed,
        "_iter_rows",
        lambda: iter([(f"o{i:02d}", "math.CO", f"o{i:02d} t.") for i in range(20)]),
    )
    small = {"single_new": 5, "multihop": 3, "out_of_corpus": 4}
    real = aq.generate_all
    monkeypatch.setattr(ev, "generate_all", lambda *a: real(*a, sizes=small))

    monkeypatch.setattr(sys, "argv", ["x", "--generate"])
    ev.main()
    record = json.loads((tmp_path / "generation_answer_v2.json").read_text())
    assert record["sizes"] == small and record["digests"] == {"fake": "sha256:fake"}
    for kind, n in small.items():
        rows = ev.load_set(kind, None)
        assert len(rows) == n
        raw = (tmp_path / ev.SETS[kind]).read_bytes()
        assert record["files"][kind]["sha256"] == hashlib.sha256(raw).hexdigest()

    out = tmp_path / "inputs.json.gz"
    monkeypatch.setattr(sys, "argv", ["x", "--export-inputs", str(out)])
    ev.main()
    first = out.read_bytes()
    ev.main()
    assert out.read_bytes() == first  # mtime 0: same inputs, same bytes
    # Session 2 re-exports to another path and compares bytes with the committed file.
    other = tmp_path / "elsewhere" / "check.json.gz"
    other.parent.mkdir()
    monkeypatch.setattr(sys, "argv", ["x", "--export-inputs", str(other)])
    ev.main()
    assert other.read_bytes() == first
    frozen = json.loads(gzip.decompress(first))
    assert {k: len(v) for k, v in frozen["sets"].items()} == {"single": 1, **small}
    q = frozen["sets"]["single_new"][0]
    assert q["passages"][0]["doc_id"] == q["source_doc"] and len(q["passages"]) == 5
    assert frozen["question_files"]["multihop"]["sha256"] == record["files"]["multihop"]["sha256"]


def test_every_search_is_stored_with_its_answer(tmp_path, monkeypatch) -> None:
    """DESIGN.md 2.6, 'Running it': the ids each query returned are stored with
    the answer, sub-queries included, and reset between questions."""
    import json
    import sys
    from types import SimpleNamespace

    import search_engine.bench.answer_eval_v2 as ev

    ids = [f"d{i}" for i in range(8)]

    class Index:
        def search(self, q, k):
            start = len(q) % len(ids)
            return [(ids[(start + j) % len(ids)], 1.0) for j in range(k)]

    hops = []

    def fake_v2(q, retrieve, llm, verifier, k, max_hops):
        hops.append(max_hops)
        queries = [q] if q.endswith("one?") or max_hops == 1 else [f"{q} part a", f"{q} part b"]
        passages = [p for x in queries for p in retrieve(x, k)]
        return SimpleNamespace(
            sentences=[],
            abstained=True,
            passages=passages,
            raw="",
            queries=queries,
            refused=True,
            unsupported=[],
        )

    rows = [{"id": "q0", "question": "Just one?"}, {"id": "q1", "question": "Two hops?"}]
    (tmp_path / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    saved = {}
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(ev, "load_corpus", lambda n: ({d: d for d in ids}, {d: d for d in ids}))
    monkeypatch.setattr(ev, "build_index", lambda *a: Index())

    class Model:
        def __init__(self, name):
            self.name = name

        def digest(self):
            return "x"

    monkeypatch.setattr(ev, "ollama", Model)
    monkeypatch.setattr(ev, "machine", lambda: {})
    monkeypatch.setattr(ev, "answer_v2", fake_v2)
    monkeypatch.setattr(ev, "save", lambda name, payload: saved.setdefault(name, payload))
    monkeypatch.setattr(sys, "argv", ["x", "--layer", "v2", "--sets", "single", "--k", "3"])
    ev.main()
    q0, q1 = saved["answer_v2_eval"]["answers"]["single"]
    index = Index()
    assert q0["query_hits"] == [
        {"query": "Just one?", "k": 3, "ids": [d for d, _ in index.search("Just one?", 3)]}
    ]
    assert [h["query"] for h in q1["query_hits"]] == ["Two hops? part a", "Two hops? part b"]
    for h in q1["query_hits"]:
        assert h["ids"] == [d for d, _ in index.search(h["query"], 3)]
    assert hops == [2, 2] and saved["answer_v2_eval"]["max_hops"] == 2
    # Planner off: --max-hops reaches answer_v2 and the file records it.
    saved.clear()
    argv = ["x", "--layer", "v2", "--sets", "single", "--k", "3", "--max-hops", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    ev.main()
    assert hops[2:] == [1, 1] and saved["answer_v2_eval"]["max_hops"] == 1
    _, q1 = saved["answer_v2_eval"]["answers"]["single"]
    assert q1["queries"] == ["Two hops?"]
