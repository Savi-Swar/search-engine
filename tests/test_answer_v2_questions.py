"""The 1,000-question set's samplers (DESIGN.md 2.6, 'Running it')."""

from __future__ import annotations

import json

import pytest

from search_engine.bench.answer_v2_questions import (
    GEN_SYSTEM,
    MULTI_SYSTEM,
    OOC_POOL,
    SEEDS,
    SIZES,
    Sampler,
    _order,
    classify,
    export_inputs,
    generate_all,
    generate_multihop,
    generate_out_of_corpus,
    generate_single,
    normalize,
    ooc_pool,
    sha256_lines,
    write_gzip_json,
    write_jsonl,
)

IDS = [f"d{i:02d}" for i in range(40)]
TITLES = {d: f"Title {d}" for d in IDS}
TEXTS = {d: f"Abstract of {d}. It has sentences." for d in IDS}


class Scripted:
    """Answers by the first doc id it finds in the prompt; ``script`` maps an id
    to its reply, default a good question naming the id."""

    name = "scripted"

    def __init__(self, script: dict[str, str] | None = None) -> None:
        self.script = script or {}
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        self.prompts.append((system, user))
        d = next(x for x in IDS + [f"o{i:02d}" for i in range(40)] if x in user)
        return self.script.get(d, f'"What does {d} show?"\nextra line')


def search_finds_named(q: str, k: int) -> list[str]:
    """A question naming a doc retrieves it first; an abstract's own text finds
    itself, then the next id (its 'neighbour')."""
    if "never" in q:
        return []
    named = [d for d in IDS if d in q]
    if q.startswith("Title "):
        d = named[0]
        nxt = IDS[(IDS.index(d) + 1) % len(IDS)]
        return [d, nxt, IDS[(IDS.index(d) + 2) % len(IDS)]][:k]
    return (named + [d for d in IDS if d not in named])[:k]


@pytest.mark.parametrize(
    ("q", "verdict"),
    [
        ("What does X show?", "ok"),
        ("", "refusal"),
        ("What does X show", "refusal"),
        ("I cannot write a question about this?", "refusal"),
        ("Sorry, which abstract?", "refusal"),
        ("As an AI, what?", "refusal"),
        ("what does y  SHOW?!?", "repeat"),
    ],
)
def test_classify(q: str, verdict: str):
    assert classify(q, {normalize("What does Y show?!")}) == verdict


def test_single_replaces_refusals_and_repeats_and_skips_unretrieved_sources():
    order = _order(TEXTS, SEEDS["single_new"])
    refused, repeated, unretrieved = order[0], order[1], order[2]
    llm = Scripted(
        {
            refused: "I'm sorry, I can't do that.",
            repeated: "What does the existing question ask?",
            unretrieved: "What is never retrieved here?",
        }
    )
    existing = [{"source_doc": order[3], "question": "What does the existing question ask?"}]
    sampler = Sampler(existing)
    rows = generate_single(llm, search_finds_named, TITLES, TEXTS, sampler, n=5)
    assert [r["id"] for r in rows] == [f"s{i:03d}" for i in range(5)]
    srcs = [r["source_doc"] for r in rows]
    # Drawn in seed order, skipping the three rejected draws and the existing source.
    assert srcs == [d for d in order if d not in {refused, repeated, unretrieved, order[3]}][:5]
    assert sampler.counts["single_new"] == {
        "refusal": 1,
        "repeat": 1,
        "source_not_in_top_k": 1,
        "accepted": 5,
    }
    assert all(r["question"] == f"What does {r['source_doc']} show?" for r in rows)
    assert llm.prompts[0][0] == GEN_SYSTEM
    assert llm.prompts[0][1].startswith(f"Title: {TITLES[order[0]]}\n\nAbstract: ")


def test_multihop_uses_the_neighbour_and_never_reuses_a_source():
    sampler = Sampler([{"source_doc": "d05", "question": "Old?"}])
    rows = generate_multihop(Scripted(), search_finds_named, TITLES, TEXTS, sampler, n=8)
    used = [d for r in rows for d in r["source_docs"]]
    assert len(used) == len(set(used)) == 16 and "d05" not in used
    for r in rows:
        i, j = r["source_docs"]
        assert j == IDS[(IDS.index(i) + 1) % len(IDS)]
    assert sampler.counts["multihop"]["accepted"] == 8
    assert sampler.counts["multihop"].get("neighbour_already_used", 0) > 0
    assert Scripted().prompts == [] and MULTI_SYSTEM.startswith("You are given two")


def test_sets_are_disjoint_deterministic_and_counted():
    pool = [
        (f"o{i:02d}", "math.CO" if i % 2 else "cs.LG", f"Ooc title o{i:02d}. Text.")
        for i in range(40)
    ]
    pool = ooc_pool(pool, size=15)
    assert len(pool) == 15 and all(not c.startswith("cs.") for _, c, _ in pool)
    existing = [{"source_doc": "d00", "question": "What does d00 show?"}]
    sizes = {"single_new": 6, "multihop": 4, "out_of_corpus": 5}
    a = generate_all(Scripted(), search_finds_named, TITLES, TEXTS, pool, existing, sizes)
    b = generate_all(Scripted(), search_finds_named, TITLES, TEXTS, pool, existing, sizes)
    assert a == b
    sets, record = a
    srcs = [r["source_doc"] for r in sets["single_new"] + sets["out_of_corpus"]] + [
        d for r in sets["multihop"] for d in r["source_docs"]
    ]
    assert len(srcs) == len(set(srcs)) and "d00" not in srcs
    assert record["sizes"] == sizes and record["existing_questions"] == 1
    assert record["counts"]["single_new"]["accepted"] == 6
    assert record["model_calls"] >= 15
    assert all(r["source_category"] == "math.CO" for r in sets["out_of_corpus"])


def test_running_out_of_draws_is_an_error_not_a_short_set():
    llm = Scripted({d: "Not a question" for d in IDS})
    with pytest.raises(RuntimeError, match="only 0 of 3"):
        generate_single(llm, search_finds_named, TITLES, TEXTS, Sampler(), n=3)
    with pytest.raises(RuntimeError):
        generate_out_of_corpus(Scripted(), [("o01", "math.CO", "o01 text")], Sampler(), n=2)


def test_export_freezes_each_questions_top_k_and_the_files_hash(tmp_path):
    sets = {"single": [{"id": "q000", "question": "What does d07 show?", "source_doc": "d07"}]}
    frozen = export_inputs(sets, search_finds_named, TITLES, TEXTS, k=3)
    (row,) = frozen["sets"]["single"]
    assert row["source_doc"] == "d07" and frozen["k"] == 3
    assert [p["doc_id"] for p in row["passages"]] == ["d07", "d00", "d01"]
    assert row["passages"][0] == {"doc_id": "d07", "title": TITLES["d07"], "text": TEXTS["d07"]}
    path = tmp_path / "q.jsonl"
    write_jsonl(path, sets["single"])
    import hashlib

    assert sha256_lines(sets["single"]) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.read_text()) == sets["single"][0]


def test_a_question_repeated_within_the_new_sets_is_replaced():
    order = _order(TEXTS, SEEDS["single_new"])
    llm = Scripted({order[0]: "What is shared?", order[1]: "what is SHARED ?"})
    sampler = Sampler()
    rows = generate_single(
        llm,
        lambda q, k: order[:k] if "shared" in q.lower() else search_finds_named(q, k),
        TITLES,
        TEXTS,
        sampler,
        n=3,
    )
    assert [r["source_doc"] for r in rows][:1] == [order[0]]
    assert order[1] not in [r["source_doc"] for r in rows]
    assert sampler.counts["single_new"]["repeat"] == 1


def test_draw_order_is_a_seeded_shuffle_not_the_sorted_ids():
    order = _order(TEXTS, 12)
    assert sorted(order) == sorted(IDS) and order != sorted(IDS)
    assert order == _order(reversed(IDS), 12)  # independent of input order
    assert _order(TEXTS, 13) != order


def test_the_plan_constants_are_the_notes():
    assert SIZES == {"single_new": 400, "multihop": 250, "out_of_corpus": 150}
    assert SEEDS == {"single_new": 12, "multihop": 13, "out_of_corpus": 14}
    assert OOC_POOL == 3000


def test_ooc_pool_is_every_non_cs_primary_dotted_or_not():
    rows = [
        ("a", "cs.LG", "t"),
        ("b", "astro-ph", "t"),
        ("c", "hep-th gr-qc", "t"),
        ("d", "math.CO", "t"),
        ("e", "cs.CL stat.ML", "t"),
        ("f", "quant-ph", "t"),
    ]
    assert ooc_pool(rows, size=3) == [
        ("b", "astro-ph", "t"),
        ("c", "hep-th", "t"),
        ("d", "math.CO", "t"),
    ]


def test_a_source_ranked_sixth_is_skipped_at_top_5():
    order = _order(TEXTS, SEEDS["single_new"])
    sixth = order[0]

    def search(q: str, k: int) -> list[str]:
        named = search_finds_named(q, len(IDS))
        if sixth in q:
            named = [d for d in named if d != sixth]
            named = [*named[:5], sixth, *named[5:]]
        return named[:k]

    sampler = Sampler()
    rows = generate_single(Scripted(), search, TITLES, TEXTS, sampler, n=3)
    assert sixth not in [r["source_doc"] for r in rows]
    assert sampler.counts["single_new"]["source_not_in_top_k"] == 1


def test_gzip_output_has_no_name_and_no_time(tmp_path):
    import gzip
    import time

    a, b = tmp_path / "a.json.gz", tmp_path / "sub" / "b.json.gz"
    b.parent.mkdir()
    write_gzip_json(a, {"x": 1})
    real = time.time
    try:
        time.time = lambda: real() + 86_400
        write_gzip_json(b, {"x": 1})
    finally:
        time.time = real
    raw = a.read_bytes()
    assert raw == b.read_bytes() and raw[4:8] == bytes(4) and not raw[3] & 0x08
    assert gzip.decompress(raw) == b'{"x": 1}\n'
