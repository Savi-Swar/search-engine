"""Absence claims ("not measured", "has not run", "not claimed") in README.md
and docs/index.html must each name the results file that would contradict
them, and --check fails once that file exists (search_engine.readme)."""

import tomllib

from search_engine import readme
from search_engine.readme import (
    ABSENCES,
    NO_FILE_LIMIT,
    PAGES,
    README,
    check_absences,
    prose_mask,
)


def manifest() -> dict:
    return tomllib.loads(ABSENCES.read_text())


def texts() -> dict[str, str]:
    return {"README.md": README.read_text(), "docs/index.html": PAGES.read_text()}


def entry(near: str, globs=None, none=None, file=None) -> dict:
    e = {"near": near}
    if file:
        e["file"] = file
    if globs is not None:
        e["contradicted_by"] = globs
    if none is not None:
        e["none"] = none
    return e


def no_files(pattern: str) -> list[str]:
    return []


def test_every_absence_claim_is_registered_and_uncontradicted():
    assert check_absences(texts(), manifest()) == []


def test_an_unregistered_claim_is_caught_with_its_line():
    text = "# Title\n\nLatency under load was not measured.\n"
    problems = check_absences({"README.md": text}, {"a": []}, no_files)
    assert problems == [
        "README.md:3: absence claim 'not measured' has no entry in tests/readme_absences.toml"
    ]


def test_a_claim_is_caught_once_its_file_exists():
    text = "The 100 million point is not measured.\n"
    m = {"a": [entry("The 100 million point is not measured", ["results/deep100m*.json"])]}
    assert check_absences({"README.md": text}, m, no_files) == []
    problems = check_absences({"README.md": text}, m, lambda g: ["results/deep100m_ours.json"])
    assert len(problems) == 1
    assert "contradicted by results/deep100m_ours.json" in problems[0]


def test_the_audits_stale_claims_are_caught_against_the_real_results():
    # Two of the stale lines Verifier 3's audit found (README:1294, :1519 of
    # 2026-12-29), each with the file that had already answered it.
    text = (
        "Its test with simulated users is planned in DESIGN.md and has not run.\n"
        "Only the first was fine-tuned in pool; the second has no SciFact run.\n"
    )
    m = {
        "a": [
            entry("is planned in DESIGN.md and has not run", ["results/ltr_served_outcome.json"]),
            entry("the second has no SciFact run", ["results/reranker_finetune_inpool.json"]),
        ]
    }
    problems = check_absences({"README.md": text}, m)
    assert len(problems) == 2
    assert "contradicted by results/ltr_served_outcome.json" in problems[0]
    assert "contradicted by results/reranker_finetune_inpool.json" in problems[1]


def test_an_entry_must_hold_its_phrase_once():
    text = "Throughput was not measured. Throughput was not measured.\n"
    m = {"a": [entry("Throughput was not measured", ["results/x*.json"])]}
    problems = check_absences({"README.md": text}, m, no_files)
    assert "occurs 2 times in README.md" in problems[0]


def test_an_entry_without_a_phrase_is_stale():
    text = "Throughput was measured on four runners.\n"
    m = {"a": [entry("Throughput was measured", ["results/x*.json"])]}
    problems = check_absences({"README.md": text}, m, no_files)
    assert problems == ["absence entry 'Throughput was measured' holds no absence phrase: drop it"]


def test_an_entry_needs_files_or_a_reason_not_both():
    text = "It was not run.\n"
    for e in (entry("It was not run"), entry("It was not run", ["results/a*.json"], "why")):
        problems = check_absences({"README.md": text}, {"a": [e]}, no_files)
        assert problems == [
            "absence entry 'It was not run' needs contradicted_by or unchanged, or none; not both"
        ]


def test_files_must_be_results():
    text = "It was not run.\n"
    m = {"a": [entry("It was not run", ["docs/*.json"])]}
    problems = check_absences({"README.md": text}, m, no_files)
    assert problems == ["absence entry 'It was not run': 'docs/*.json' is not under results/"]


def test_entries_without_a_file_only_fall():
    m = manifest()
    n_none = sum(1 for e in m["a"] if e.get("none"))
    assert n_none == NO_FILE_LIMIT, "lower NO_FILE_LIMIT to the manifest's count"
    lines = [f"Case {i} was not run." for i in range(NO_FILE_LIMIT + 1)]
    m = {"a": [entry(f"Case {i} was not run", none="a label") for i in range(len(lines))]}
    problems = check_absences({"README.md": "\n".join(lines)}, m, no_files)
    assert problems == [
        f"{NO_FILE_LIMIT + 1} absence entries name no file (limit {NO_FILE_LIMIT}):"
        " name the results file that would contradict a new claim"
    ]


def test_code_and_generated_tables_are_not_prose_but_pages_are_read_whole():
    md = (
        "Run `x --not-run` here.\n"
        "<!-- BEGIN GENERATED: t -->\n| a | not run |\n<!-- END GENERATED: t -->\n"
    )
    assert check_absences({"README.md": md}, {"a": []}, no_files) == []
    html = '<script>const s = "not measured";</script>\n'
    problems = check_absences({"docs/index.html": html}, {"a": []}, no_files)
    assert problems == [
        "docs/index.html:1: absence claim 'not measured' has no entry in tests/readme_absences.toml"
    ]


def test_masking_keeps_offsets_and_lines():
    text = "a\n```\ncode not run\n```\nb not measured\n"
    masked = prose_mask(text)
    assert len(masked) == len(text)
    assert masked.count("\n") == text.count("\n")
    assert "not run" not in masked
    assert masked.index("not measured") == text.index("not measured")


def test_globs_match_committed_results():
    assert readme.results_matching("results/ltr_served_outcome.json") == [
        "results/ltr_served_outcome.json"
    ]
    assert readme.results_matching("results/deep100m*.json") == []


def test_a_phrase_cut_by_an_entrys_end_is_not_covered():
    text = "The cost was not measured under load.\n"
    m = {"a": [entry("The cost was not", ["results/x*.json"])]}
    problems = check_absences({"README.md": text}, m, no_files)
    assert problems == [
        "absence entry 'The cost was not' holds no absence phrase: drop it",
        "README.md:1: absence claim 'not measured' has no entry in tests/readme_absences.toml",
    ]


def test_check_reads_the_absence_manifest(tmp_path, monkeypatch):
    empty = tmp_path / "absences.toml"
    empty.write_text("")
    monkeypatch.setattr(readme, "ABSENCES", empty)
    problems = readme.check()
    assert problems
    assert all("has no entry in tests/readme_absences.toml" in p for p in problems)


def pin(near: str, path: str, sha: str) -> dict:
    return {"near": near, "unchanged": {path: sha}}


def test_a_rewritten_pinned_file_is_caught():
    # A re-run that writes its default output name rewrites the file in place,
    # which no existence glob sees (Verifier 3, PR 145).
    text = "This is one run, not repeated.\n"
    m = {"a": [pin("one run, not repeated", "results/xproc_scale_nq.json", "a" * 64)]}
    assert check_absences({"README.md": text}, m, no_files, lambda p: "a" * 64) == []
    problems = check_absences({"README.md": text}, m, no_files, lambda p: "b" * 64)
    assert problems == [
        "README.md: results/xproc_scale_nq.json changed since absence claim"
        " 'one run, not repeated' was written: re-read the claim against it,"
        " then update its sha256"
    ]


def test_a_pinned_file_must_exist_and_be_results():
    text = "This is one run, not repeated.\n"
    m = {"a": [pin("one run, not repeated", "results/gone.json", "a" * 64)]}
    problems = check_absences({"README.md": text}, m, no_files, lambda p: None)
    assert problems == [
        "absence entry 'one run, not repeated': pinned results/gone.json does not exist"
    ]
    m = {"a": [pin("one run, not repeated", "docs/api.json", "a" * 64)]}
    problems = check_absences({"README.md": text}, m, no_files, lambda p: "a" * 64)
    assert problems == [
        "absence entry 'one run, not repeated': 'docs/api.json' is not under results/"
    ]


def test_pins_read_the_committed_bytes():
    sha = readme.file_sha256("results/xproc_scale_nq.json")
    assert sha == next(
        e["unchanged"]["results/xproc_scale_nq.json"]
        for e in manifest()["a"]
        if "results/xproc_scale_nq.json" in e.get("unchanged", {})
    )
    assert readme.file_sha256("results/no_such_file.json") is None
    text = "This is one run, not repeated.\n"
    m = {"a": [pin("one run, not repeated", "results/xproc_scale_nq.json", "0" * 64)]}
    assert len(check_absences({"README.md": text}, m, no_files)) == 1


def test_harness_default_outputs_are_pinned():
    # Each harness here writes this name unless told otherwise, so its claim
    # needs a pin, not only a glob.
    pinned = {p for e in manifest()["a"] for p in e.get("unchanged", {})}
    assert {
        "results/xproc_scale_nq.json",
        "results/shard_hosts.json",
        "results/pyserini_bm25.json",
        "results/live_index.json",
        "results/hnsw_1000000.json",
    } <= pinned
