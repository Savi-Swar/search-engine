"""The frozen ltr_served prediction and its scorer: claims, missing parts,
refusals, config_check, validity (the cleared head and a clean checkout),
merge's commit check and the outcome command. Simulated users only; nothing
here runs the harness (tests/test_ltr_served.py does, at tiny scale)."""

import copy
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

import search_engine.bench.ltr_served as lsv
from search_engine.ltr import FEATURES

RESULTS = Path(__file__).resolve().parents[1] / "results"
PRED_PATH = RESULTS / "ltr_served_prediction.json"
PRED = json.loads(PRED_PATH.read_text())
HEAD = "ab" * 20
DATASETS = ("scifact", "nfcorpus")


def job_config(dataset: str) -> dict:
    (cmd,) = [c for c in PRED["run"]["command"] if f"--out ltr_served_{dataset}" in c]
    return lsv.command_args(cmd)


def job_record(dataset: str, **over) -> dict:
    rec = {
        "config": job_config(dataset),
        "phase": "done",
        "commit": HEAD,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": False,
    }
    rec.update(over)
    return rec


def fake_test(rate: float, decided: int = 3000, lo_hi=None, ndcg=None, arm="fair_pairs") -> dict:
    half = 0.0179
    by_q = lo_hi or [rate - 2 * half, rate + 2 * half]
    key = "ndcg@10_test_bm25" if arm == "null" else "ndcg@10_test_ltr"
    return {
        "requests": 10000,
        "errors": 0,
        "interleaving": {
            "win_rate_a": rate,
            "decided": decided,
            "ci95_low": rate - half,
            "ci95_high": rate + half,
            "ci95_by_query": by_q,
        },
        "model_sha256_file": None if arm == "null" else "s",
        "model_sha256_served": None if arm == "null" else "s",
        key: ndcg,
    }


def fake_rows(dataset: str) -> list[dict]:
    rates = {"scifact": 0.541, "nfcorpus": 0.595}
    skip = {"scifact": 0.17, "nfcorpus": 0.28}
    base = {"scifact": 0.6777, "nfcorpus": 0.3206}
    rows = []
    for i, j in enumerate((-0.004, 0.0, 0.003, -0.002, 0.002)):
        r = {
            "dataset": dataset,
            "seed": 17 + i,
            "log": {
                rule: {"requests": 10000, "errors": 0} for rule in ("fair_pairs", "skip_above")
            },
            "test": {
                "null": fake_test(0.5 + j, ndcg=base[dataset], arm="null"),
                "fair_pairs": fake_test(rates[dataset] + j, ndcg=base[dataset] + 0.045),
                "skip_above": fake_test(skip[dataset] + j, ndcg=0.05),
            },
        }
        if i == 0:
            r["in_process"] = {"mismatches": 0}
        rows.append(r)
    return rows


def fake_data(dataset: str) -> dict:
    ref = {"scifact": 0.6777, "nfcorpus": 0.3206}[dataset]
    return {"train_test_overlap": 0, "train_test_shared_ids": 0, "bm25_reference_ndcg@10": ref}


def fake_run(**over) -> dict:
    """A merged run as merge writes it: both jobs, clean, at ``HEAD``, done,
    with win rates near ltr_sim's."""
    run = {
        "machine": {},
        "commit": HEAD,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": False,
        "phase": "done",
        "part_records": {f"ltr_served_{d}": job_record(d) for d in DATASETS},
        "data": {d: fake_data(d) for d in DATASETS},
        "runs": [r for d in DATASETS for r in fake_rows(d)],
    }
    for path, value in over.items():
        node = run
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[int(k)] if isinstance(node, list) else node[k]
        node[keys[-1]] = value
    return run


def claims(run: dict, prediction: dict = PRED) -> dict[str, dict]:
    return {c["id"]: c for c in lsv.claim_list(run, prediction)}


def missed(run: dict) -> set[str]:
    return {cid for cid, c in claims(run).items() if c["held"] is False}


def not_called(run: dict) -> set[str]:
    return {cid for cid, c in claims(run).items() if c["held"] is None}


# --- claims -------------------------------------------------------------------------


def test_the_scorer_holds_a_run_that_matches_ltr_sim() -> None:
    assert missed(fake_run()) == set() and not_called(fake_run()) == set()
    out = lsv.score(fake_run(), PRED, HEAD)
    assert out["held"] == out["of"] == len(lsv.CLAIMS) and out["row_decision"]["met"] is True
    assert out["missed"] == out["not_called"] == []
    assert out["counts"] is True and out["validity"]["reasons"] == []


@pytest.mark.parametrize(
    "over, want",
    [
        ({"runs.0.test.null.errors": 1}, {"zero_errors"}),
        ({"runs.0.log.fair_pairs.errors": 2}, {"zero_errors"}),
        ({"runs.0.in_process": {"mismatches": 1}}, {"served_equals_in_process"}),
        ({"runs.8.test.skip_above.model_sha256_served": "t"}, {"served_model_is_trained"}),
        ({"data.scifact.train_test_overlap": 1}, {"split_disjoint"}),
        ({"data.nfcorpus.train_test_shared_ids": 1}, {"split_disjoint"}),
        ({"data.nfcorpus.bm25_reference_ndcg@10": 0.33}, {"offline_is_published_bm25"}),
    ],
)
def test_the_scorer_misses_exactly_what_falls_short(over, want) -> None:
    assert missed(fake_run(**over)) == want


def test_the_scorer_reads_medians_against_ltr_sims_and_the_55_bar() -> None:
    run = fake_run()
    for r in run["runs"]:
        if r["dataset"] == "scifact":
            r["test"]["fair_pairs"]["interleaving"]["win_rate_a"] += 0.02
    got = claims(run)
    # 0.561: past ltr_sim's SciFact range from its median, and over 0.55
    assert not got["near_sim_scifact"]["held"] and not got["scifact_under_55"]["held"]
    assert got["near_sim_scifact"]["value"] == pytest.approx(0.561 - lsv.SIM_MEDIANS["scifact"])
    run = fake_run()
    for r in run["runs"]:
        if r["dataset"] == "nfcorpus":
            r["test"]["fair_pairs"]["interleaving"]["win_rate_a"] -= 0.05
    assert missed(run) == {"win55_nfcorpus", "near_sim_nfcorpus"}


def base_values() -> dict:
    return {c["id"]: c["value"] for c in lsv.claim_list(fake_run(), PRED)}


def outside_and_inside(op: str, bound: float) -> tuple[float, float]:
    """A value that just fails ``op bound`` and one that just holds."""
    if op == "eq":
        return bound + 1, bound
    if op == "le":
        return math.nextafter(bound, math.inf), bound
    if op == "ge":
        return math.nextafter(bound, -math.inf), bound
    assert op == "lt"
    return bound, math.nextafter(bound, -math.inf)


@pytest.mark.parametrize("cid", [c[0] for c in lsv.CLAIMS])
def test_each_claim_fails_alone_just_outside_its_bound(cid, monkeypatch) -> None:
    """Every other claim holding, the one claim fails at (lt) or just past
    (le, ge, eq) its bound and holds at (le, ge, eq) or just inside (lt) it."""
    base = base_values()
    assert all(v is not None for v in base.values())
    op, bound = {c[0]: (c[2], c[3]) for c in lsv.CLAIMS}[cid]
    out, inside = outside_and_inside(op, bound)
    for value, want in ((out, {cid}), (inside, set())):
        monkeypatch.setattr(lsv, "claim_values", lambda run, v=value: {**base, cid: v})
        assert missed(fake_run()) == want, (cid, value)


# --- missing parts ---------------------------------------------------------------------


ALL = {c[0] for c in lsv.CLAIMS}
SCIFACT_ONLY = {"near_sim_scifact", "scifact_under_55"}
NFCORPUS_ONLY = {"near_sim_nfcorpus", "win55_nfcorpus"}


def drop(run: dict, dataset: str, seed: int, *path: str) -> dict:
    (row,) = [r for r in run["runs"] if r["dataset"] == dataset and r["seed"] == seed]
    if not path:
        run["runs"].remove(row)
        return run
    node = row
    for k in path[:-1]:
        node = node[k]
    del node[path[-1]]
    return run


@pytest.mark.parametrize(
    "change, gap",
    [
        (lambda r: drop(r, "scifact", 19), "scifact seed 19: missing"),
        (lambda r: drop(r, "scifact", 21, "log", "skip_above"), "scifact seed 21: log skip_above"),
        (lambda r: drop(r, "scifact", 18, "log", "fair_pairs", "errors"), "log fair_pairs"),
        (lambda r: drop(r, "scifact", 17, "test", "null"), "scifact seed 17: test null"),
        (lambda r: drop(r, "scifact", 20, "test", "fair_pairs", "ndcg@10_test_ltr"), "test fair"),
        (
            lambda r: drop(r, "scifact", 17, "test", "skip_above", "interleaving", "ci95_by_query"),
            "test skip_above",
        ),
        (lambda r: drop(r, "scifact", 17, "in_process"), "in-process twin"),
        (lambda r: r["data"].pop("scifact") and r, "scifact: data missing"),
        (lambda r: r["data"]["scifact"].pop("bm25_reference_ndcg@10") and r, "data missing"),
    ],
)
def test_a_missing_seed_phase_or_value_leaves_its_dataset_not_called(change, gap) -> None:
    run = change(fake_run())
    gaps = lsv.missing_cells(run, PRED)
    assert len(gaps) == 1 and gap in gaps[0], gaps
    got = claims(run)
    # every claim reading SciFact (all but NFCorpus's own) is not called:
    # neither held nor missed
    for cid in ALL - NFCORPUS_ONLY:
        assert got[cid]["value"] is None and got[cid]["held"] is None, cid
    for cid in NFCORPUS_ONLY:
        assert got[cid]["held"] is True, cid
    out = lsv.score(run, PRED, HEAD)
    assert out["counts"] is False and any(gap in x for x in out["validity"]["reasons"])
    assert out["missed"] == [] and set(out["not_called"]) == ALL - NFCORPUS_ONLY
    assert out["held"] == len(NFCORPUS_ONLY) and out["row_decision"]["met"] is None


def test_a_whole_missing_dataset_leaves_only_the_others_own_claims() -> None:
    run = fake_run()
    run["runs"] = [r for r in run["runs"] if r["dataset"] == "scifact"]
    del run["data"]["nfcorpus"]
    assert not_called(run) == ALL - SCIFACT_ONLY and missed(run) == set()
    assert len(lsv.missing_cells(run, PRED)) == 6  # its data and five seeds


def test_an_empty_run_holds_nothing() -> None:
    run = fake_run(runs=[], data={})
    assert not_called(run) == ALL and missed(run) == set()
    out = lsv.score(run, PRED, HEAD)
    assert out["counts"] is False and out["held"] == 0 and out["missed"] == []
    assert out["row_decision"]["met"] is None


ROW = set(lsv.ROW)


def score_with(monkeypatch, values: dict, head: str | None = HEAD, **run_over) -> dict:
    monkeypatch.setattr(lsv, "claim_values", lambda run: values)
    return lsv.score(fake_run(**run_over), PRED, head)


def test_the_frozen_row_is_the_eight_claims() -> None:
    assert lsv.ROW == [
        "split_disjoint",
        "zero_errors",
        "served_model_is_trained",
        "served_equals_in_process",
        "null_centred",
        "near_sim_nfcorpus",
        "near_sim_scifact",
        "served_beats_offline",
    ]


@pytest.mark.parametrize("cid", [c[0] for c in lsv.CLAIMS])
def test_the_row_is_met_unless_one_of_its_own_claims_fails(cid, monkeypatch) -> None:
    """Each row claim failing alone fails the row; each other claim failing
    alone leaves it met."""
    op, bound = {c[0]: (c[2], c[3]) for c in lsv.CLAIMS}[cid]
    out = score_with(monkeypatch, {**base_values(), cid: outside_and_inside(op, bound)[0]})
    assert out["missed"] == [cid] and out["counts"] is True
    assert out["row_decision"]["met"] is (cid not in ROW)


@pytest.mark.parametrize("cid", [c[0] for c in lsv.CLAIMS])
def test_a_claim_without_a_value_is_not_called_and_so_is_a_row_it_is_in(cid, monkeypatch) -> None:
    out = score_with(monkeypatch, {**base_values(), cid: None})
    (c,) = [c for c in out["claims"] if c["id"] == cid]
    assert c["value"] is None and c["held"] is None
    assert out["not_called"] == [cid] and out["missed"] == []
    assert out["held"] == len(lsv.CLAIMS) - 1
    assert out["row_decision"]["met"] is (None if cid in ROW else True)


def test_a_missing_row_value_beats_a_failed_one(monkeypatch) -> None:
    """A row with one claim failed and another not called is not called."""
    values = {**base_values(), "zero_errors": 1, "near_sim_scifact": None}
    out = score_with(monkeypatch, values)
    assert out["missed"] == ["zero_errors"] and out["not_called"] == ["near_sim_scifact"]
    assert out["row_decision"]["met"] is None


@pytest.mark.parametrize(
    "head, over",
    [(None, {}), ("cd" * 20, {}), (HEAD, {"commit_dirty": True}), (HEAD, {"commit_dirty": None})],
)
def test_the_row_is_not_called_when_the_file_does_not_count(head, over, monkeypatch) -> None:
    """Every claim holds, but the run is not the cleared, clean one."""
    out = score_with(monkeypatch, base_values(), head, **over)
    assert out["held"] == out["of"] and out["missed"] == out["not_called"] == []
    assert out["counts"] is False and out["row_decision"]["met"] is None
    # and a failed row claim does not turn it into False either
    values = {**base_values(), "split_disjoint": 1}
    assert score_with(monkeypatch, values, head, **over)["row_decision"]["met"] is None


def test_rows_outside_the_plan_are_not_read() -> None:
    run = fake_run()
    extra = copy.deepcopy(run["runs"][0])
    extra["seed"] = 99
    extra["test"]["null"]["errors"] = 5
    run["runs"].append(extra)
    assert missed(run) == set()


# --- refusals ----------------------------------------------------------------------


def edited(fn) -> dict:
    p = copy.deepcopy(PRED)
    fn(p)
    return p


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p["claims"][0].update(id="other"),
        lambda p: p["claims"][3].update(op="le"),
        lambda p: p["claims"][7].update(bound=0.04),
        lambda p: p["claims"].pop(),
        lambda p: p["claims"].reverse(),
        lambda p: p["row_decision"]["met_if_all_hold"].pop(),
        lambda p: p["row_decision"]["met_if_all_hold"].append("win55_nfcorpus"),
        lambda p: p.pop("row_decision"),
    ],
)
def test_a_prediction_that_differs_from_the_scorer_is_refused(edit) -> None:
    with pytest.raises(ValueError, match="differ"):
        lsv.score(fake_run(), edited(edit), HEAD)


def test_a_repeated_dataset_and_seed_is_refused() -> None:
    run = fake_run()
    run["runs"].append(copy.deepcopy(run["runs"][2]))
    with pytest.raises(ValueError, match="repeats a dataset and seed"):
        lsv.score(run, PRED, HEAD)


# --- config_check and validity -----------------------------------------------------------


def reasons(run: dict, head: str | None = HEAD) -> list[str]:
    out = lsv.score(run, PRED, head)
    assert out["counts"] is out["validity"]["valid"] is (not out["validity"]["reasons"])
    return out["validity"]["reasons"]


@pytest.mark.parametrize(
    "head, why",
    [
        (None, "no cleared head"),
        ("cd" * 20, "is not the cleared head"),
        (HEAD[:39], "not a full 40-character SHA"),
        (HEAD + "\n", "not a full 40-character SHA"),
        (HEAD.upper(), "not a full 40-character SHA"),
        (HEAD[:7], "not a full 40-character SHA"),
    ],
)
def test_validity_needs_the_cleared_head_in_full(head, why) -> None:
    got = reasons(fake_run(), head)
    assert got and all(why in r for r in got), got


@pytest.mark.parametrize("dirty", [True, None, "missing", "false", 0])
def test_validity_needs_a_clean_checkout(dirty) -> None:
    run = fake_run()
    if dirty == "missing":
        del run["commit_dirty"]
    else:
        run["commit_dirty"] = dirty
    got = reasons(run)
    assert len(got) == 1 and got[0].startswith("run: ")
    assert ("dirty at the start" if dirty is True else "not false") in got[0]


@pytest.mark.parametrize("dirty", [True, None, "missing"])
def test_validity_needs_every_job_clean(dirty) -> None:
    run = fake_run()
    rec = run["part_records"]["ltr_served_nfcorpus"]
    if dirty == "missing":
        del rec["commit_dirty"]
    else:
        rec["commit_dirty"] = dirty
    got = reasons(run)
    assert len(got) == 1 and got[0].startswith("part ltr_served_nfcorpus: ")


def test_validity_refuses_jobs_from_two_commits() -> None:
    run = fake_run()
    run["part_records"]["ltr_served_scifact"]["commit"] = "cd" * 20
    got = reasons(run)
    assert any("different commits" in r for r in got)
    assert any(r.startswith("part ltr_served_scifact: commit") for r in got)
    # even when the cleared head is the other job's commit
    assert any("different commits" in r for r in reasons(run, "cd" * 20))


def test_a_jobs_own_file_is_one_part() -> None:
    """An unmerged job file (no part_records) is read as one part; scored
    against the frozen two-job plan it misses the other job."""
    run = fake_run()
    for k in ("part_records",):
        del run[k]
    run["config"] = job_config("scifact")
    issues = lsv.config_check(run, PRED)
    assert issues == ["ltr_served_nfcorpus: no job file from the frozen command"]


@pytest.mark.parametrize(
    "key, value",
    [
        ("seeds", 4),
        ("seed", 18),
        ("twin_seeds", 0),
        ("train_users", 500),
        ("test_users", 500),
        ("p_click", 0.8),
        ("p_noise", 0.1),
        ("p_stop", 0.4),
        ("limit", 30),
        ("dense", []),
        ("datasets", ["scifact", "nfcorpus"]),
        ("device", "cuda"),
    ],
)
def test_config_check_lists_a_job_option_that_differs(key, value) -> None:
    run = fake_run()
    run["part_records"]["ltr_served_scifact"]["config"][key] = value
    issues = lsv.config_check(run, PRED)
    assert len(issues) == 1 and issues[0].startswith(f"ltr_served_scifact.{key}: run ")
    assert issues[0] in reasons(run)


def test_config_check_lists_a_missing_option_an_unfinished_job_and_a_stray_job() -> None:
    run = fake_run()
    del run["part_records"]["ltr_served_scifact"]["config"]["p_stop"]
    run["part_records"]["ltr_served_nfcorpus"]["phase"] = "running"
    run["part_records"]["ltr_served_extra"] = job_record("scifact")
    assert lsv.config_check(run, PRED) == [
        "ltr_served_scifact.p_stop: run '(missing)', predicted 0.5",
        "ltr_served_nfcorpus: phase 'running', not 'done'",
        "ltr_served_extra: a job no frozen command names",
    ]
    del run["part_records"]["ltr_served_nfcorpus"]
    assert "ltr_served_nfcorpus: no job file from the frozen command" in lsv.config_check(run, PRED)


@pytest.mark.parametrize("key", ["limit", "dense", "seeds"])
def test_a_missing_option_is_a_difference_even_where_the_plan_says_none(key) -> None:
    """``limit`` is None in the frozen commands: a job file without the key
    is still listed, not read as None."""
    run = fake_run()
    del run["part_records"]["ltr_served_scifact"]["config"][key]
    issues = lsv.config_check(run, PRED)
    assert len(issues) == 1 and issues[0].startswith(f"ltr_served_scifact.{key}: run '(missing)'")


def test_the_frozen_commands_parse_as_the_harness_reads_them() -> None:
    for d in DATASETS:
        c = job_config(d)
        assert c["datasets"] == [d] and c["dense"] == [d] and c["device"] == "cpu"
        assert (c["seeds"], c["seed"], c["twin_seeds"]) == (5, 17, 1)
        assert (c["train_users"], c["test_users"], c["limit"]) == (5000, 5000, None)
        assert (c["p_click"], c["p_noise"], c["p_stop"]) == (0.7, 0.05, 0.5)
        assert c["out"] == f"ltr_served_{d}"
    assert lsv.plan_cells(PRED) == [(d, s, s == 17) for d in DATASETS for s in (17, 18, 19, 20, 21)]


def test_counts_never_changes_a_claim_only_whether_the_row_is_called() -> None:
    a = lsv.score(fake_run(), PRED, HEAD)
    b = lsv.score(fake_run(commit_dirty=True), PRED, "cd" * 20)
    assert a["claims"] == b["claims"] and a["held"] == b["held"]
    assert a["counts"] and not b["counts"]
    assert a["row_decision"]["met"] is True and b["row_decision"]["met"] is None


# --- merge -------------------------------------------------------------------------


def part(dataset: str, **over) -> dict:
    """One job's results file as the harness writes it."""
    shared = {
        "scope": "simulated users on BEIR qrels over HTTP, not real traffic",
        "offline_ranker": "our BM25, k1 = 0.9, b = 0.4, top 10",
        "click_model": {"cascade": True},
        "features": list(FEATURES),
        "shown": 10,
        "train_users": 5000,
        "test_users": 5000,
        "seeds": [17, 18, 19, 20, 21],
        "twin_seeds": [17],
        "limit": None,
    }
    out = {
        **shared,
        **job_record(dataset),
        "machine": {"cpu": dataset},
        "where": "runner",
        "datasets": [dataset],
        "dense_datasets": [dataset],
        "encoder": {"model": "m"},
        "data": {dataset: fake_data(dataset)},
        "runs": fake_rows(dataset),
    }
    out.update(over)
    return out


def write_parts(tmp_path: Path, **over_by_dataset) -> None:
    for d in DATASETS:
        (tmp_path / f"p_{d}.json").write_text(json.dumps(part(d, **over_by_dataset.get(d, {}))))


def test_merge_joins_one_job_per_dataset_and_scores_as_one_run(tmp_path) -> None:
    import gzip

    write_parts(tmp_path)
    for d in DATASETS:
        with gzip.open(tmp_path / f"p_{d}_raw.json.gz", "wt") as f:
            json.dump({"wins_by_query": {f"{d}/null/17": {"q": [1, 0]}}}, f)
    lsv.merge("m", ["p_scifact", "p_nfcorpus"], tmp_path)
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["datasets"] == ["scifact", "nfcorpus"] and len(m["runs"]) == 10
    assert m["machines"] == {"p_scifact": {"cpu": "scifact"}, "p_nfcorpus": {"cpu": "nfcorpus"}}
    assert m["part_records"] == {f"ltr_served_{d}": job_record(d) for d in DATASETS}
    assert (m["commit"], m["commit_dirty"], m["phase"]) == (HEAD, False, "done")
    assert lsv.score(m, PRED, HEAD) == lsv.score(fake_run() | {"machine": m["machine"]}, PRED, HEAD)
    with gzip.open(tmp_path / "m_raw.json.gz", "rt") as f:
        assert set(json.load(f)["wins_by_query"]) == {"scifact/null/17", "nfcorpus/null/17"}
    out = lsv.outcome("m", PRED_PATH, tmp_path, HEAD)
    assert out["held"] == out["of"] and out["counts"] is True


@pytest.mark.parametrize("other", ["cd" * 20, None])
def test_merge_refuses_parts_from_different_commits(tmp_path, other) -> None:
    write_parts(tmp_path, nfcorpus={"commit": other})
    with pytest.raises(ValueError, match="different commits"):
        lsv.merge("m", ["p_scifact", "p_nfcorpus"], tmp_path)
    assert not (tmp_path / "m.json").exists()


@pytest.mark.parametrize(
    "dirty, phase, want_dirty, want_phase",
    [
        ((False, True), ("done", "done"), True, "done"),
        ((False, None), ("done", "running"), None, "incomplete"),
        ((True, None), ("done", "done"), True, "done"),
    ],
)
def test_merge_keeps_the_worst_checkout_state_and_phase(
    tmp_path, dirty, phase, want_dirty, want_phase
) -> None:
    write_parts(
        tmp_path,
        scifact={"commit_dirty": dirty[0], "phase": phase[0]},
        nfcorpus={"commit_dirty": dirty[1], "phase": phase[1]},
    )
    lsv.merge("m", ["p_scifact", "p_nfcorpus"], tmp_path)
    m = json.loads((tmp_path / "m.json").read_text())
    assert (m["commit_dirty"], m["phase"]) == (want_dirty, want_phase)
    assert lsv.score(m, PRED, HEAD)["counts"] is False


def test_merge_refuses_parts_that_differ_or_repeat_a_dataset(tmp_path) -> None:
    (tmp_path / "a.json").write_text(json.dumps(part("scifact")))
    (tmp_path / "b.json").write_text(json.dumps(part("nfcorpus", seeds=[17])))
    (tmp_path / "c.json").write_text(json.dumps(part("scifact", machine={"cpu": "x"})))
    with pytest.raises(ValueError, match="differs from a in \\['seeds'\\]"):
        lsv.merge("m", ["a", "b"], tmp_path)
    with pytest.raises(ValueError, match="scifact is in both a and c"):
        lsv.merge("m", ["a", "c"], tmp_path)
    assert not (tmp_path / "m.json").exists()


# written out, not read from lsv.SHARED, so dropping a key there fails here
MERGE_KEYS = ["scope", "offline_ranker", "click_model", "features", "shown", "train_users"]
MERGE_KEYS += ["test_users", "seeds", "twin_seeds", "limit"]


@pytest.mark.parametrize("key", MERGE_KEYS)
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_merge_refuses_a_part_whose_setting_differs(tmp_path, key, how) -> None:
    b = part("nfcorpus")
    if how == "missing":
        del b[key]
    else:
        b[key] = {"changed": b[key]}
    (tmp_path / "a.json").write_text(json.dumps(part("scifact")))
    (tmp_path / "b.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match=f"differs from a in \\['{key}'\\]"):
        lsv.merge("m", ["a", "b"], tmp_path)
    assert not (tmp_path / "m.json").exists()
    if how == "missing":  # also as the first part
        with pytest.raises(ValueError, match=f"b lacks \\['{key}'\\]"):
            lsv.merge("m", ["b", "a"], tmp_path)


def test_a_merged_run_keeps_every_setting(tmp_path) -> None:
    for d in DATASETS:
        (tmp_path / f"{d}.json").write_text(json.dumps(part(d)))
    lsv.merge("m", ["scifact", "nfcorpus"], tmp_path)
    m = json.loads((tmp_path / "m.json").read_text())
    assert {k: m[k] for k in MERGE_KEYS} == {k: part("scifact")[k] for k in MERGE_KEYS}


# --- the outcome command -------------------------------------------------------------


def run_outcome(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", "-m", "search_engine.bench.ltr_served", "outcome", "x", *extra],
        capture_output=True,
        text=True,
        check=True,
    )


def test_the_outcome_command_keeps_prose_and_runs_as_a_subprocess(tmp_path) -> None:
    (tmp_path / "x.json").write_text(json.dumps(fake_run()))
    prose = {k: [f"kept {k}"] for k in lsv.PROSE}
    (tmp_path / "x_outcome.json").write_text(json.dumps({**prose, "junk": 1}))
    p = run_outcome(tmp_path, "--results-dir", str(tmp_path), "--cleared-head", HEAD)
    n = len(lsv.CLAIMS)
    assert p.stdout == f"{n} of {n} held; missed []; not called []; row met True; counts True\n"
    out = json.loads((tmp_path / "x_outcome.json").read_text())
    assert {k: out[k] for k in lsv.PROSE} == prose and "junk" not in out
    assert out["prediction"] == "ltr_served_prediction.json"
    assert out["validity"]["cleared_head"] == HEAD and out["counts"] is True
    # without the head it is scored the same and does not count
    p = run_outcome(tmp_path, "--results-dir", str(tmp_path))
    assert p.stdout == f"{n} of {n} held; missed []; not called []; row met None; counts False\n"
    out2 = json.loads((tmp_path / "x_outcome.json").read_text())
    assert out2["claims"] == out["claims"] and out2["counts"] is False
    assert {k: out2[k] for k in lsv.PROSE} == prose


def test_the_outcome_command_takes_another_prediction(tmp_path) -> None:
    (tmp_path / "x.json").write_text(json.dumps(fake_run()))
    other = tmp_path / "p.json"
    other.write_text(json.dumps(edited(lambda p: p["claims"][7].update(bound=0.04))))
    p = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "search_engine.bench.ltr_served",
            "outcome",
            "x",
            "--results-dir",
            str(tmp_path),
            "--prediction",
            str(other),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode != 0 and "differ" in p.stderr


# --- the frozen file -----------------------------------------------------------------


def test_the_prediction_is_frozen_and_the_draft_is_gone() -> None:
    assert PRED["status"] == "frozen" and PRED["frozen_on"] == "2026-12-23"
    assert "why_not_frozen" not in PRED
    assert not (RESULTS / "ltr_served_prediction_draft.json").exists()
    # every scored job wrote its file after the frozen prediction was committed
    # (6e6ade4, the only commit that touches it; the files themselves are pinned
    # by test_the_committed_result_is_the_scored_jobs_merged_and_rescored)
    from datetime import datetime

    frozen = datetime.fromisoformat("2026-12-23T12:52:20-05:00")
    assert frozen.date().isoformat() == PRED["frozen_on"]
    for job in ("ltr_served_scifact.json", "ltr_served_nfcorpus.json"):
        generated = json.loads((RESULTS / job).read_text())["generated_at"]
        assert datetime.fromisoformat(generated) > frozen, (job, generated)
    for smoke in ("51276465179", "51277630129"):
        assert smoke in PRED["frozen"]
    assert "structure only" in PRED["frozen"] and "fb66f62" in PRED["frozen"]
    assert "addendum" in PRED["frozen"]


def test_changes_from_the_draft_are_listed() -> None:
    changes = " ".join(PRED["changes_from_draft"])
    for word in (
        "row_decision",
        "-t 65",
        "run.outcome",
        "run.commit",
        "run.validity",
        "why_not_frozen",
        "scored_by",
        "Unchanged",
    ):
        assert word in changes, word


def test_the_frozen_claims_and_row_are_the_scorers() -> None:
    got = [(c["id"], c["what"], c["op"], c["bound"]) for c in PRED["claims"]]
    assert got == list(lsv.CLAIMS)
    assert all(c["basis"] for c in PRED["claims"])
    assert PRED["row_decision"]["met_if_all_hold"] == lsv.ROW
    assert "not the roadmap row" in PRED["row_decision"]["meaning"]
    lsv.check_claims(PRED)


def test_the_prediction_names_the_click_model_and_keeps_qrels_on_the_users_side() -> None:
    cm = PRED["click_model"]
    assert cm["cascade"] is True and cm["p_click_relevant"] == 0.7
    assert cm["p_click_nonrelevant"] == 0.05 and cm["p_stop"] == 0.5
    assert cm["shown"] == 10 and cm["seeds"] == [17, 18, 19, 20, 21]
    assert cm["train_users"] == 5000 and cm["test_users"] == 5000
    assert "qrels" in cm["relevance"] and "never" in PRED["separation"]
    sim = json.loads((RESULTS / "ltr_sim.json").read_text())
    keys = ("p_click_relevant", "p_click_nonrelevant", "p_stop")
    assert {k: cm[k] for k in keys} == {k: sim["click_model"][k] for k in keys}
    assert cm["seeds"] == sim["seeds"] and cm["shown"] == sim["shown"]
    # the commands' click options are the click model's
    for d in DATASETS:
        c = job_config(d)
        assert (c["p_click"], c["p_noise"], c["p_stop"]) == tuple(cm[k] for k in keys)
        assert c["seed"] == cm["seeds"][0] and c["seeds"] == len(cm["seeds"])
    text = json.dumps(PRED).lower()
    for phrase in ("real traffic", "real users", "real clicks", "real-user"):
        for m in re.finditer(re.escape(phrase), text):
            window = text[max(0, m.start() - 160) : m.end() + 160]
            assert "not" in window, window


def basis_numbers() -> dict:
    """The prediction's basis, rebuilt from ltr_sim's committed outcome and run."""
    o = json.loads((RESULTS / "ltr_sim_outcome.json").read_text())
    arms = {(a["dataset"], a["features"], a["pairs"]): a for a in o["summary"]["arms"]}
    null = {n["dataset"]: n for n in o["summary"]["null"]}
    sim = json.loads((RESULTS / "ltr_sim.json").read_text())
    events = " ".join(o["order_of_events"])
    seconds = int(re.search(r"release build, ([\d,]+) s", events).group(1).replace(",", ""))
    out = {"ltr_sim_job_seconds": seconds}
    for d in DATASETS:
        f = arms[(d, "dense", "fair_pairs")]
        s = arms[(d, "dense", "skip_above")]
        out[f"{d}_fair_median"] = f["win_rate"]["median"]
        out[f"{d}_fair_min"] = f["win_rate"]["min"]
        out[f"{d}_fair_max"] = f["win_rate"]["max"]
        out[f"{d}_skip_median"] = s["win_rate"]["median"]
        out[f"{d}_null_median"] = null[d]["win_rate"]["median"]
        out[f"{d}_fair_by_query_above_half"] = f["by_query_interval_above_half"]
        out[f"{d}_ndcg_gain_median"] = f["ndcg@10_gain"]["median"]
        out[f"{d}_encode_seconds"] = sim["data"][d]["dense"]["encode_seconds"]
    return out


def test_the_basis_is_ltr_sims_committed_outcome() -> None:
    want = basis_numbers()
    assert PRED["basis"]["numbers"] == pytest.approx(want, rel=0, abs=0)
    assert PRED["basis"]["pinned_by"] == "tests/test_ltr_served_outcome.py::basis_numbers"
    for d in DATASETS:
        assert lsv.SIM_MEDIANS[d] == want[f"{d}_fair_median"]
    bounds = {c[0]: c[3] for c in lsv.CLAIMS}
    for d in DATASETS:
        spread = want[f"{d}_fair_max"] - want[f"{d}_fair_min"]
        assert bounds[f"near_sim_{d}"] == round(spread, 4)
    assert want["scifact_fair_max"] < 0.55 <= want["nfcorpus_fair_min"]
    assert bounds["skip_above_reverses"] > max(want["scifact_skip_median"], 0.28)
    assert bounds["ndcg_gain"] < min(want["scifact_ndcg_gain_median"], 0.0429)
    ltr_sim_bounds = {
        c["id"]: c["bound"]
        for c in json.loads((RESULTS / "ltr_sim_prediction.json").read_text())["claims"]
    }
    for mine, theirs in (
        ("null_centred", "null_centred"),
        ("offline_is_published_bm25", "offline_is_published_bm25"),
        ("served_beats_offline", "dense_beats_offline"),
        ("skip_above_reverses", "skip_above_reverses"),
        ("fair_over_skip", "fair_over_skip_dense"),
        ("ndcg_gain", "ndcg_gain_dense"),
    ):
        assert bounds[mine] == ltr_sim_bounds[theirs], mine


def test_the_command_is_one_harness_job_per_dataset_with_room_to_finish() -> None:
    run = PRED["run"]
    assert len(run["command"]) == 2
    for cmd, d in zip(run["command"], DATASETS, strict=True):
        assert cmd.startswith("uv sync --group bench && ")
        assert f"python -m search_engine.bench.ltr_served {d} --dense {d} " in cmd
        assert "--seeds 5 --seed 17 --twin-seeds 1" in cmd
        assert "--train-users 5000 --test-users 5000" in cmd
        assert cmd.endswith(f"--out ltr_served_{d}")
        est = run["expected_job_minutes"][d]
        assert est["range"][0] <= est["estimate"] <= est["range"][1]
    cap = int(re.search(r"-t (\d+)", run["jobs"]).group(1))
    assert cap >= 2 * max(run["expected_job_minutes"][d]["range"][1] for d in DATASETS)
    assert run["merge"].endswith("merge ltr_served ltr_served_scifact ltr_served_nfcorpus")
    assert "--cleared-head" in run["outcome"] and "--cleared-head" in PRED["scored_by"]
    assert run["expected_job_minutes"]["ltr_sim_job_seconds"] == 1013
    assert run["expected_job_minutes"]["encode_seconds"] == {
        d: round(basis_numbers()[f"{d}_encode_seconds"]) for d in DATASETS
    }


# --- commit recording (bench/util.run_commit, shared with freshness_explore) -----------


def test_the_harness_records_the_commit_through_util(monkeypatch) -> None:
    """ltr_served's run file takes its commit from util.run_commit, the code
    freshness_explore uses: git's HEAD and dirty state as they are, else
    GITHUB_SHA only from this repository's own workflow, else nothing."""
    from search_engine.bench import freshness_explore as fx
    from search_engine.bench import util

    assert fx.git_state is util.git_state
    assert util.run_commit(lambda root: ("cd" * 20, True)) == {
        "commit": "cd" * 20,
        "commit_source": "git rev-parse HEAD",
        "commit_dirty": True,
    }
    assert util.run_commit(lambda root: ("cd" * 20, False))["commit_dirty"] is False
    seen = []
    util.run_commit(lambda root: seen.append(root) or ("", None))
    assert seen == [util.REPO_ROOT] and (util.REPO_ROOT / "pyproject.toml").exists()
    for state in (("", None), ("cd" * 20, None), ("cd" * 19, False), ("CD" * 20, False)):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        assert util.run_commit(lambda root, s=state: s)["commit"] is None, state
    sha = "ef" * 20
    monkeypatch.setenv("GITHUB_SHA", sha)
    monkeypatch.setenv("GITHUB_REPOSITORY", "Savi-Swar/offload")
    assert util.run_commit(lambda root: ("", None)) == {
        "commit": None,
        "commit_source": None,
        "commit_dirty": None,
    }
    monkeypatch.setenv("GITHUB_REPOSITORY", "Savi-Swar/search-engine")
    assert util.run_commit(lambda root: ("", None)) == {
        "commit": sha,
        "commit_source": "GITHUB_SHA",
        "commit_dirty": None,
    }
    # git wins over GITHUB_SHA when it answers
    assert util.run_commit(lambda root: ("cd" * 20, False))["commit"] == "cd" * 20
    import inspect

    src = inspect.getsource(lsv.main)
    assert (
        "run_commit()" in src and "from search_engine.bench.util import machine, run_commit" in src
    )


# --- the dated addendum --------------------------------------------------------------

ADDENDUM = json.loads((RESULTS / "ltr_served_prediction_addendum.json").read_text())


def test_the_frozen_file_is_untouched_and_the_addendum_names_it() -> None:
    import hashlib

    digest = hashlib.sha256(PRED_PATH.read_bytes()).hexdigest()
    assert digest == ADDENDUM["prediction_sha256"]
    assert digest == "253fbcfed9f63807f569b83a1bce3ba4a62328aea0ed27124f1415b5c5d8bd76"
    assert ADDENDUM["prediction"] == "results/ltr_served_prediction.json"


def test_the_addendum_is_dated_keyed_and_changes_no_claim() -> None:
    assert ADDENDUM["dated"] == "2026-12-23" and ADDENDUM["written"].startswith("2026-12-23")
    assert "before any scored run" in ADDENDUM["written"]
    assert list(ADDENDUM) == [
        "prediction",
        "prediction_sha256",
        "dated",
        "written",
        "changes_no_claim",
        "job_length_exception",
        "time_limit",
        "job_estimate",
        "stale_sentence",
        "not_called",
        "smoke",
        "scored_head",
    ]

    # nothing that the scorer compares: no claims, bounds, row or run commands
    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)

    assert not {"claims", "bound", "op", "row_decision", "met_if_all_hold", "run"} & set(
        keys(ADDENDUM)
    )
    lsv.check_claims(PRED)  # the frozen claims are still the scorer's
    assert ADDENDUM["changes_no_claim"].startswith(
        "Nothing here changes a claim, a comparison, a bound, the row decision"
    )
    assert (
        ADDENDUM["stale_sentence"]["frozen_text"]
        in PRED["run"]["expected_job_minutes"]["reasoning"]
    )
    assert ADDENDUM["time_limit"]["replaces"] in PRED["run"]["jobs"]
    assert "not_called" in ADDENDUM["not_called"]["clarification"]


def addendum_job_seconds(dataset: str, which: str) -> float:
    """The addendum's job model, from the addendum's own inputs."""
    e = ADDENDUM["job_estimate"]
    c, q = e["inputs"][which], e["inputs"]["queries"][dataset]
    users, seeds = e["inputs"]["users_per_phase"], e["inputs"]["seeds"]
    cl = e["measured"]["clicks_per_session"]
    tr, te = q["train"], q["test"]
    misses = tr if which == "pessimistic" else tr * (1 - math.exp(-users / tr))
    ms, sr, ck = c["miss_ms"] / 1e3, c["search_ms"] / 1e3, c["click_ms"] / 1e3
    log = misses * ms + (users - misses) * sr + users * cl["log"] * ck
    ltr = te * ms + (users - te) * sr + users * cl["test_ltr"] * ck + (te + 2) * sr
    null = users * sr + users * cl["null"] * ck + (te + 2) * sr
    compute = 2 * log + 2 * ltr + null
    encode = e["measured"]["encode_s"][
        "scifact" if dataset == "scifact" else "nfcorpus_from_ltr_sim"
    ]
    per_seed = e["inputs"]["servers_per_seed"] * c["server_start_s"] + compute
    return c["install_s"] + encode * c["encode_factor"] + seeds * per_seed + compute


def test_the_addendums_estimate_follows_from_its_measured_costs() -> None:
    e = ADDENDUM["job_estimate"]
    m = e["measured"]["request_ms"]
    central, pess = e["inputs"]["central"], e["inputs"]["pessimistic"]
    misses = (m["dense_log_search_cache_miss"], m["dense_ltr_bm25_cache_miss"])
    hits = (
        m["dense_log_search_cache_hit"],
        m["dense_ltr_bm25_cache_hit"],
        m["dense_null_bm25_bm25"],
    )
    starts = [s for v in e["measured"]["server_start_s"].values() for s in v]
    assert central["miss_ms"] == max(x["mean"] for x in misses)
    assert central["search_ms"] == max(x["mean"] for x in hits)
    assert central["click_ms"] == m["click"]["mean"]
    assert central["server_start_s"] == max(starts) and central["install_s"] == 43
    assert pess["miss_ms"] == pytest.approx(1.5 * max(x["p90"] for x in misses))
    assert pess["search_ms"] == pytest.approx(1.5 * max(x["p90"] for x in hits))
    assert pess["click_ms"] == pytest.approx(1.5 * m["click"]["max"])
    assert pess["server_start_s"] == pytest.approx(1.5 * max(starts))
    assert (pess["encode_factor"], central["encode_factor"]) == (1.2, 1.0)
    assert pess["install_s"] >= 2 * central["install_s"]
    # the frozen reasoning's query counts (807 and 300, 2,586 and 323)
    reasoning = PRED["run"]["expected_job_minutes"]["reasoning"]
    for d, (tr, te) in {"scifact": (807, 300), "nfcorpus": (2586, 323)}.items():
        assert e["inputs"]["queries"][d] == {"train": tr, "test": te}
        assert f"{tr:,} and {te}" in reasoning or f"{tr} train and {te} test" in reasoning
    for d in DATASETS:
        for which in ("central", "pessimistic"):
            got = addendum_job_seconds(d, which) / 60
            assert e["minutes"][d][which] == round(got, 1), (d, which, got)
    # the smoke-scale check the model text quotes
    smoke = ADDENDUM["smoke"]["phase_seconds"]
    c = central
    m300 = 807 * (1 - math.exp(-300 / 807))
    log300 = c["server_start_s"] + m300 * c["miss_ms"] / 1e3 + (300 - m300) * c["search_ms"] / 1e3
    log300 += 300 * e["measured"]["clicks_per_session"]["log"] * c["click_ms"] / 1e3
    null300 = c["server_start_s"] + 300 * c["search_ms"] / 1e3 + 302 * c["search_ms"] / 1e3
    null300 += 300 * e["measured"]["clicks_per_session"]["null"] * c["click_ms"] / 1e3
    assert round(log300, 1) == smoke["log_fair_pairs"] == 20.0 and round(null300, 1) == 13.8
    assert smoke["test_null"] == 13.8


def test_the_new_time_limit_is_over_twice_the_pessimistic_estimate() -> None:
    t = ADDENDUM["time_limit"]
    cap = int(re.fullmatch(r"-t (\d+)", t["now"]).group(1))
    assert f"-t {cap}" in t["jobs"] and "-t 80" not in t["jobs"]
    worst = max(ADDENDUM["job_estimate"]["minutes"][d]["pessimistic"] for d in DATASETS)
    assert cap >= 2 * worst and 2 * worst > 80  # why -t 80 was not enough
    assert cap <= 340  # offload's own maximum
    assert f"-t {cap}" in ADDENDUM["stale_sentence"]["reads_as"]


def test_the_addendums_smoke_ran_at_its_parent_commit() -> None:
    s = ADDENDUM["smoke"]
    assert re.fullmatch(r"[0-9a-f]{40}", s["commit"]) and s["commit_dirty"] is False
    assert s["rc"] == 0 and s["errors"] == 0 and s["features"] == "dense"
    assert s["twin"]["mismatches"] == 0 and s["twin"]["max_abs_weight_diff"] == 0.0
    assert s["commit"][:7] in ADDENDUM["scored_head"]
    assert sum(s["phase_seconds"].values()) < s["seconds"]["harness"] - s["seconds"]["prepare"]
    assert not (RESULTS / "ltr_served_freeze_dense_smoke.json").exists()


SCORED_HEAD = "da6d7c41d17c56560389cd9ffd79e37d2759c98b"
SCORED_FILES_SHA256 = {
    # the two jobs' files as offload 51428783201 (SciFact) and 51428811347 (NFCorpus) wrote them
    "ltr_served_scifact.json": "c80affbe235c46abd332b890164f97e5e77b0baa6c4ba4bf85689dde19e788d5",
    "ltr_served_scifact_raw.json.gz": (
        "fe9cca3b97860e7ecfa744e69dd8fced563b0c0e2a66ce9451d9cd68bc7ecf66"
    ),
    "ltr_served_nfcorpus.json": "498aa7474d61af441e2f4d0ee051f2824860e020ac4c86c9f317b9697f642b81",
    "ltr_served_nfcorpus_raw.json.gz": (
        "0fb074486c7744c464a9069a3ad7774b4d4e713a66172cd62482697b89e93ee9"
    ),
    # the merge of the two and its raw series (gzip with a header time, so rebuilt by content)
    "ltr_served.json": "273e98091ded4fe53f904ec8ee5979f2f920aea6f443261b03033fb9984e3f04",
    "ltr_served_raw.json.gz": "7d8290608b61d72e9f3f9896517b841efb8dd20adec44d1b60faf938c4db6d7d",
}


def test_the_committed_result_is_the_scored_jobs_merged_and_rescored(tmp_path: Path) -> None:
    """The committed job files are the offload artifacts byte for byte; merging them
    and scoring against the frozen prediction at the head Verifier 2 cleared gives the
    committed merge and outcome, and the result counts."""
    import gzip
    import hashlib

    results = RESULTS
    sha = {n: hashlib.sha256((results / n).read_bytes()).hexdigest() for n in SCORED_FILES_SHA256}
    assert sha == SCORED_FILES_SHA256
    for name in (
        "ltr_served_scifact.json",
        "ltr_served_scifact_raw.json.gz",
        "ltr_served_nfcorpus.json",
        "ltr_served_nfcorpus_raw.json.gz",
        "ltr_served_prediction.json",
    ):
        (tmp_path / name).write_bytes((results / name).read_bytes())
    lsv.merge("ltr_served", ["ltr_served_scifact", "ltr_served_nfcorpus"], results=tmp_path)
    assert (tmp_path / "ltr_served.json").read_bytes() == (results / "ltr_served.json").read_bytes()
    with (
        gzip.open(tmp_path / "ltr_served_raw.json.gz", "rb") as a,
        gzip.open(results / "ltr_served_raw.json.gz", "rb") as b,
    ):
        assert a.read() == b.read()
    lsv.outcome("ltr_served", None, tmp_path, SCORED_HEAD)
    rescored = (tmp_path / "ltr_served_outcome.json").read_bytes()
    assert rescored == (results / "ltr_served_outcome.json").read_bytes()
    o = json.loads(rescored)
    assert o["counts"] is True and o["validity"]["valid"] is True
    assert o["validity"]["commit"] == SCORED_HEAD and o["validity"]["commit_dirty"] is False
    assert o["held"] == 15 and o["missed"] == [] and o["not_called"] == []
    assert o["row_decision"]["met"] is True and o["config_check"] == []
