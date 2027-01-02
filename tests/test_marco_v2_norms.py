"""results/marco_v2_norms_prediction.json and its scorer (marco_v2_outcome norms)."""

import copy
import json

import pytest

from search_engine.bench import marco_v2_outcome as mo
from search_engine.bench.marco_v2_outcome import norms_outcome, norms_validity
from search_engine.bench.wiki_outcome import RESULTS

HEAD = "a" * 40


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


@pytest.fixture
def prediction():
    return load("marco_v2_norms_prediction")


@pytest.fixture
def ties():
    return load("marco_v2_ties")


def frozen_argv(prediction):
    return prediction["command"].split(" -m search_engine.bench.marco_v2_scale ", 1)[1].split()


def make_run(prediction, ties, **arms):
    """A run that counts, whose arms are the tie run's with ``arms`` applied as
    {arm_set_metric: value}."""
    run = {
        "phase": "done",
        "argv": frozen_argv(prediction),
        "commit": HEAD,
        "commit_dirty": False,
        "arms": copy.deepcopy(ties["arms"]),
        "build_summary": {"add_build_save_s": 3800.0, "peak_rss_bytes": 15 * 2**30},
        "machine": {"cpu": "test"},
    }
    for key, value in arms.items():
        arm, s, metric = key.rsplit("_", 2)
        run["arms"][arm][s][metric] = value
    return run


def hitting(prediction, ties):
    """A run on which every claim holds."""
    ref = prediction["reference"]
    kw = {}
    for s in ("dev", "dev2"):
        kw[f"lucene_anserini_{s}_rr100"] = ref[s]["mrr100"] + 0.00001
        kw[f"lucene_anserini_{s}_r1000"] = ref[s]["r1000"] - 0.00001
        kw[f"lucene_trec_{s}_rr100"] = ties["arms"]["exact_trec"][s]["rr100"] + 0.0001
    return make_run(prediction, ties, **kw)


def test_the_prediction_names_the_tie_runs_exact_values_and_anserinis(prediction, ties):
    ref = load("marco_v2_full_prediction")["reference"]
    assert prediction["reference"] == ref
    by_id = {c["id"]: c for c in prediction["claims"]}
    for arm in ("exact_trec", "exact_anserini"):
        for s in ("dev", "dev2"):
            assert by_id[f"{arm}_{s}_repeat"]["is"] == ties["arms"][arm][s]["rr100"]
    assert set(prediction["row"]["met_if"]) <= set(by_id)
    assert len(by_id) == len(prediction["claims"]) == 12
    assert "-t 200" in prediction["job"]["runner"]
    # the cap is at least twice the tie run's phases
    assert 2 * sum(v["wall_s"] for v in ties["phases"].values()) <= 200 * 60


def test_every_claim_holds_on_a_hitting_run(prediction, ties):
    out = norms_outcome(prediction, hitting(prediction, ties), ties, HEAD)
    assert out["counts"] and out["held"] == out["of"] == 12 and out["missed"] == []
    assert out["row_decision"]["met"] is True


def test_the_tie_runs_old_norm_arms_miss_the_rounding_claims(prediction, ties):
    out = norms_outcome(prediction, make_run(prediction, ties), ties, HEAD)
    assert out["counts"]
    assert set(out["missed"]) == {
        "lucene_anserini_dev_rounds",
        "lucene_anserini_dev2_near",
        "lucene_anserini_dev2_rounds",
        "lucene_anserini_dev2_r1000_rounds",
    }
    assert out["row_decision"]["met"] is False
    assert out["norm_arms_moved"]["lucene_anserini"] == {"dev": 0.0, "dev2": 0.0}


@pytest.mark.parametrize(
    ("claim", "key", "delta", "also"),
    [
        ("exact_trec_dev_repeat", "exact_trec_dev_rr100", 1e-17, []),
        ("exact_anserini_dev2_repeat", "exact_anserini_dev2_rr100", -1e-17, []),
        ("lucene_trec_dev_shift", "lucene_trec_dev_rr100", 0.00051, []),
        # past 0.0001 the value no longer rounds to the reference either
        (
            "lucene_anserini_dev_near",
            "lucene_anserini_dev_rr100",
            0.000101,
            ["lucene_anserini_dev_rounds"],
        ),
        ("lucene_anserini_dev2_rounds", "lucene_anserini_dev2_rr100", 0.0000501, []),
        ("lucene_anserini_dev_r1000_rounds", "lucene_anserini_dev_r1000", -0.0000501, []),
    ],
)
def test_each_claim_fails_just_past_its_bound(prediction, ties, claim, key, delta, also):
    run = hitting(prediction, ties)
    arm, s, metric = key.rsplit("_", 2)
    base = ties["arms"]["exact_trec"][s]["rr100"] if claim.endswith("shift") else None
    ref = prediction["reference"][s]["mrr100" if metric == "rr100" else "r1000"]
    if claim.endswith("repeat"):
        run["arms"][arm][s][metric] = ties["arms"][arm][s][metric] + delta
        if run["arms"][arm][s][metric] == ties["arms"][arm][s][metric]:
            run["arms"][arm][s][metric] = float.fromhex(ties["arms"][arm][s][metric].hex()) * (
                1 + 1e-15
            )
    elif base is not None:
        run["arms"][arm][s][metric] = base + delta
    else:
        run["arms"][arm][s][metric] = ref + delta
    out = norms_outcome(prediction, run, ties, HEAD)
    assert sorted(out["missed"]) == sorted([claim, *also])


def test_rounds_is_strict_and_symmetric(prediction):
    c = next(c for c in prediction["claims"] if c["id"] == "lucene_anserini_dev_rounds")
    arms = lambda v: {"lucene_anserini": {"dev": {"rr100": v}}}  # noqa: E731
    assert mo.norm_claim_held(c, arms(0.07194999))[1]
    assert mo.norm_claim_held(c, arms(0.07185001))[1]
    assert not mo.norm_claim_held(c, arms(0.07195001))[1]
    assert not mo.norm_claim_held(c, arms(0.07184999))[1]


def test_a_run_that_does_not_count_scores_nothing(prediction, ties):
    good = hitting(prediction, ties)
    for field, value in (
        ("commit", "b" * 40),
        ("commit_dirty", True),
        ("commit_dirty", None),
        ("phase", "search_dev"),
        ("argv", frozen_argv(prediction)[:-1]),
    ):
        run = {**good, field: value}
        out = norms_outcome(prediction, run, ties, HEAD)
        assert out["counts"] is False and out["claims"] == [] and out["validity"]["problems"]
    with pytest.raises(ValueError):
        norms_validity(prediction, good, "abc")


def test_an_unknown_test_is_refused(prediction, ties):
    bad = copy.deepcopy(prediction)
    bad["claims"][0]["test"] = "about"
    with pytest.raises(ValueError):
        norms_outcome(bad, hitting(prediction, ties), ties, HEAD)


def test_the_command_line_needs_a_cleared_head(monkeypatch):
    with pytest.raises(SystemExit):
        mo.main(["norms"])


class _Stop(Exception):
    pass


def test_marco_v2_scale_records_its_commit(monkeypatch, tmp_path):
    """The first payload run() keeps carries run_commit()'s keys (called, not
    grepped: a commented-out line must fail)."""
    import argparse

    from search_engine.bench import marco_v2_scale as ms

    kept = []
    commit = {"commit": "c" * 40, "commit_source": "git rev-parse HEAD", "commit_dirty": False}
    monkeypatch.setattr(ms, "run_commit", lambda: dict(commit))
    monkeypatch.setattr(ms, "machine", lambda: {"cpu": "test"})
    monkeypatch.setattr(ms, "disk", lambda watched: {})
    monkeypatch.setattr(ms, "memory", lambda: {})

    def keep(out, payload):
        kept.append(copy.deepcopy(payload))
        raise _Stop

    monkeypatch.setattr(ms, "keep", keep)
    args = argparse.Namespace(
        data_root=tmp_path / "data",
        index_dir=tmp_path / "idx",
        tar=None,
        limit=10,
        part_docs=5,
        k1=0.9,
        b=0.4,
        out="x",
    )
    with pytest.raises(_Stop):
        ms.run(args)
    assert {k: kept[0][k] for k in commit} == commit


def test_an_uppercase_cleared_head_is_refused(prediction, ties):
    run = hitting(prediction, ties)
    with pytest.raises(ValueError):
        norms_validity(prediction, {**run, "commit": "A" * 40}, "A" * 40)


def test_reported_values_have_their_signs_counts_and_units(prediction, ties):
    out = norms_outcome(prediction, hitting(prediction, ties), ties, HEAD)
    v = out["values"]["lucene_anserini"]
    for s in ("dev", "dev2"):
        assert v[s]["mrr100_minus_reference"] == pytest.approx(0.00001, abs=1e-12)
        assert v[s]["r1000_minus_reference"] == pytest.approx(-0.00001, abs=1e-12)
    assert out["peak_gib"] == 15.0
    assert out["build_s"] == 3800.0
    assert out["cpu"] == "test"
    old = norms_outcome(prediction, make_run(prediction, ties), ties, HEAD)
    assert old["held"] == 8 and old["of"] == 12 and len(old["missed"]) == 4


# Bounds at equality, with dyadic numbers so no rounding decides the case.
@pytest.mark.parametrize(
    ("value", "held"),
    [(0.625, True), (0.375, True), (0.625 + 2**-20, False), (0.375 - 2**-20, False)],
)
def test_near_holds_at_its_tolerance(value, held):
    c = {
        "id": "x",
        "arm": "a",
        "set": "dev",
        "metric": "rr100",
        "test": "near",
        "reference": 0.5,
        "tolerance": 0.125,
    }
    assert mo.norm_claim_held(c, {"a": {"dev": {"rr100": value}}})[1] is held


@pytest.mark.parametrize(
    ("value", "held"),
    [(0.625, True), (0.375, True), (0.625 + 2**-20, False), (0.375 - 2**-20, False)],
)
def test_near_arm_holds_at_its_tolerance(value, held):
    c = {
        "id": "x",
        "arm": "a",
        "set": "dev",
        "metric": "rr100",
        "test": "near_arm",
        "near_arm": "b",
        "tolerance": 0.125,
    }
    arms = {"a": {"dev": {"rr100": value}}, "b": {"dev": {"rr100": 0.5}}}
    assert mo.norm_claim_held(c, arms)[1] is held


@pytest.mark.parametrize(
    ("value", "held"),
    [(0.625, False), (0.375, False), (0.625 - 2**-20, True), (0.375 + 2**-20, True)],
)
def test_rounds_fails_at_its_bound(monkeypatch, value, held):
    monkeypatch.setattr(mo, "ROUNDS", 0.125)
    c = {"id": "x", "arm": "a", "set": "dev", "metric": "rr100", "test": "rounds", "reference": 0.5}
    assert mo.norm_claim_held(c, {"a": {"dev": {"rr100": value}}})[1] is held


def test_norms_main_reads_the_tie_run_and_keeps_the_notes(monkeypatch, tmp_path, prediction, ties):
    run = hitting(prediction, ties)
    full = copy.deepcopy(ties)
    for arm in mo.NORM_ARMS:
        for s in ("dev", "dev2"):
            full["arms"][arm][s]["rr100"] += 0.25  # a wrong baseline would show
    files = {
        "marco_v2_norms_prediction": prediction,
        "marco_v2_norms": run,
        "marco_v2_ties": ties,
        "marco_v2_full": full,
        "marco_v2_norms_outcome": {"notes": ["hand-written"], "reading": "kept"},
    }
    for name, data in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    monkeypatch.setattr(mo, "RESULTS", tmp_path)
    mo.main(["norms", "--cleared-head", HEAD])
    out = json.loads((tmp_path / "marco_v2_norms_outcome.json").read_text())
    assert out["notes"] == ["hand-written"] and out["reading"] == "kept"
    assert out["counts"] is True and out["held"] == 12
    for arm in mo.NORM_ARMS:
        for s in ("dev", "dev2"):
            want = run["arms"][arm][s]["rr100"] - ties["arms"][arm][s]["rr100"]
            assert out["norm_arms_moved"][arm][s] == want
