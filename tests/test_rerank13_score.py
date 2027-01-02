"""The +7 row's scorer, on made-up rows."""

from __future__ import annotations

import json

import pytest

from search_engine.bench import rerank13_score as rs
from search_engine.bench.splade13 import ALL


def payloads(bm=0.40, fs=0.45, ce=0.50, n=4, sha="m" * 64):
    """BM25, first stage and reranked nDCG@10 per query: every query of every
    dataset at the given value, so each delta is exact."""
    qs = [f"q{i}" for i in range(n)]
    bm25 = {"ranker": "bm25", "results": []}
    rows = []
    for d in ALL:
        bm25["results"].append(
            {"dataset": d, "ndcg@10": bm, "ndcg@10_by_query": dict.fromkeys(qs, bm)}
        )
        rows.append(
            {
                "dataset": d,
                "ndcg@10": ce,
                "ndcg@10_by_query": dict.fromkeys(qs, ce),
                "first_stage_ndcg@10": fs,
                "first_stage_ndcg@10_by_query": dict.fromkeys(qs, fs),
                "model_sha256": sha,
                "pairs": 100 * n,
                "score_s": 1.0,
            }
        )
    reranks = [{"results": rows[:8]}, {"results": rows[8:11]}, {"results": rows[11:]}]
    splade13 = {"datasets": [{"dataset": d, "candidate_ndcg@10": fs} for d in ALL]}
    train = {"steps_done": rs.STEPS, "model_sha256": sha, "log": [{"step": 1, "loss": 2.0}]}
    return train, reranks, splade13, bm25


def by_id(claims):
    return {c["id"]: c for c in claims}


def test_values_from_exact_rows():
    claims, detail = rs.score(*payloads())
    c = by_id(claims)
    assert c["target"]["value"] == pytest.approx(10.0)
    assert c["over_first_stage"]["value"] == pytest.approx(5.0)
    assert c["arguana_vs_first"]["value"] == pytest.approx(5.0)
    assert c["datasets_above_bm25"]["value"] == 13
    assert c["first_stage_repeat"]["value"] == pytest.approx(0.0)
    assert c["one_model"]["value"] == 0 and c["steps_done"]["value"] == rs.STEPS
    assert detail["first_stage_mean13"] == pytest.approx(5.0)
    assert detail["pairs"] == 13 * 400 and detail["training"]["last_loss"] == 2.0
    assert rs.row_met(claims)


def test_the_row_turns_on_the_target_alone():
    claims, _ = rs.score(*payloads(ce=0.4699))  # +6.99
    assert not by_id(claims)["target"]["held"] and not rs.row_met(claims)
    claims, _ = rs.score(*payloads(ce=0.4700000001))
    assert by_id(claims)["target"]["held"] and rs.row_met(claims)


def test_a_row_from_another_model_or_short_training_voids_the_row():
    train, reranks, splade13, bm25 = payloads()
    reranks[1]["results"][0] = dict(reranks[1]["results"][0], model_sha256="x" * 64)
    claims, _ = rs.score(train, reranks, splade13, bm25)
    assert by_id(claims)["one_model"]["value"] == 1 and not rs.row_met(claims)
    train, reranks, splade13, bm25 = payloads()
    claims, _ = rs.score(dict(train, steps_done=rs.STEPS - 1), reranks, splade13, bm25)
    assert not by_id(claims)["steps_done"]["held"] and not rs.row_met(claims)
    claims, _ = rs.score({"steps_done": rs.STEPS}, reranks, splade13, bm25)
    assert by_id(claims)["one_model"]["value"] == 13  # no recorded sha: nothing matches


def test_a_first_stage_that_does_not_repeat_splade13_voids_the_row():
    train, reranks, splade13, bm25 = payloads()
    splade13["datasets"][3]["candidate_ndcg@10"] += 0.0031
    claims, _ = rs.score(train, reranks, splade13, bm25)
    assert by_id(claims)["first_stage_repeat"]["value"] == pytest.approx(0.0031)
    assert not rs.row_met(claims)


def test_every_dataset_exactly_once():
    train, reranks, splade13, bm25 = payloads()
    with pytest.raises(SystemExit, match="more than one file"):
        rs.score(train, [*reranks, {"results": reranks[2]["results"][:1]}], splade13, bm25)
    with pytest.raises(SystemExit, match="missing"):
        rs.score(train, reranks[:2], splade13, bm25)


def test_outcome_writes_and_keeps_prose(tmp_path):
    train, reranks, splade13, bm25 = payloads()
    files = dict(zip(rs.RERANK_FILES, reranks, strict=True))
    files |= {rs.TRAIN: train, rs.SPLADE13: splade13, rs.BM25_FILE: bm25}
    for name, payload in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    (tmp_path / "t_outcome.json").write_text(json.dumps({"reading": "kept", "held": -1}))
    out = rs.outcome("t", tmp_path)
    got = json.loads((tmp_path / "t_outcome.json").read_text())
    # +10 everywhere: over the high bound, under the big-dataset bounds, and
    # neither the Touche loss nor ArguAna's flat change the claims expect
    missed = ["mean13_high", "nq", "fever", "dbpedia", "touche", "arguana_vs_first"]
    assert got["reading"] == "kept" and got["missed"] == missed
    assert got["held"] == out["held"] == len(rs.CLAIMS) - len(missed) and got["row_met"] is True


def test_claims_match_the_prediction_once_it_exists():
    from search_engine.bench.util import RESULTS_DIR

    path = RESULTS_DIR / "rerank13_prediction.json"
    if not path.exists():
        pytest.skip("prediction not written yet")
    pred = json.loads(path.read_text())
    assert [(c["id"], c["op"], c["bound"]) for c in pred["claims"]] == [
        (cid, op, bound) for cid, _, op, bound in rs.CLAIMS
    ]
    assert pred["experiment"]["steps"] == rs.STEPS


def varied_payloads(ce_delta, spread=0.02, n=6, bm=0.40, sha="m" * 64):
    """Like ``payloads`` but each dataset has its own reranked delta (points,
    ``ce_delta[d]``) and the values vary by query, so the interval has width:
    BM25 drifts over the queries, and the reranked change alternates
    +-``spread`` around the delta (zero mean, ``n`` even). A delta of 0 copies
    BM25's values exactly, so that dataset is level to the last bit."""
    assert n % 2 == 0
    train, reranks, splade13, bm25 = payloads(n=n, bm=bm, sha=sha)
    qs = [f"q{i}" for i in range(n)]
    base = {q: bm + 0.01 * i for i, q in enumerate(qs)}
    for res in bm25["results"]:
        res["ndcg@10_by_query"] = dict(base)
    for r in rerank_rows_of(reranks):
        d = ce_delta[r["dataset"]] / 100
        r["ndcg@10_by_query"] = (
            dict(base)
            if d == 0
            else {q: base[q] + d + (spread if i % 2 else -spread) for i, q in enumerate(qs)}
        )
    return train, reranks, splade13, bm25


def rerank_rows_of(reranks):
    return [r for p in reranks for r in p["results"]]


DELTAS = {d: 1.0 + i for i, d in enumerate(ALL)}  # every dataset its own delta


def test_each_dataset_claim_reads_its_own_dataset():
    claims, detail = rs.score(*varied_payloads(DELTAS))
    c = by_id(claims)
    got = {d["dataset"]: d["delta_points"] for d in detail["datasets"]}
    assert len(set(got.values())) == 13
    # written out here, not read from the module, so a wrong mapping fails
    mapping = {
        "nq": "nq",
        "fever": "fever",
        "trec_covid": "trec-covid",
        "fiqa": "fiqa",
        "dbpedia": "dbpedia-entity",
        "hotpotqa": "hotpotqa",
        "touche": "touche2020",
    }
    assert mapping == rs.BY_DATASET
    for cid, name in mapping.items():
        assert c[cid]["value"] == pytest.approx(got[name]), cid
        assert c[cid]["value"] == pytest.approx(DELTAS[name], abs=1e-9), cid


def test_ci13_low_is_the_lower_end_of_compares_interval():
    from search_engine.bench.compare_splade import compare

    train, reranks, splade13, bm25 = varied_payloads(DELTAS, spread=0.2)
    claims, _ = rs.score(train, reranks, splade13, bm25)
    c = by_id(claims)
    cmp = compare(bm25, {"results": rerank_rows_of(reranks)}, None)
    low, high = cmp["mean_ci95_points"]
    assert low < c["target"]["value"] < high  # the interval has width
    assert c["ci13_low"]["value"] == pytest.approx(low)
    assert c["ci13_low"]["value"] != pytest.approx(high)


def test_a_dataset_level_with_bm25_is_not_above_it():
    deltas = dict(DELTAS, scifact=0.0)
    claims, detail = rs.score(*varied_payloads(deltas))
    zero = next(d for d in detail["datasets"] if d["dataset"] == "scifact")
    assert zero["delta_points"] == 0.0
    assert by_id(claims)["datasets_above_bm25"]["value"] == 12


def test_no_recorded_model_hash_anywhere_voids_the_run():
    train, reranks, splade13, bm25 = payloads()
    train = {k: v for k, v in train.items() if k != "model_sha256"}
    for p in reranks:
        p["results"] = [{k: v for k, v in r.items() if k != "model_sha256"} for r in p["results"]]
    claims, _ = rs.score(train, reranks, splade13, bm25)
    one = by_id(claims)["one_model"]
    assert one["value"] == 13 and not one["held"]
    assert not rs.row_met(claims)


def test_a_training_record_without_steps_done_voids_the_run():
    train, reranks, splade13, bm25 = payloads()
    train = {k: v for k, v in train.items() if k != "steps_done"}
    claims, _ = rs.score(train, reranks, splade13, bm25)
    steps = by_id(claims)["steps_done"]
    assert steps["value"] is None and not steps["held"]
    assert by_id(claims)["target"]["held"] and not rs.row_met(claims)


# the push script's check: a scored session must be the prediction's session


def committed_plan():
    from search_engine.bench.util import RESULTS_DIR

    pred = json.loads((RESULTS_DIR / "rerank13_prediction.json").read_text())
    add = json.loads((RESULTS_DIR / "rerank13_prediction_addendum.json").read_text())
    return pred, add


def test_the_committed_plan_gives_each_session_its_cap():
    pred, add = committed_plan()
    caps = {n: rs.session_plan(pred, add, n)["cap_s"] for n in "ABC"}
    assert caps == {"A": 10800, "B": 17280, "C": 15120}
    # the addendum only widened C, to at least 1.25 x its worst case
    assert rs.session_plan(pred, None, "C")["cap_s"] == 11880
    c = rs.session_plan(pred, add, "C")
    assert c["cap_s"] >= 1.25 * c["worst_h"] * 3600
    assert c["ledger_cap_h"] >= c["cap_s"] / 3600 + 0.1
    # nothing else in the plan moved
    assert set(add["sessions"]) == {"C"} and set(add["sessions"]["C"]) == {"cap_s", "ledger_cap_h"}


def push_args(plan, **change):
    a = {k: plan[k] for k in ("phase", "eval", "result", "kernel", "steps", "slices")}
    a |= {"cap": None} | change
    return a["phase"], a["eval"], a["result"], a["kernel"], a["cap"], a["steps"], a["slices"]


def test_a_push_must_match_its_session():
    pred, add = committed_plan()
    for n in "ABC":
        plan = rs.session_plan(pred, add, n)
        assert rs.check_push(plan, *push_args(plan)) == []
        assert rs.check_push(plan, *push_args(plan, cap=plan["cap_s"])) == []
        assert (plan["steps"], plan["slices"]) == (25000, "--slice-docs 200000")
        bad_values = (
            ("phase", "rehearse"),
            ("eval", "nq"),
            ("result", "x"),
            ("kernel", "o/k"),
            ("steps", 24999),
            ("slices", ""),
        )
        for key, bad in bad_values:
            assert len(rs.check_push(plan, *push_args(plan, **{key: bad}))) == 1, (n, key)
        assert rs.check_push(plan, *push_args(plan, cap=plan["cap_s"] + 1)) == [
            f"CAP_S {plan['cap_s'] + 1}, planned {plan['cap_s']}"
        ]
    plan = dict(rs.session_plan(pred, add, "A"), cap_s=None)
    assert rs.check_push(plan, *push_args(plan)) == ["no cap_s planned (got None)"]
    with pytest.raises(SystemExit):
        rs.session_plan(pred, add, "D")


def test_the_session_command_prints_the_cap_or_refuses():
    import subprocess
    import sys

    from search_engine.bench.util import RESULTS_DIR

    pred, add = committed_plan()
    plan = rs.session_plan(pred, add, "C")
    base = [
        sys.executable, "-m", "search_engine.bench.rerank13_score", "session", "C",
        str(RESULTS_DIR / "rerank13_prediction.json"),
        str(RESULTS_DIR / "rerank13_prediction_addendum.json"),
        "--phase", plan["phase"], "--eval", plan["eval"], "--result", plan["result"],
        "--kernel", plan["kernel"], "--steps", "25000", "--slices=--slice-docs 200000",
    ]  # fmt: skip
    ok = subprocess.run(base, capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "15120"
    old_cap = subprocess.run([*base, "--cap", "11880"], capture_output=True, text=True)
    assert old_cap.returncode != 0 and "CAP_S 11880, planned 15120" in old_cap.stderr
    no_add = subprocess.run(
        [b for b in base if "addendum" not in b], capture_output=True, text=True
    )
    assert no_add.returncode == 0 and no_add.stdout.strip() == "11880"
