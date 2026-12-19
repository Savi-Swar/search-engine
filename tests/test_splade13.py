"""The 13-dataset SPLADE prediction's basis and scorer (bench/splade13.py)."""

from __future__ import annotations

import json

import pytest

from search_engine.bench import splade13 as s
from search_engine.bench.util import RESULTS_DIR

PRED = json.loads((RESULTS_DIR / "splade13_prediction.json").read_text())


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def basis_numbers() -> dict:
    """The prediction's basis, rebuilt from the committed files and the
    published table it quotes."""
    pub = PRED["basis"]["published_ndcg10"]
    bm = {r["dataset"]: r["ndcg@10"] for r in load("beir_bm25")["results"]}
    pipe = {r["dataset"]: r["ndcg@10"] for r in load("beir_splade_reference")["results"]}
    ours = {r["dataset"]: r["ndcg@10"] for r in load(s.SHORT)["results"] if r["q_len"] == s.Q_LEN}
    ref = {d: round(pipe[d] * 100 if d in pipe else pub[d], 4) for d in s.ALL}
    rd = {d: ref[d] - bm[d] * 100 for d in s.ALL}
    od = {d: (ours[d] - bm[d]) * 100 for d in s.SMALL}
    gap = sum(rd[d] - od[d] for d in s.SMALL) / 6
    ratio = sum(od.values()) / sum(rd[d] for d in s.SMALL)
    add = {d: rd[d] - gap for d in s.BIG}
    rat = {d: (rd[d] * ratio if rd[d] > 0 else rd[d]) for d in s.BIG}

    def r3(x: float) -> float:
        return round(x, 3)

    def m13(b: dict) -> float:
        return (sum(od.values()) + sum(b.values())) / 13

    return {
        "reference_ndcg10": ref,
        "our_bm25_ndcg10": {d: r3(bm[d] * 100) for d in s.ALL},
        "reference_minus_bm25": {d: r3(rd[d]) for d in s.ALL},
        "short_minus_bm25_small": {d: r3(od[d]) for d in s.SMALL},
        "short_mean_small": r3(sum(od.values()) / 6),
        "short_gap_to_reference_small_mean": r3(gap),
        "short_share_of_reference_small": r3(ratio),
        "model_additive": {
            "big": {d: r3(v) for d, v in add.items()},
            "big7": r3(sum(add.values()) / 7),
            "mean13": r3(m13(add)),
        },
        "model_ratio": {
            "big": {d: r3(v) for d, v in rat.items()},
            "big7": r3(sum(rat.values()) / 7),
            "mean13": r3(m13(rat)),
        },
        "reference_mean13": r3(sum(rd.values()) / 13),
    }


def test_the_basis_follows_from_the_committed_files() -> None:
    got = basis_numbers()
    for key, value in got.items():
        assert PRED["basis"][key] == value, key
    # the published column as Table 4 prints it, and the three we ran ourselves
    assert sorted(PRED["basis"]["published_ndcg10"]) == sorted(s.ALL)
    assert set(load("beir_splade_reference")["results"][i]["dataset"] for i in range(3)) == {
        "scifact",
        "nfcorpus",
        "arguana",
    }
    # the reading's figures
    b = PRED["basis"]
    for text in (
        f"{b['short_gap_to_reference_small_mean']:.2f} points",
        f"gives +{b['model_additive']['mean13']:.2f} over 13",
        f"{b['short_share_of_reference_small']:.2f} of the reference's",
        f"gives +{b['model_ratio']['mean13']:.2f}",
        f"loses {-b['reference_minus_bm25']['touche2020']:.1f} points",
        f"takes {-b['model_ratio']['big']['touche2020'] / 13:.1f} (ratio) to "
        f"{-b['model_additive']['big']['touche2020'] / 13:.1f} (additive)",
    ):
        assert text in b["reading"], text
    # the short model's committed small-six mean is the one the docs quote
    assert f"{b['short_mean_small']:.2f}" == "3.38"


def test_the_prediction_carries_the_scorer_s_claims_and_the_models_sit_inside_them() -> None:
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in PRED["claims"]] == [
        tuple(c) for c in s.CLAIMS
    ]
    bounds = {c["id"]: (c["op"], c["bound"]) for c in PRED["claims"]}
    for model in ("model_additive", "model_ratio"):
        m = PRED["basis"][model]
        vals = {
            "mean13_low": m["mean13"],
            "mean13_high": m["mean13"],
            "target_missed": m["mean13"],
            "big7": m["big7"],
            **{cid: m["big"][name] for cid, name in s.BY_DATASET.items()},
        }
        for cid, v in vals.items():
            op, bound = bounds[cid]
            assert s.OPS[op](v, bound), (model, cid, v)
    assert PRED["expected"]["mean13"] == round(
        (PRED["basis"]["model_additive"]["mean13"] + PRED["basis"]["model_ratio"]["mean13"]) / 2,
        1,
    )


# -- the scorer on made-up runs ------------------------------------------------

QUERIES = 6


def per_query(base: float, delta: float) -> dict[str, float]:
    # spread around the mean so the bootstrap has something to resample
    return {f"q{i}": base + delta + (0.01 if i % 2 else -0.01) for i in range(QUERIES)}


def payload(deltas: dict[str, float], sha: str | None = None, q_len: int = 64) -> dict:
    out = []
    for d, delta in deltas.items():
        by_q = per_query(0.4, delta / 100)
        out.append(
            {
                "dataset": d,
                "q_len": q_len,
                "ndcg@10": sum(by_q.values()) / QUERIES,
                "ndcg@10_by_query": by_q,
                "model_sha256": sha,
            }
        )
    return {"results": out}


def bm25() -> dict:
    return {
        "ranker": "bm25",
        "results": [
            {"dataset": d, "ndcg@10": 0.4, "ndcg@10_by_query": per_query(0.4, 0.0)} for d in s.ALL
        ],
    }


GOOD_BIG = {
    "quora": 2.0,
    "touche2020": -20.0,
    "nq": 15.0,
    "dbpedia-entity": 7.0,
    "hotpotqa": 2.0,
    "fever": 9.0,
    "climate-fever": 3.0,
}


# per-dataset offsets on SMALL that sum to zero, so a mean over part of SMALL
# differs from the mean over all six
OFFSETS = (-1.0, 1.0, -2.0, 2.0, -0.5, 0.5)


def fake(long_small: float = 3.5, short_small: float = 3.0, big=None, mismatched: int = 0):
    short = payload({d: short_small + o for d, o in zip(s.SMALL, OFFSETS, strict=True)})
    long = payload({d: long_small + o for d, o in zip(s.SMALL, OFFSETS, strict=True)}, sha="L" * 64)
    pick_sha = "L" * 64 if long_small >= short_small else s.SHORT_SHA
    b = payload(big or GOOD_BIG, sha=pick_sha)
    b["shard_check"] = {"datasets": ["scifact"], "mismatched_queries": mismatched}
    return short, long, b, bm25()


def held(*args) -> dict[str, bool]:
    claims, _ = s.score(*args)
    return {c["id"]: c["held"] for c in claims}


def test_a_run_like_the_prediction_holds_every_claim() -> None:
    h = held(*fake())
    assert all(h.values()), [k for k, v in h.items() if not v]
    _claims, detail = s.score(*fake())
    assert detail["chosen"] == "long"
    assert detail["long_small"] == pytest.approx(3.5)
    assert detail["short_small"] == pytest.approx(3.0)
    assert detail["mean13"] == pytest.approx((6 * 3.5 + sum(GOOD_BIG.values())) / 13)
    assert detail["big7"] == pytest.approx(sum(GOOD_BIG.values()) / 7)


def test_the_smaller_mean_on_small_loses_the_choice_and_a_tie_goes_to_long() -> None:
    assert s.score(*fake(long_small=2.0, short_small=3.0))[1]["chosen"] == "short"
    assert s.score(*fake(long_small=3.0, short_small=3.0))[1]["chosen"] == "long"


def test_the_large_datasets_must_come_from_the_chosen_model() -> None:
    short, long, big, b = fake(long_small=2.0, short_small=3.0)
    assert held(short, long, big, b)["big_model"]
    for r in big["results"]:
        r["model_sha256"] = "L" * 64  # long's vectors, though short was chosen
    assert not held(short, long, big, b)["big_model"]


@pytest.mark.parametrize(
    ("change", "missed"),
    [
        ({"long_small": 5.0}, {"long_vs_short_high"}),
        ({"long_small": 1.5}, {"long_vs_short_low"}),
        ({"big": {**GOOD_BIG, "nq": 7.9}}, {"nq"}),
        ({"big": {**GOOD_BIG, "fever": 3.9}}, {"fever"}),
        ({"big": {**GOOD_BIG, "dbpedia-entity": 2.9}}, {"dbpedia"}),
        ({"big": {**GOOD_BIG, "hotpotqa": -2.1}}, {"hotpotqa"}),
        ({"big": {**GOOD_BIG, "climate-fever": -0.1}}, {"climate_fever"}),
        ({"big": {**GOOD_BIG, "quora": -3.1}}, {"quora_low"}),
        ({"big": {**GOOD_BIG, "quora": 6.1}}, {"quora_high"}),
        ({"big": {**GOOD_BIG, "touche2020": -9.9}}, {"touche"}),
        ({"mismatched": 1}, {"shards_exact"}),
    ],
)
def test_each_claim_catches_its_own_miss(change: dict, missed: set[str]) -> None:
    h = held(*fake(**change))
    assert {k for k, v in h.items() if not v} == missed


def test_the_mean_claims_and_the_target() -> None:
    hi = {d: v + 9.0 for d, v in GOOD_BIG.items()}  # mean13 about 8.4
    h = held(*fake(big=hi))
    assert not h["mean13_high"] and not h["target_missed"] and h["mean13_low"]
    lo = {d: v - 9.0 for d, v in GOOD_BIG.items()}
    h = held(*fake(long_small=0.5, short_small=0.0, big=lo))
    assert not h["mean13_low"] and not h["big7"] and h["target_missed"]


def test_the_interval_claim_reads_the_bootstrap_s_lower_end() -> None:
    short, long, big, b = fake(long_small=0.0, short_small=0.0, big={d: 0.0 for d in s.BIG})
    # every query moves by +-5 points, the mean by nothing: an interval around 0
    for payload_ in (short, long, big):
        for r in payload_["results"]:
            base = b["results"][0]["ndcg@10_by_query"]
            r["ndcg@10_by_query"] = {
                q: v + (0.05 if i % 3 else -0.10) + (r["ndcg@10"] - 0.4)
                for i, (q, v) in enumerate(sorted(base.items()))
            }
    claims, detail = s.score(short, long, big, b)
    lo, hi = detail["mean13_ci95"]
    assert lo < 0.0 < hi
    assert not {c["id"]: c["held"] for c in claims}["ci13_low"]


def test_the_target_claim_is_strict() -> None:
    # 4.0 exactly meets the target, so the claim that it is missed fails there
    assert not s.OPS["lt"](4.0, 4.0) and s.OPS["lt"](3.999, 4.0)
    assert s.OPS["gt"](0.001, 0.0) and not s.OPS["gt"](0.0, 0.0)


def test_missing_rows_and_mixed_models_are_refused() -> None:
    short, long, big, b = fake()
    big["results"] = big["results"][1:]
    with pytest.raises(SystemExit, match="no rows"):
        s.score(short, long, big, b)
    short, long, big, b = fake()
    long["results"][0]["model_sha256"] = "M" * 64
    with pytest.raises(SystemExit, match="more than one model"):
        s.score(short, long, big, b)
    # rows at another query length do not count
    short, long, big, b = fake()
    long = payload({d: 3.5 for d in s.SMALL}, sha="L" * 64, q_len=32)
    with pytest.raises(SystemExit, match="no rows at q_len 64"):
        s.score(short, long, big, b)


def test_the_addendum_fixes_the_training_settings_and_the_datasets() -> None:
    add = json.loads((RESULTS_DIR / "splade13_prediction_addendum.json").read_text())
    plan = json.loads((RESULTS_DIR / "splade_abl_d256_plan.json").read_text())
    t = add["training"]
    # the kernel's own sizing formula, with the ablation's probe rate
    assert t["steps"] == int(plan["probe_steps_per_s"] * 6.0 * 3600 * 0.95) // 100 * 100
    assert (t["warmup"], t["reg_warmup"]) == (t["steps"] // 43, 5 * t["steps"] // 43)
    assert f"STEPS={t['steps']} D_LEN=256 GRAD_CKPT=1" in t["push_env"]
    assert (t["d_len"], t["batch"], t["lambda_q"], t["lambda_d"]) == (256, 32, 1e-3, 1e-3)
    from search_engine.pins import revision_for

    assert t["base_revision"] == revision_for(t["base"])
    assert add["datasets"]["all_13"] == list(s.ALL)
    assert add["datasets"]["small"] == list(s.SMALL) and add["datasets"]["big"] == list(s.BIG)
    assert len(set(s.ALL)) == 13
    assert add["written_at"] > PRED["written_at"]


def test_bm25_by_query_covers_the_13_and_repeats_the_committed_bm25() -> None:
    by_query = {
        r["dataset"]: r
        for r in json.loads((RESULTS_DIR / "bm25_by_query.json").read_text())["results"]
    }
    bm25 = {
        r["dataset"]: r["ndcg@10"]
        for r in json.loads((RESULTS_DIR / "beir_bm25.json").read_text())["results"]
    }
    assert set(by_query) == set(s.ALL)
    for name, r in by_query.items():
        assert r["ndcg@10"] == bm25[name]
        assert len(r["ndcg@10_by_query"]) == r["num_queries"]
        mean = sum(r["ndcg@10_by_query"].values()) / r["num_queries"]
        assert abs(mean - r["ndcg@10"]) < 1e-12


def test_long_s_hash_comes_from_the_model_file_when_its_rows_name_none() -> None:
    short, long, big, b = fake()
    for r in long["results"]:
        r["model_sha256"] = None
    with pytest.raises(SystemExit, match="sha256 is unknown"):
        s.score(short, long, big, b)
    assert held(short, long, big, b, "L" * 64)["big_model"]
    assert not held(short, long, big, b, "N" * 64)["big_model"]
    # a hash in the rows and another in the file is refused
    short, long, big, b = fake()
    with pytest.raises(SystemExit, match="rows name model"):
        s.score(short, long, big, b, "N" * 64)
    assert held(short, long, big, b, "L" * 64)["big_model"]
    # short chosen: long's hash is not needed
    short, long, big, b = fake(long_small=2.0, short_small=3.0)
    for r in long["results"]:
        r["model_sha256"] = None
    assert held(short, long, big, b)["big_model"]


def test_the_v4_model_file_names_the_fetched_weights() -> None:
    m = load(s.LONG_MODEL)
    assert len(m["model_sha256"]) == 64
    assert s.model_sha(load(s.LONG)) in (None, m["model_sha256"])
