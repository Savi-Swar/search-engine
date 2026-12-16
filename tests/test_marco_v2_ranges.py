import gzip
import json
import re
from pathlib import Path

import pytest
from test_marco_v2_cost import small_run

from search_engine.bench import marco_v2_cost, marco_v2_ranges
from search_engine.bench.marco_v2_ranges import BASE, CLAIMS, RANGES, ranges_outcome

PREDICTION = json.loads(
    (
        Path(__file__).resolve().parents[1] / "results" / "marco_v2_ranges_prediction.json"
    ).read_text()
)


def test_each_claims_number_is_the_one_in_its_text():
    texts = {c["id"]: c["text"] for c in PREDICTION["claims"]}
    assert set(texts) == {"same_results", *CLAIMS}
    for cid, (_key, op, factor) in CLAIMS.items():
        nums = [float(x) for x in re.findall(r"\d+\.\d+", texts[cid])]
        if factor == 1.0:
            # "below the base's" / "at least the base's"
            assert not nums or nums[0] == 1.0, cid
            assert ("below" in texts[cid]) is (op == "lt"), cid
            assert ("at least" in texts[cid]) is (op == "ge"), cid
        else:
            assert nums[0] == factor, cid
            assert ("at most" in texts[cid]) is (op == "le"), cid
            assert ("at least" in texts[cid]) is (op == "ge"), cid
    assert PREDICTION["definitions"]["base"] == BASE
    assert PREDICTION["definitions"]["ranges_arm"] == RANGES
    assert list(PREDICTION["arms"]) == ["maxscore", BASE, RANGES]


def test_a_harness_run_scores_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.threads = 4
    args.mid_threads = [2]
    args.arms = list(PREDICTION["arms"])
    run = marco_v2_cost.run(args)
    with gzip.open(tmp_path / "results" / "cost_test_raw.json.gz", "rt") as f:
        raw = json.load(f)
    run["machine"]["lscpu"] = {
        "CPU(s)": "4",
        "Thread(s) per core": "2",
        "Core(s) per socket": "2",
        "L3 cache": "x",
    }
    run["machine"]["extension_build"] = "release"
    out = ranges_outcome(PREDICTION, run, raw)
    assert out["of"] == len(PREDICTION["claims"]) == 10
    same = next(c for c in out["claims"] if c["id"] == "same_results")
    assert same["held"] and same["value"] == {a: 0 for a in args.arms}
    r, b = out["values"]["arms"][RANGES], out["values"]["arms"][BASE]
    for name in ("one_client", "two_client", "loaded"):
        assert r[f"{name}_p99_ms"] > 0 and r[f"{name}_cpu_ms_per_query"] > 0
    assert r["tail_ratio"] == pytest.approx(r["slowest_ratio"] / b["slowest_ratio"])
    cpu = next(c for c in out["claims"] if c["id"] == "cpu_paid")
    assert cpu["value"] == r["cpu_ms_per_query"] and cpu["bound"] == b["cpu_ms_per_query"]
    tail = next(c for c in out["claims"] if c["id"] == "tail_faster")
    assert tail["bound"] == 0.70
    assert out["ranges_over_base"]["loaded_p99_ms"] == r["loaded_p99_ms"] / b["loaded_p99_ms"]
    # queries with a posting list ran as two ranges
    terms = raw["arms"]["work"][RANGES]["terms"]
    assert out["queries_split"] == sum(t > 0 for t in terms) > 0


def test_a_mismatch_in_any_pass_fails_same_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.threads = 3
    args.mid_threads = [2]
    args.arms = list(PREDICTION["arms"])
    run = marco_v2_cost.run(args)
    with gzip.open(tmp_path / "results" / "cost_test_raw.json.gz", "rt") as f:
        raw = json.load(f)
    run["machine"]["lscpu"] = dict.fromkeys(
        ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "L3 cache"), "x"
    )
    run["machine"]["extension_build"] = "release"
    run["arms"]["threads_2"][RANGES]["passes"][1]["mismatches"] = 1
    out = ranges_outcome(PREDICTION, run, raw)
    assert "same_results" in out["missed"]
    assert marco_v2_ranges.RESULTS.name == "results"
