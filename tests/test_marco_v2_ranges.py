import gzip
import json
import re
from pathlib import Path

import pytest
from test_marco_v2_cost import small_run

from search_engine.bench import marco_v2_cost, marco_v2_ranges
from search_engine.bench.marco_v2_ranges import (
    BASE,
    CLAIMS,
    COUNTS,
    RANGES,
    SLOW_FACTOR,
    SLOW_MS,
    ranges_outcome,
)

PREDICTION = json.loads(
    (
        Path(__file__).resolve().parents[1] / "results" / "marco_v2_ranges_prediction.json"
    ).read_text()
)
PREDICTION2 = json.loads(
    (
        Path(__file__).resolve().parents[1] / "results" / "marco_v2_ranges2_prediction.json"
    ).read_text()
)


@pytest.mark.parametrize("pred", [PREDICTION, PREDICTION2], ids=["first", "second"])
def test_each_claims_number_is_the_one_in_its_text(pred: dict) -> None:
    texts = {c["id"]: c["text"] for c in pred["claims"]}
    extra = set(COUNTS) if pred is PREDICTION2 else set()
    assert set(texts) == {"same_results", *CLAIMS, *extra}
    if extra:
        few = texts["few_slowed"]
        assert f"At most {COUNTS['few_slowed'][2]} queries" in few
        assert f"over {SLOW_MS:.0f} ms" in few and f"more than {SLOW_FACTOR} times" in few
        assert "more often than it pushes" in texts["shares_bounded"]
        assert pred["definitions"]["slowed"].startswith(
            f"a query whose one-thread per-query time is over {SLOW_MS:.0f} ms under the base "
            f"and more than {SLOW_FACTOR} times"
        )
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
    assert pred["definitions"]["base"] == BASE
    assert pred["definitions"]["ranges_arm"] == RANGES
    assert list(pred["arms"]) == ["maxscore", BASE, RANGES]


def test_a_harness_run_scores_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.threads = 4
    args.mid_threads = [2]
    args.arms = list(PREDICTION2["arms"])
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
    out = ranges_outcome(PREDICTION2, run, raw)
    assert out["of"] == len(PREDICTION2["claims"]) == 12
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
    # the fix's counter is recorded, and no range published more than it pushed
    assert out["by_group"]["shares_over_heap_pushes"] == 0
    shares = next(c for c in out["claims"] if c["id"] == "shares_bounded")
    assert shares["held"] and shares["value"] == 0
    # queries with a posting list ran as two ranges
    terms = raw["arms"]["work"][RANGES]["terms"]
    assert out["queries_split"] == sum(t > 0 for t in terms) > 0


def test_a_mismatch_in_any_pass_fails_same_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = small_run(tmp_path, monkeypatch)
    args.threads = 3
    args.mid_threads = [2]
    args.arms = list(PREDICTION2["arms"])
    run = marco_v2_cost.run(args)
    with gzip.open(tmp_path / "results" / "cost_test_raw.json.gz", "rt") as f:
        raw = json.load(f)
    run["machine"]["lscpu"] = dict.fromkeys(
        ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "L3 cache"), "x"
    )
    run["machine"]["extension_build"] = "release"
    run["arms"]["threads_2"][RANGES]["passes"][1]["mismatches"] = 1
    out = ranges_outcome(PREDICTION2, run, raw)
    assert "same_results" in out["missed"]
    assert marco_v2_ranges.RESULTS.name == "results"


RESULTS = Path(__file__).resolve().parents[1] / "results"


def probe_fragments() -> list[str]:
    """The local diagnostic's numbers, from results/ranges_probe.json."""
    runs = json.loads((RESULTS / "ranges_probe.json").read_text())["runs"]

    def row(run: str, arm: str) -> dict:
        return next(r for r in runs[run]["rows"] if r["query"] == "common" and r["arm"] == arm)

    out = []
    for run in ("per_step_publish", "padded_line", "publish_on_rise"):
        b, r = row(run, BASE), row(run, RANGES)
        assert b["steps"] == r["steps"] == 1_500_000
        out.append(f"{r['wall_ms']:.2f} ms")
        out.append(f"{b['wall_ms']:.2f}")
        if run != "padded_line":
            out.append(f"{r['cpu_ms'] / b['cpu_ms']:.2f} times")
    return out


def outcome_fragments(o: dict) -> list[str]:
    """Every number in the first run's prose, rebuilt from its computed keys."""
    v, ob, g = o["values"]["arms"], o["ranges_over_base"], o["by_group"]
    r, b = v[RANGES], v[BASE]
    out = [
        f"{r['one_client_p99_ms']:.1f} ms against the base's {b['one_client_p99_ms']:.1f} ms "
        f"({ob['one_client_p99_ms']:.3f})",
        f"{ob['one_client_qps']:.3f} times the base's",
        f"{r['two_client_p99_ms']:.1f} ms against {b['two_client_p99_ms']:.1f} ms "
        f"({ob['two_client_p99_ms']:.3f})",
        f"{r['loaded_p99_ms']:.1f} ms against {b['loaded_p99_ms']:.1f} ms "
        f"({ob['loaded_p99_ms']:.3f}), at {ob['loaded_qps']:.3f}",
        f"took {g['base_slowest_1pct']['time']:.2f} of the base's time split, "
        f"at {g['base_slowest_1pct']['cpu']:.3f} of its CPU",
        f"stopped at {ob['one_client_p99_ms']:.3f}",
        f"{g['slowed']} queries that took over 20 ms",
        f"median {g['slowed_terms_median']:.0f} terms",
        f"took {g['ranges_slowest_1pct']['time']:.3f} times the base's time",
        f"at {g['ranges_slowest_1pct']['cpu']:.3f} times its CPU",
        f"{ob['one_client_cpu_ms_per_query']:.2f} times the base's",
        f"{g['base_tenths'][0]['cpu']:.2f} times on the base's fastest tenth, "
        f"{g['base_tenths'][9]['cpu']:.2f} times on its slowest tenth",
        f"it was {ob['one_client_cpu_ms_per_query']:.2f}",
    ]
    return out + probe_fragments()


def test_the_first_runs_prose_numbers_follow_from_its_values():
    o = json.loads((RESULTS / "marco_v2_ranges_outcome.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in marco_v2_ranges.PROSE)
    for frag in outcome_fragments(o):
        assert frag in prose, frag
    # the process clock agreed with the threads' sum within 0.3% in every pass
    run = json.loads((RESULTS / "marco_v2_ranges.json").read_text())
    worst = max(
        abs(p["process_cpu_ms_per_query"] / p["cpu_ms_per_query"] - 1)
        for kind in ("one_thread", "threads_2", "all_cores")
        for arm in run["arms"]["order"]
        for p in run["arms"][kind][arm]["passes"]
    )
    assert worst < 0.003 and "within 0.3%" in prose
    assert o["held"] == 8 and o["missed"] == ["one_client_p99_much_down", "cpu_bounded"]


def test_the_second_predictions_basis_follows_from_the_first_run():
    o = json.loads((RESULTS / "marco_v2_ranges_outcome.json").read_text())
    pred = json.loads((RESULTS / "marco_v2_ranges2_prediction.json").read_text())
    basis = " ".join(pred["basis"])
    ob, g = o["ranges_over_base"], o["by_group"]
    for frag in [
        f"one-client p99 {ob['one_client_p99_ms']:.3f} of the base's",
        f"two-client {ob['two_client_p99_ms']:.3f}",
        f"loaded {ob['loaded_p99_ms']:.3f} at {ob['loaded_qps']:.3f}",
        f"CPU per query {ob['one_client_cpu_ms_per_query']:.2f} times",
        f"took {g['base_slowest_1pct']['time']:.2f} of the base's time",
        f"{g['slowed']} queries over 20 ms",
        f"took {g['ranges_slowest_1pct']['time']:.3f} times",
        f"({g['base_tenths'][0]['cpu']:.2f} times on the base's fastest tenth)",
        *probe_fragments(),
    ]:
        assert frag in basis, frag
    first = json.loads((RESULTS / "marco_v2_ranges_prediction.json").read_text())
    ids = [c["id"] for c in pred["claims"]]
    assert ids == [c["id"] for c in first["claims"]] + ["few_slowed", "shares_bounded"]
    for a, c in zip(first["claims"], pred["claims"], strict=False):
        assert a["text"] == c["text"]
    assert "--out marco_v2_ranges2 " in pred["run"]


def test_the_probe_runs_both_arms_on_a_small_index():
    from search_engine import InvertedIndex
    from search_engine.bench import ranges_probe

    ix = InvertedIndex(k1=0.9, b=0.4)
    for d in range(3000):
        ix.add(f"d{d}", f"common w{d % 7}x w{d % 5}x")
    ix.build()
    rows = ranges_probe.probe(ix)
    assert len(rows) == len(ranges_probe.QUERIES) * len(ranges_probe.ARMS)
    one = [r for r in rows if r["query"] == "common"]
    assert {r["arm"] for r in one} == set(ranges_probe.ARMS)
    assert one[0]["steps"] == one[1]["steps"] == 3000 and all(r["cpu_ms"] > 0 for r in rows)


def outcome2_fragments(o: dict, first: dict) -> list[str]:
    """Every number in the second run's prose, rebuilt from its computed keys
    and the first run's."""
    v, ob, g = o["values"]["arms"], o["ranges_over_base"], o["by_group"]
    r, b = v[RANGES], v[BASE]
    ob1, g1 = first["ranges_over_base"], first["by_group"]
    return [
        f"{r['one_client_p99_ms']:.1f} ms against the base's {b['one_client_p99_ms']:.1f} ms "
        f"({ob['one_client_p99_ms']:.3f})",
        f"{ob['one_client_qps']:.3f} times the base's",
        f"{r['two_client_p99_ms']:.1f} ms against {b['two_client_p99_ms']:.1f} ms "
        f"({ob['two_client_p99_ms']:.3f})",
        f"{r['loaded_p99_ms']:.1f} ms against {b['loaded_p99_ms']:.1f} ms "
        f"({ob['loaded_p99_ms']:.3f}), at {ob['loaded_qps']:.3f}",
        f"{g['slowed']} queries that took over 20 ms",
        f"(the first run: {g1['slowed']})",
        f"took {g['ranges_slowest_1pct']['time']:.3f} of the base's time",
        f"at {g['ranges_slowest_1pct']['cpu']:.3f} times its CPU",
        f"slowest 1% took {g['base_slowest_1pct']['time']:.3f} of its time split",
        f"was {ob['one_client_cpu_ms_per_query']:.2f} times the base's",
        f"{g['base_tenths'][0]['cpu']:.2f} times on the base's fastest tenth and "
        f"{g['base_tenths'][9]['cpu']:.2f} times on its slowest tenth",
        f"(the first run, on another CPU: {g1['base_tenths'][0]['cpu']:.2f} and "
        f"{g1['base_tenths'][9]['cpu']:.2f})",
        f"({ob['loaded_cpu_ms_per_query']:.2f} times the base's per query at four clients)",
        f"it was {ob['one_client_p99_ms']:.3f}",
        f"({ob1['loaded_p99_ms']:.3f} at {ob1['loaded_qps']:.3f}); it was",
        f"I expected CPU per query at most 1.15 times the base's; it was "
        f"{ob['one_client_cpu_ms_per_query']:.2f}",
        f"at one client ({ob['one_client_p99_ms']:.3f} of the base's on the AMD EPYC 7763; "
        f"the first run, on the Intel Xeon 6975P-C, {ob1['one_client_p99_ms']:.3f})",
        f"at two clients ({ob['two_client_p99_ms']:.3f}; the first run "
        f"{ob1['two_client_p99_ms']:.3f})",
        f"({ob['loaded_p99_ms']:.3f} at {ob['loaded_qps']:.3f}; the first run "
        f"{ob1['loaded_p99_ms']:.3f} at {ob1['loaded_qps']:.3f})",
    ]


def test_the_second_runs_prose_numbers_follow_from_its_values():
    o = json.loads((RESULTS / "marco_v2_ranges2_outcome.json").read_text())
    first = json.loads((RESULTS / "marco_v2_ranges_outcome.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in marco_v2_ranges.PROSE)
    for frag in outcome2_fragments(o, first):
        assert frag in prose, frag
    run = json.loads((RESULTS / "marco_v2_ranges2.json").read_text())
    worst = max(
        abs(p["process_cpu_ms_per_query"] / p["cpu_ms_per_query"] - 1)
        for kind in ("one_thread", "threads_2", "all_cores")
        for arm in run["arms"]["order"]
        for p in run["arms"][kind][arm]["passes"]
    )
    assert worst < 0.003 and "within 0.3%" in prose
    assert run["machine"]["cpu"].startswith("AMD EPYC 7763") and "AMD EPYC 7763" in prose
    assert o["held"] == 9
    assert o["missed"] == ["loaded_p99_flat", "loaded_qps_kept", "cpu_bounded"]
    # the expected band the basis gave for the one-client p99
    pred = json.loads((RESULTS / "marco_v2_ranges2_prediction.json").read_text())
    assert "0.55 to 0.70" in " ".join(pred["basis"]) and "0.55 to 0.70" in prose
    assert 0.55 <= o["ranges_over_base"]["one_client_p99_ms"] <= 0.70
    # the slowed-query count is a defined measure (over 20 ms, more than 1.2
    # times), not "no query got slower": hundreds of short queries did
    readme = (RESULTS.parent / "README.md").read_text()
    for text in (readme, prose):
        assert "No query got slower" not in text and "slowed queries are gone" not in text
    assert "no query that took over 20 ms under the base took more than 1.2 times that" in readme
    assert "did not measure" in readme and "without having measured it" in prose
    # the CPU ratio compares runs on two CPUs, so the README must not credit the fix alone
    assert "not the fix's effect alone" in readme


@pytest.mark.parametrize("name", ["ranges", "ranges2"])
def test_scoring_each_committed_run_reproduces_its_committed_outcome(name: str) -> None:
    committed = json.loads((RESULTS / f"marco_v2_{name}_outcome.json").read_text())
    computed = ranges_outcome(*marco_v2_ranges.load_run(name))
    kept = {k: v for k, v in committed.items() if k not in marco_v2_ranges.PROSE}
    # through JSON, as main writes it, so tuples and floats compare as written
    assert json.loads(json.dumps(computed)) == kept
