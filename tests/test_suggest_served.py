"""The /suggest served benchmark: its strings, its claims and a small run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from search_engine import Autocomplete
from search_engine.bench import loadgen
from search_engine.bench import suggest_served as s

ROOT = Path(__file__).resolve().parents[1]


def j(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def test_typed_strings_are_every_prefix_from_two_characters() -> None:
    got = s.typed(["Deep nets", "Go"], 10, 5, seed=3)
    assert sorted(got) == sorted(["De", "Dee", "Deep", "Deep ", "Go"])
    assert all(p.strip() for p in s.typed(["  a b"], 1, 4, seed=1))


def test_the_prediction_holds_the_scorers_claims() -> None:
    pred = j("suggest_served_prediction")
    assert [(c["name"], c["value"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in s.CLAIMS
    ]
    assert pred["decisive"] == s.DECISIVE
    assert "--clients 1 4 --rates 500 1000 2000 --seconds 30" in pred["run"]["command"]
    assert pred["claims"][0]["bound"] == s.DEMO_TABLE_SHA256


def test_the_basis_numbers_come_from_the_explorations() -> None:
    b = j("suggest_served_prediction")["basis"]
    e1, e2 = j("suggest_served_explore"), j("suggest_served_explore2")

    def p99s(r: dict, name: str, c: int) -> list[float]:
        return [round(x["external_latency_ms"]["p99"], 3) for x in s.closed_rows(r, name, c)]

    assert b["exploration_1"]["typed_1_p99_ms"] == p99s(e1, "typed", 1)
    assert b["exploration_1"]["typed_4_p99_ms"] == p99s(e1, "typed", 4)
    assert b["exploration_1"]["typed_4_qps"] == [
        round(x["qps"]) for x in s.closed_rows(e1, "typed", 4)
    ]
    assert b["exploration_1"]["lookup_1_p99_ms"] == round(
        max(x["server_took_ms"]["p99"] for x in s.closed_rows(e1, "typed", 1)), 3
    )
    for rate in (1000, 2000, 2800):
        assert b["exploration_2"][f"open_{rate}_p99_ms"] == [
            round(x["latency_ms"]["p99"], 3) for x in s.open_rows(e2, rate)
        ]
    o = s.score(e2)
    assert f"{o['held']} of {o['of']}" == b["exploration_2"]["scored_against_these_claims"]
    for e in (e1, e2):
        assert e["table"]["sha256"] == s.DEMO_TABLE_SHA256


def test_each_decisive_claim_can_fail() -> None:
    base = j("suggest_served_explore2")
    assert s.score(base)["row_met"]

    def broken(edit) -> dict:
        r = copy.deepcopy(base)
        edit(r)
        return s.score(r)

    cases = {
        "table_is_the_demos": lambda r: r["table"].update(sha256="0" * 64),
        "no_wrong_answers": lambda r: r["warm"]["worst"].update(wrong=1),
        "target_one_client": lambda r: s.closed_rows(r, "typed", 1)[-1][
            "external_latency_ms"
        ].update(p99=10.0),
        "target_at_1000_per_s": lambda r: s.open_rows(r, 1000)[0]["latency_ms"].update(p99=10.0),
    }
    for name, edit in cases.items():
        o = broken(edit)
        assert not o["claims"][name]["held"], name
        assert not o["row_met"], name
    o = broken(lambda r: r["open_rows"][0]["failed"].update(timeout=1))
    assert not o["claims"]["no_failed_requests"]["held"]


def _built() -> bool:
    try:
        return loadgen.binary().is_file()
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _built(), reason="se-loadgen not built")
def test_a_small_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    titles = [f"{w} study of {x}" for w in ("A", "The", "On") for x in ("graphs", "nets", "search")]
    data = tmp_path / "demo"
    data.mkdir()
    (data / "docs.jsonl").write_text(
        "".join(
            json.dumps({"_id": str(i), "title": t, "text": ""}) + "\n" for i, t in enumerate(titles)
        )
    )
    ac = Autocomplete(precomputed_k=10)
    for t in titles:
        ac.add(t, 1)
    ac.build()
    ac.save(str(data / "autocomplete.bin"))
    out = tmp_path / "results"
    monkeypatch.setattr(s, "RESULTS_DIR", out)
    monkeypatch.setattr("search_engine.bench.util.RESULTS_DIR", out)
    argv = "--titles 5 --clients 1 --rates 50 --seconds 1 --warmup 0.2 --rounds 1"
    argv += " --candidates 3 --out t"
    monkeypatch.setattr("sys.argv", ["suggest_served", "--dir", str(data), *argv.split()])
    s.main()
    r = json.loads((out / "t.json").read_text())
    assert r["warm"]["typed"]["wrong"] == 0
    assert [x["set"] for x in r["rows"]] == ["typed", "worst", "typed", "worst"]
    assert len(r["open_rows"]) == 2
    assert s.values(r)["failed_requests"] == 0
    assert (out / "t_raw.json.gz").is_file()
    monkeypatch.setattr("sys.argv", ["suggest_served", "outcome", "t"])
    s.main()
    o = json.loads((out / "t_outcome.json").read_text())
    assert o["of"] == len(s.CLAIMS)
    assert not o["claims"]["table_is_the_demos"]["held"]  # a made-up table
    assert o["claims"]["target_at_1000_per_s"] == {
        "value": None,
        "op": "<",
        "bound": 10.0,
        "held": False,
    }  # no 1,000 q/s row in this run


def test_the_outcome_is_the_scored_runs_score() -> None:
    o, r = j("suggest_served_outcome"), j("suggest_served")
    assert {k: o[k] for k in ("claims", "held", "of", "decisive", "row_met")} == s.score(r)
    assert o["row_met"] and (o["held"], o["of"]) == (10, 12)
    assert o["run"]["cpu"] == r["machine"]["cpu"] and o["run"]["generated_at"] == r["generated_at"]


def outcome_fragments() -> list[str]:
    """Every number in the outcome's prose, rebuilt from the run files."""
    r, e1, e2 = j("suggest_served"), j("suggest_served_explore"), j("suggest_served_explore2")
    v = s.values(r)
    explored = [x["qps"] for e in (e1, e2) for x in s.closed_rows(e, "typed", 4)]
    lag = [x["send_lag_ms"]["p50"] for x in r["open_rows"]]
    o = s.score(r)
    return [
        f"one client's p99 was {v['typed_1_p99_ms']:.2f} ms against the 10 ms target",
        f"at 1,000 q/s offered the p99 was {v['open_1000_p99_ms']:.2f} ms",
        f"{o['held']} of {o['of']} claims held",
        f"served {v['typed_4_qps']:,.0f} q/s at 4 clients, against the 2,500 claimed",
        f"({min(explored):,.0f} to {max(explored):,.0f} in the explorations",
        f"its p99 was {v['open_2000_p99_ms']:.1f} ms against the 20 ms claimed",
        f"took {v['lookup_1_p99_ms']:.3f} ms at p99 inside the server",
        f"p50 {min(lag):.2f} to {max(lag):.2f} ms in these rows",
        "AMD EPYC 7763 one uvicorn worker",
        f"explorations on a {short_cpu(e1)} and an {short_cpu(e2)})",
    ]


def short_cpu(r: dict) -> str:
    """The CPU as the prose names it: 'Intel(R) Xeon(R) 6973P-C' is 'Xeon 6973P-C',
    'AMD EPYC 9V45 96-Core Processor' is 'EPYC 9V45'."""
    words = r["machine"]["cpu"].replace("(R)", "").split()
    words = [w for w in words if w not in ("Intel", "AMD", "Processor") and not w.endswith("-Core")]
    return " ".join(words)


def test_the_readme_quotes_the_runs_largest_range_openings() -> None:
    r = j("suggest_served")
    quoted = ", ".join(f'"{r["worst"][n]["prefix"]}"' for n in sorted(r["worst"], key=int))
    readme = (ROOT / "README.md").read_text()
    assert f"plus the openings with the largest ranges ({quoted})" in readme
    for e in (j("suggest_served_explore"), j("suggest_served_explore2")):
        assert e["worst"] == r["worst"]


def test_the_outcome_prose_follows_from_the_runs() -> None:
    o = j("suggest_served_outcome")
    text = o["reading"] + " ".join(o["disclosures"])
    missing = [f for f in outcome_fragments() if f not in text]
    assert not missing, missing
    assert j("suggest_served")["machine"]["cpu"].startswith("AMD EPYC 7763")


def test_the_scored_run_is_the_frozen_commits_first_real_run() -> None:
    o = j("suggest_served_outcome")
    assert o["run"]["offload_run"] == 51149132296
    assert o["run"]["commit"] == "7e03de4f9caface9326ee76f2ce234890192d7fd"
    assert "51149046603" in o["disclosures"][0] and "0 s" in o["disclosures"][0]
