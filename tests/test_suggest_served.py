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
