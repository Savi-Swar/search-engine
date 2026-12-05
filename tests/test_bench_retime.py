import pytest

from search_engine.bench.bm25_speed import retime
from search_engine.bench.util import power_source

BATT = (
    "Now drawing from 'Battery Power'\n"
    " -InternalBattery-0 (id=23724131)\t65%; discharging; 6:27 remaining present: true\n"
)


def test_power_source_from_pmset() -> None:
    assert power_source(BATT) == {
        "power_source": "Battery Power",
        "battery_pct": 65,
        "battery_state": "discharging",
    }
    assert power_source("Now drawing from 'AC Power'\n") == {"power_source": "AC Power"}


def _run(names: list[str], tag: str, rounds: int = 3) -> dict:
    return {
        "machine": {"tag": tag},
        "params": {"k1": 0.9},
        "rounds": rounds,
        "query_sample_seed": 0,
        "datasets": [{"dataset": n, "mismatches": 0, "tag": tag} for n in names],
        "mismatches": 0,
    }


def test_retime_replaces_only_rerun_datasets_in_order() -> None:
    old = _run(["scifact", "quora", "nq"], "first")
    out = retime(old, _run(["nq", "quora"], "second"))
    assert [(r["dataset"], r["tag"]) for r in out["datasets"]] == [
        ("scifact", "first"),
        ("quora", "second"),
        ("nq", "second"),
    ]
    assert out["machine"] == {"tag": "first"} and out["retimed"] == ["nq", "quora"]
    assert [(r["dataset"], r["tag"]) for r in out["superseded"]] == [
        ("quora", "first"),
        ("nq", "first"),
    ]
    again = retime(out, _run(["scifact"], "third"))
    assert again["retimed"] == ["nq", "quora", "scifact"]


def test_retime_refuses_different_parameters() -> None:
    with pytest.raises(SystemExit):
        retime(_run(["nq"], "first"), _run(["nq"], "second", rounds=5))


def test_own_interpreter_is_not_foreign_however_it_was_started() -> None:
    from search_engine.bench.util import foreign_busy

    caps = [
        "768.6  63632 .venv/bin/python",
        "273.2 365744 /Users/me/Projects/search-engine/.venv/bin/python",
        "60.6 679136 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "90.0  10000 /opt/homebrew/bin/python3",
    ]
    assert foreign_busy(caps) == [caps[2], caps[3]]
