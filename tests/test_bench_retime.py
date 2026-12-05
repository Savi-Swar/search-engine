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
    # the limit of a capture without pids: another repo's venv Python is hidden too
    other = "95.0  50000 /Users/me/Projects/storage-engine/.venv/bin/python"
    assert foreign_busy([other]) == []


def test_with_pids_only_the_benchmark_and_its_children_are_exempt() -> None:
    from search_engine.bench.util import foreign_busy, step_clean

    own = "4242     1 768.6  63632 .venv/bin/python"
    child = "4300  4242  60.0   2000 /bin/ps"
    other = "5151  3000  95.0  50000 /Users/me/Projects/storage-engine/.venv/bin/python"
    same_path = "6161  3000  80.0  50000 .venv/bin/python"  # another session's, same command
    calm = "  77     1  12.0  10000 /System/Library/WindowServer"
    caps = [own, child, other, same_path, calm]
    assert foreign_busy(caps, own_pid=4242) == [other, same_path]
    step = {"quiet_gate_met": True, "bench_pid": 4242, "top_processes_before": [own, child, calm]}
    assert step_clean(step)
    assert not step_clean({**step, "top_processes_after": [same_path]})


def test_live_capture_has_pids_and_exempts_this_process() -> None:
    import os

    from search_engine.bench import bm25_speed as bs
    from search_engine.bench.util import foreign_busy

    caps = bs.top_processes()
    assert caps and all(line.split()[0].isdigit() and line.split()[1].isdigit() for line in caps)
    me = f"{os.getpid()} 1 999.0 1 python"
    assert foreign_busy([me], own_pid=os.getpid()) == []
