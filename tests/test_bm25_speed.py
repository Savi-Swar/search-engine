import random

from search_engine import InvertedIndex
from search_engine.bench import bm25_speed as bs


def _index(n: int = 800, seed: int = 1) -> tuple[InvertedIndex, list[str]]:
    rng = random.Random(seed)
    ix = InvertedIndex()
    for d in range(n):
        words = [f"w{int(rng.random() ** 3 * 150)}x" for _ in range(3 + rng.randrange(30))]
        ix.add(f"d{d}", " ".join(words))
    ix.build()
    qs = [
        " ".join(f"w{rng.randrange(50)}x" for _ in range(1 + rng.randrange(8))) for _ in range(40)
    ]
    return ix, qs


def test_evaluators_are_exact_and_flags_select_them() -> None:
    ix, qs = _index()
    assert bs.check_exact(ix, qs, [1, 10, 100]) == 0
    bs.set_evaluator(ix, "block_max")
    assert ix.block_max and not ix.maxscore
    bs.set_evaluator(ix, "exhaustive")
    assert not ix.block_max and not ix.maxscore


def test_timing_helpers_and_summary() -> None:
    ix, qs = _index()
    gate = bs.cooldown(max_busy=1e9, max_wait_s=0, busy_cores=lambda: 3.0)
    assert gate["quiet_gate_met"] and gate["waited_s"] >= 0
    assert gate["cpu_busy_at_start"] == 3.0 and "load1_at_start" in gate
    # Busy cores above the gate fail it, whatever the load average says; an
    # unmeasured machine fails it too.
    assert not bs.cooldown(max_busy=1.5, max_wait_s=0, busy_cores=lambda: 2.0)["quiet_gate_met"]
    assert not bs.cooldown(max_busy=1e9, max_wait_s=0, busy_cores=lambda: None)["quiet_gate_met"]
    rounds = []
    for _ in range(3):
        rounds.append({"one_thread": bs.one_thread(ix, qs, 10), "batch_qps": bs.batch(ix, qs, 10)})
    s = bs.summarize(rounds)
    assert s["one_thread_qps"]["min"] <= s["one_thread_qps"]["median"] <= s["one_thread_qps"]["max"]
    assert 0 < s["p50_ms"] <= s["p99_ms"]
    assert len(bs.top_processes()) <= 10


def test_step_clean_needs_load_gate_and_no_busy_foreign_process() -> None:
    from search_engine.bench.util import foreign_busy, step_clean

    own = "128.0  61376 /Users/x/Projects/se/.venv/bin/python"
    chrome = "91.8 400000 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome Helper"
    calm = "12.0 10000 /System/Library/WindowServer"
    assert foreign_busy([own, calm]) == []
    assert foreign_busy([own, chrome, calm]) == [chrome]
    step = {
        "quiet_gate_met": True,
        "top_processes_before": [own, calm],
        "top_processes_after": [calm],
    }
    assert step_clean(step)
    assert not step_clean({**step, "top_processes_after": [chrome]})
    assert not step_clean({**step, "quiet_gate_met": False})


def test_cooldown_waits_for_cores_and_flags_an_unmeasured_machine_at_once(monkeypatch) -> None:
    monkeypatch.setattr(bs, "top_processes", lambda: [])
    slept = []
    monkeypatch.setattr(bs.time, "sleep", slept.append)
    seen = iter([3.0, 2.0, 1.0])
    gate = bs.cooldown(max_busy=1.5, max_wait_s=60, busy_cores=lambda: next(seen))
    assert gate["quiet_gate_met"] and gate["cpu_busy_at_start"] == 1.0 and len(slept) == 2
    slept.clear()
    gate = bs.cooldown(max_busy=1.5, max_wait_s=60, busy_cores=lambda: None)
    assert not gate["quiet_gate_met"] and slept == []
