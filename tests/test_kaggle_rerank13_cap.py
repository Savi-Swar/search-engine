"""The rerank13 kernel's session cap kills a real process tree and starts nothing after."""

from __future__ import annotations

import os
import subprocess
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "kaggle_rerank13.py"


def kernel(tmp_path: Path, cap_s: int = 0) -> types.ModuleType:
    text = SCRIPT.read_text()
    for name, value in {
        "__SHA__": "0" * 40,
        "__V2_PHASE__": "train",
        "__EVAL__": "scifact",
        "__STEPS__": "10",
        "__RESULT__": "t",
        "__CAP_S__": str(cap_s),
        "__SLICES__": "",
    }.items():
        text = text.replace(name, value)
    mod = types.ModuleType("kaggle_rerank13_under_test")
    exec(compile(text, str(SCRIPT), "exec"), mod.__dict__)
    mod.REPO = str(tmp_path)
    return mod


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); ps says whether it is one
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


def test_the_cap_kills_every_running_command_and_its_children(tmp_path):
    k = kernel(tmp_path, cap_s=1)
    pids = tmp_path / "pids"
    # a shell that starts a grandchild, as `uv run ... | tee` does
    cmd = f"sleep 60 & echo $! >> {pids}; sleep 60 & echo $! >> {pids}; wait"
    threading.Thread(target=k.cap_watch, args=(time.time() + 1.0,), daemon=True).start()
    t0 = time.time()
    procs = [k.start(cmd), k.start(cmd)]
    codes = [k.finish(p) for p in procs]
    assert time.time() - t0 < 10
    assert codes == [137, 137]
    assert k.RUNNING == []
    time.sleep(0.3)
    found = [int(x) for x in pids.read_text().split()]
    assert len(found) == 4
    assert not any(alive(p) for p in found)
    # after the cap nothing more starts
    t1 = time.time()
    assert k.sh(f"echo started > {tmp_path / 'late'}", check=False) == 124
    assert not (tmp_path / "late").exists()
    assert time.time() - t1 < 1


def test_without_a_cap_commands_run_to_their_end(tmp_path):
    k = kernel(tmp_path, cap_s=0)
    assert k.CAP_S == 0
    assert k.sh("exit 3", check=False) == 3
    assert k.sh(f"echo ok > {tmp_path / 'f'}") == 0
    assert (tmp_path / "f").read_text() == "ok\n"


def test_scored_phases_refuse_a_push_without_a_cap():
    wrapper = (ROOT / "scripts" / "kaggle-answer-eval.sh").read_text()
    assert "PHASE=$PHASE needs SESSION=A, B or C" in wrapper
    assert "python -m search_engine.bench.rerank13_score session" in wrapper
    assert "$SHA:results/rerank13_prediction.json" in wrapper
    assert "$SHA:results/rerank13_prediction_addendum.json" in wrapper
    assert '-e "s/__CAP_S__/${CAP_S:-0}/"' in wrapper
