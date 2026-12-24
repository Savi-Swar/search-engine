"""No process a shard_hosts run started outlives its teardown by more than
2 s: when the hub ends normally (tests/test_shard_hosts.py's end-to-end
test), when it is stopped by SIGTERM, and when it dies outright (a local
shard role then stops its own process group)."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from proc_tree import Recorder, alive, kill, table, wait_gone
from test_marco_v2_scale import FILES, PER_FILE, make_tar, write_queries
from test_shard_hosts import _built, _quiet_base

from search_engine.bench import shard_hosts

SURVIVAL_S = 2.0

# A hub that starts one child and stops it in a finally, as run_hub does.
TERM_HUB = r"""
import subprocess, sys, time
from search_engine.bench.shard_hosts import term_runs_cleanup
with term_runs_cleanup():
    c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    try:
        print(c.pid, flush=True)
        time.sleep(300)
    finally:
        c.terminate()
        c.wait(10)
"""


def test_sigterm_runs_the_cleanup_that_stops_the_children() -> None:
    hub = subprocess.Popen([sys.executable, "-c", TERM_HUB], stdout=subprocess.PIPE, text=True)
    procs: set = set()
    try:
        child = int(hub.stdout.readline())
        procs = {(child, table()[child][3])}
        hub.send_signal(signal.SIGTERM)
        assert hub.wait(30) == 128 + signal.SIGTERM
        assert not wait_gone(procs, SURVIVAL_S)
    finally:
        kill(procs)
        hub.kill()
        hub.wait(10)


# A hub whose cleanup takes a while, reports a child it starts during the
# cleanup, and then stops the first child.
SLOW_CLEANUP_HUB = r"""
import subprocess, sys, time
from search_engine.bench.shard_hosts import term_runs_cleanup
with term_runs_cleanup():
    c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    try:
        print(c.pid, flush=True)
        time.sleep(300)
    finally:
        print("cleanup", flush=True)
        code = "import signal; print(signal.getsignal(signal.SIGTERM) == signal.SIG_DFL)"
        print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout,
              end="", flush=True)
        time.sleep(1.0)  # a cleanup that takes a while (Procs.__exit__, /stop, reap)
        c.terminate()
        c.wait(10)
"""


def test_a_second_sigterm_does_not_cut_the_cleanup_short() -> None:
    hub = subprocess.Popen(
        [sys.executable, "-c", SLOW_CLEANUP_HUB], stdout=subprocess.PIPE, text=True
    )
    procs: set = set()
    try:
        child = int(hub.stdout.readline())
        procs = {(child, table()[child][3])}
        hub.send_signal(signal.SIGTERM)
        assert hub.stdout.readline().strip() == "cleanup"
        # a child started during the cleanup gets the default SIGTERM, not an ignored one
        assert hub.stdout.readline().strip() == "True"
        hub.send_signal(signal.SIGTERM)  # during the cleanup's 1 s
        assert hub.wait(30) == 128 + signal.SIGTERM
        assert not wait_gone(procs, SURVIVAL_S)
    finally:
        kill(procs)
        hub.kill()
        hub.wait(10)


def test_alive_tells_a_reused_pid_by_its_start_time() -> None:
    me = os.getpid()
    assert alive({(me, table()[me][3])}) == {(me, table()[me][3])}
    assert alive({(me, "Thu Jan  1 00:00:00 1970")}) == set()


def test_recorder_stops_when_its_root_pid_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recorder.seen is what a failed test kills: once the root is reaped and
    its pid reused, nothing under the new process may be recorded."""
    import proc_tree

    root, child = 4_000_001, 4_000_002

    def rows(root_start: str) -> dict:
        return {
            root: (1, root, "S", root_start, "root"),
            child: (root, child, "S", "Wed Dec 23 21:00:01 2026", "child"),
        }

    # control: the same root keeps being sampled and its child is recorded
    calls = iter([{root: (1, root, "S", "T0", "root")}])
    monkeypatch.setattr(proc_tree, "table", lambda: next(calls, rows("T0")))
    rec = proc_tree.Recorder(root, every_s=0.01)
    deadline = time.monotonic() + 5
    while not rec.seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert rec.stop() == {(child, "Wed Dec 23 21:00:01 2026")}

    # the root's pid now belongs to a process started later
    calls = iter([{root: (1, root, "S", "T0", "root")}])
    monkeypatch.setattr(proc_tree, "table", lambda: next(calls, rows("T1")))
    rec = proc_tree.Recorder(root, every_s=0.01)
    rec._thread.join(5)
    assert not rec._thread.is_alive()
    assert rec.seen == set()


def test_term_runs_cleanup_restores_the_handler_and_leaves_other_threads_alone() -> None:
    before = signal.getsignal(signal.SIGTERM)
    with shard_hosts.term_runs_cleanup():
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before
    inside: list = []

    def other() -> None:
        with shard_hosts.term_runs_cleanup():
            inside.append(signal.getsignal(signal.SIGTERM))

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert inside == [before]


# A shard role as --local starts it: in its own session, watching its hub,
# with a member that ignores SIGTERM, so only the watchdog's KILL stops it.
ROLE = r"""
import subprocess, sys, time
from search_engine.bench.shard_hosts import exit_with_parent
exit_with_parent(int(sys.argv[1]), grace_s=0.3)
code = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print(1, flush=True); time.sleep(300)"
)
c = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
c.stdout.readline()
print(c.pid, flush=True)
time.sleep(300)
"""
HUB = r"""
import os, subprocess, sys, time
r = subprocess.Popen(
    [sys.executable, "-c", sys.argv[1], str(os.getpid())],
    start_new_session=True, stdout=subprocess.PIPE, text=True,
)
member = r.stdout.readline().strip()
print(r.pid, member, flush=True)
time.sleep(300)
"""


def test_a_local_role_stops_its_process_group_when_its_hub_dies() -> None:
    hub = subprocess.Popen([sys.executable, "-c", HUB, ROLE], stdout=subprocess.PIPE, text=True)
    procs: set = set()
    try:
        role, member = (int(x) for x in hub.stdout.readline().split())
        rows = table()
        procs = {(role, rows[role][3]), (member, rows[member][3])}
        assert rows[role][1] == role and rows[member][1] == role  # the role's own group
        assert alive(procs) == procs
        hub.kill()  # no cleanup runs in the hub at all
        hub.wait(10)
        assert not wait_gone(procs, SURVIVAL_S)
    finally:
        kill(procs)
        hub.kill()
        hub.wait(10)


def test_exit_with_parent_refuses_a_process_that_does_not_lead_its_group() -> None:
    if os.getpgrp() == os.getpid():
        pytest.skip("pytest leads its own process group here")
    with pytest.raises(RuntimeError, match="lead its own process group"):
        shard_hosts.exit_with_parent(os.getppid())


def test_local_roles_are_told_their_hub_and_a_role_watches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cmds: list[list[str]] = []
    monkeypatch.setattr(shard_hosts.subprocess, "Popen", lambda cmd, **kw: cmds.append(cmd))
    args = shard_hosts.parser().parse_args(["hub", "--local", "--shards", "2"])
    shard_hosts.start_local_shards(args)
    assert len(cmds) == 2
    for cmd in cmds:
        assert cmd[cmd.index("--parent-pid") + 1] == str(os.getpid())

    watched: list[int] = []

    class Watched(Exception):
        pass

    def watch(pid: int) -> None:
        watched.append(pid)
        raise Watched

    monkeypatch.setattr(shard_hosts, "exit_with_parent", watch)
    role = shard_hosts.parser().parse_args(["shard", "--index", "0", "--parent-pid", "4242"])
    with pytest.raises(Watched):
        shard_hosts.run_shard(role)
    assert watched == [4242]


# Run as the hub process: results under argv[1], then shard_hosts' own main.
HUB_MAIN = r"""
import sys
from pathlib import Path
from search_engine.bench import evaluator_ab, util, shard_hosts
util.RESULTS_DIR = evaluator_ab.RESULTS_DIR = Path(sys.argv[1])
sys.argv = ["shard_hosts", *sys.argv[2:]]
shard_hosts.main()
"""


@pytest.mark.skipif(not _built(), reason="se-shard, se-coordinator and se-loadgen not built")
def test_a_hub_stopped_by_sigterm_while_waiting_leaves_no_process_running(tmp_path: Path) -> None:
    """Shard 3's control port is held, so that role never gets ready and the
    hub is still waiting for its roles when SIGTERM comes: the three that
    serve must be stopped at once and nothing must outlive the hub."""
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    write_queries(tmp_path / "q")
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps({f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)}))
    res = tmp_path / "results"
    res.mkdir()
    base = _quiet_base(24)
    argv = [
        "hub", "--local", "--limit", str(FILES * PER_FILE), "--part-docs", "10",
        "--workers", "2", "--tar", str(tar), "--counts", str(counts),
        "--data-root", str(tmp_path / "data" / "hub"), "--queries-root", str(tmp_path / "q"),
        "--queries-dir", str(tmp_path / "q"), "--work-dir", str(tmp_path / "work" / "hub"),
        "--shard-threads", "1", "--remote-threads", "1", "--shard-port", str(base),
        "--control-port", str(base + 10), "--echo-port", str(base + 20),
        "--remote-wait-s", "120", "--warm-threads", "2", "--pings", "20",
        "--save-every", "2", "--clients", "2", "--rounds", "1", "--seconds", "0.5",
        "--warmup", "0.1", "--out", "shard_hosts_term",
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in ("OUT", "SE_KEEP_DIR")}
    blocker = socket.create_server(("127.0.0.1", base + 10 + 3))  # shard3's control port
    hub = subprocess.Popen([sys.executable, "-c", HUB_MAIN, str(res), *argv], env=env)
    rec = Recorder(hub.pid)
    procs: set = set()
    try:
        roles = [res / f"shard_hosts_term_shard{j}.json" for j in range(3)]
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline and hub.poll() is None:
            phases = [json.loads(p.read_text())["phase"] if p.exists() else None for p in roles]
            if all(ph == "serving" for ph in phases):
                break
            time.sleep(0.2)
        assert hub.poll() is None, "the hub ended before its roles served"
        time.sleep(1.0)  # two samples after the last se-shard started
        procs = set(rec.seen)
        # the hub's five se-shards, three serving roles and their se-shards at least
        assert len(alive(procs)) >= 11, rec.describe(procs)
        hub.send_signal(signal.SIGTERM)
        t_term = time.monotonic()
        assert hub.wait(120) == 128 + signal.SIGTERM
        # stopped, not waited out: a role that took /stop exits in about a second
        assert time.monotonic() - t_term < 30
        procs = rec.stop()
        left = wait_gone(procs, SURVIVAL_S)
        assert not left, f"still running {SURVIVAL_S} s after the hub's exit: {rec.describe(left)}"
        # the three ready roles were stopped by the hub (/stop), not only reaped:
        # remote roles have no reaper and no watchdog, only the stop
        for j in range(3):
            rec_j = json.loads(roles[j].read_text())
            assert rec_j["phase"] == "done" and rec_j["stopped_by_hub"] is True, j
        assert (res / "shard_hosts_term.json").exists()
    finally:
        kill(rec.stop() | procs)
        hub.kill()
        hub.wait(10)
        blocker.close()
