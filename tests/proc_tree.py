"""The processes a test started, read from ``ps`` (macOS and Linux), so the
test can require them gone after a teardown and, if they are not, stop
exactly those: each is kept as (pid, start time), so a reused pid is never
mistaken for one of them, and nothing is matched by name."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time

Proc = tuple[int, str]  # pid, start time as ps writes it


def table() -> dict[int, tuple[int, int, str, str, str]]:
    """pid -> (ppid, pgid, state, start time, command) for every process."""
    out = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,pgid=,stat=,lstart=,command="],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout
    rows = {}
    for line in out.splitlines():
        f = line.split(None, 9)  # the start time is five words
        if len(f) == 10:
            rows[int(f[0])] = (int(f[1]), int(f[2]), f[3], " ".join(f[4:9]), f[9])
    return rows


def descendants(root: int, rows: dict | None = None) -> set[Proc]:
    """Every process under ``root`` now, by parent links."""
    rows = rows if rows is not None else table()
    found, changed = {root}, True
    while changed:
        changed = False
        for pid, (ppid, *_rest) in rows.items():
            if ppid in found and pid not in found:
                found.add(pid)
                changed = True
    found.discard(root)
    return {(p, rows[p][3]) for p in found}


def alive(procs: set[Proc], rows: dict | None = None) -> set[Proc]:
    """Those of ``procs`` still running (a zombie has exited)."""
    rows = rows if rows is not None else table()
    return {(p, s) for p, s in procs if p in rows and rows[p][3] == s and "Z" not in rows[p][2]}


def wait_gone(procs: set[Proc], within_s: float) -> set[Proc]:
    """Wait up to ``within_s`` for ``procs`` to exit; those still running."""
    deadline = time.monotonic() + within_s
    while (left := alive(procs)) and time.monotonic() < deadline:
        time.sleep(0.05)
    return left


def kill(procs: set[Proc]) -> None:
    """SIGKILL those of ``procs`` still running, and the process groups they
    lead (a role's group holds its se-shard and build workers)."""
    rows = table()
    for pid, _s in alive(procs, rows):
        if rows[pid][1] == pid:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


class Recorder:
    """Samples the processes under ``root`` every ``every_s`` seconds on a
    thread, keeping every one seen that was not there at the start (a child
    in a new session is caught while its parent is still known)."""

    def __init__(self, root: int, every_s: float = 0.2) -> None:
        self.root, self.every_s = root, every_s
        rows = table()
        self.root_start = rows[root][3]  # sampling ends when this process is gone
        self.before = descendants(root, rows)
        self.seen: set[Proc] = set()
        self.commands: dict[Proc, str] = {}  # for the failure message
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                rows = table()
                root = rows.get(self.root)
                if root is None or root[3] != self.root_start:
                    return  # the root was reaped: a new process may reuse its pid
                new = descendants(self.root, rows) - self.before
                for p, s in new - self.seen:
                    self.commands[(p, s)] = rows[p][4][:160]
                self.seen |= new
            self._stop.wait(self.every_s)

    def describe(self, procs: set[Proc]) -> list[str]:
        return [f"{p} {self.commands.get((p, s), '?')}" for p, s in sorted(procs)]

    def stop(self) -> set[Proc]:
        self._stop.set()
        self._thread.join(30)
        return self.seen
