"""Harness robustness: results written atomically, se-shard's stderr kept,
process groups reaped on macOS, and the machine probe asking each platform
only its own source. Each test fails on the code before its fix."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from search_engine.bench import shard_hosts, util

# A child that sets a 4 KiB file-size limit and then writes more than that:
# the write fails part way through (EFBIG; Python ignores SIGXFSZ), which is a
# crash in the middle of writing the file.
CRASH_CHILD = """
import resource, sys
from pathlib import Path
from search_engine.bench import util
util.RESULTS_DIR = Path(sys.argv[1])
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
{call}
"""


def crash_mid_write(results: Path, call: str) -> subprocess.CompletedProcess:
    code = CRASH_CHILD.format(call=call)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("SE_KEEP_DIR", None)
    env.pop("OUT", None)
    return subprocess.run(
        [sys.executable, "-B", "-c", code, str(results)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_a_crash_mid_save_leaves_the_old_results_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path)
    old = util.save("run", {"phase": "block 1 done", "rows": [1, 2, 3]}).read_bytes()
    r = crash_mid_write(tmp_path, 'util.save("run", {"rows": ["x" * 100] * 2000})')
    assert r.returncode != 0 and "File too large" in r.stderr, r.stderr[-500:]
    assert (tmp_path / "run.json").read_bytes() == old
    assert json.loads(old)["phase"] == "block 1 done"
    # the half-written temporary file was removed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.json"]


def test_a_crash_mid_raw_write_leaves_the_old_raw_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from search_engine.bench import ltr_served

    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    monkeypatch.delenv("OUT", raising=False)
    ltr_served.persist("lt", {"phase": "a"}, {"q1": [1, 0]})
    old_json = (tmp_path / "lt.json").read_bytes()
    old_raw = (tmp_path / "lt_raw.json.gz").read_bytes()
    # random hex, so the gzipped raw file stays far above the 4 KiB limit
    call = (
        "import os\n"
        "from search_engine.bench import ltr_served\n"
        "raw = {os.urandom(8).hex(): [os.urandom(16).hex()] for _ in range(2000)}\n"
        'ltr_served.persist("lt", {"phase": "b"}, raw)'
    )
    r = crash_mid_write(tmp_path, call)
    assert r.returncode != 0 and "File too large" in r.stderr, r.stderr[-500:]
    assert (tmp_path / "lt_raw.json.gz").read_bytes() == old_raw
    # the small JSON was written whole before the raw write failed
    assert json.loads((tmp_path / "lt.json").read_text())["phase"] == "b"
    assert old_json != (tmp_path / "lt.json").read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lt.json", "lt_raw.json.gz"]


def test_write_atomic_fsyncs_the_file_then_renames_then_fsyncs_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "f.json"
    target.write_bytes(b"old")
    calls: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    # os is patched process-wide; record only this test's thread (a background
    # thread left by another test can fsync or rename too, as in CI's rkv leg)
    me = threading.get_ident()

    def fsync(fd: int) -> None:
        if threading.get_ident() == me:
            calls.append("dir" if os.path.isdir(f"/dev/fd/{fd}") else "file")
        real_fsync(fd)

    def replace(a: str, b: Path) -> None:
        if threading.get_ident() == me:
            calls.append("replace")
        real_replace(a, b)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    util.write_atomic(target, b"new")
    assert target.read_bytes() == b"new"
    assert [c for c in calls if c == "replace"] == ["replace"]
    assert calls.index("file") < calls.index("replace") < len(calls) - 1
    assert calls[-1] in ("dir", "file")  # /dev/fd may not say; it is the last fsync
    assert len([c for c in calls if c != "replace"]) == 2

    def refuse(a: str, b: Path) -> None:
        if threading.get_ident() != me:
            return real_replace(a, b)
        raise OSError("rename refused")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="rename refused"):
        util.write_atomic(target, b"newer")
    assert target.read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.json"]


def test_write_atomic_makes_its_temporary_file_beside_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename is atomic only within one file system, so the temporary file
    must sit in the target's own directory, not the system temp directory."""
    target = tmp_path / "sub" / "f.json"
    target.parent.mkdir()
    renames: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def replace(a: str, b: Path) -> None:
        renames.append((Path(a), Path(b)))
        real_replace(a, b)

    monkeypatch.setattr(os, "replace", replace)
    util.write_atomic(target, b"x")
    # only this target's rename: os.replace is patched process-wide, and a
    # background thread from another test (CI's rkv leg) can rename too
    (src,) = [a for a, b in renames if b == target]
    assert src.parent == target.parent and src.name.startswith(".f.json.")


def test_write_atomic_keeps_the_mode_and_writes_through_a_symlink(tmp_path: Path) -> None:
    new = util.write_atomic(tmp_path / "new.json", b"1")
    assert new.stat().st_mode & 0o777 == 0o644  # not mkstemp's 0600
    old = tmp_path / "old.json"
    old.write_bytes(b"0")
    old.chmod(0o640)
    util.write_atomic(old, b"1")
    assert old.stat().st_mode & 0o777 == 0o640 and old.read_bytes() == b"1"
    real = tmp_path / "real.json"
    real.write_bytes(b"0")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    util.write_atomic(link, b"2")
    assert link.is_symlink() and real.read_bytes() == b"2"


def test_write_atomic_accepts_a_file_system_that_refuses_a_directory_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    real_fsync = os.fsync
    calls = {"n": 0}
    me = threading.get_ident()  # count only this thread's fsyncs

    def fsync(fd: int) -> None:
        if threading.get_ident() != me:
            return real_fsync(fd)
        calls["n"] += 1
        if calls["n"] == 2:  # the directory's
            raise OSError(errno.EINVAL, "Invalid argument")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    util.write_atomic(tmp_path / "f.json", b"x")
    assert (tmp_path / "f.json").read_bytes() == b"x" and calls["n"] == 2
    calls["n"] = 0

    def eio(fd: int) -> None:
        if threading.get_ident() != me:
            return real_fsync(fd)
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(5, "Input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", eio)
    with pytest.raises(OSError, match="Input/output"):
        util.write_atomic(tmp_path / "g.json", b"x")


def recorded_writes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Every path util.write_atomic writes, while it still writes them."""
    paths: list[Path] = []
    real = util.write_atomic

    def record(path: Path, data: bytes) -> Path:
        paths.append(Path(path))
        return real(path, data)

    monkeypatch.setattr(util, "write_atomic", record)
    return paths


def test_every_file_ltr_served_writes_goes_through_write_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run, its raw file and both SE_KEEP_DIR copies (persist), and the
    merge and its raw file (merge)."""
    from search_engine.bench import ltr_served

    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path)
    keep = tmp_path / "keep"
    monkeypatch.setenv("SE_KEEP_DIR", str(keep))
    paths = recorded_writes(monkeypatch)
    ltr_served.persist("lt", {"phase": "done"}, {"q1": [1, 0]})
    assert paths == [
        tmp_path / "lt.json",
        tmp_path / "lt_raw.json.gz",
        keep / "lt.json",
        keep / "lt_raw.json.gz",
    ]
    assert (keep / "lt_raw.json.gz").read_bytes() == (tmp_path / "lt_raw.json.gz").read_bytes()


def test_shard_hosts_save_json_writes_both_copies_through_write_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep = tmp_path / "keep"
    monkeypatch.setenv("SE_KEEP_DIR", str(keep))
    paths = recorded_writes(monkeypatch)
    shard_hosts.save_json(tmp_path / "res", "run_hub", {"phase": "warm"})
    assert paths == [tmp_path / "res" / "run_hub.json", keep / "run_hub.json"]
    assert json.loads((keep / "run_hub.json").read_text()) == {"phase": "warm"}
    assert sorted(p.name for p in (tmp_path / "res").iterdir()) == ["run_hub.json"]


def test_ltr_served_raw_bytes_carry_no_time_or_name() -> None:
    from search_engine.bench import ltr_served

    a = ltr_served.raw_bytes({"q": [1, 0]})
    time.sleep(1.1)
    assert ltr_served.raw_bytes({"q": [1, 0]}) == a


# -- se-shard's stderr -----------------------------------------------------------


def test_the_shard_process_stderr_goes_to_its_own_log(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "run_shard2_se-shard.log"
    say = "import sys; print('to stdout'); sys.stderr.write('index failed to load: {}\\n')"
    for n in (1, 2):
        p = shard_hosts.start_logged([sys.executable, "-c", say.format(n)], dict(os.environ), log)
        assert p.wait(30) == 0
    text = log.read_text()
    # appended, never truncated; stdout is not in the log
    assert text == "index failed to load: 1\nindex failed to load: 2\n"
    assert "index failed to load: 2" in shard_hosts.log_tail(log, 1)
    assert shard_hosts.log_tail(tmp_path / "missing.log").startswith("(no log:")


def test_a_shard_role_keeps_what_its_se_shard_said_before_it_died(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_shard with the build stubbed and a stand-in se-shard that writes
    to stderr and exits: what it wrote is in the role's log file, named in the
    results, where the harness used to send it to /dev/null."""
    fake = tmp_path / "se-shard"
    fake.write_text("#!/bin/sh\necho 'error: index file is truncated' >&2\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shard_hosts, "shard_binary", lambda: fake)
    monkeypatch.setattr(shard_hosts, "machine", dict)
    monkeypatch.setattr(shard_hosts, "cpu_facts", dict)
    saved: list[dict] = []
    monkeypatch.setattr(shard_hosts, "save_json", lambda d, n, o: saved.append(dict(o)))
    monkeypatch.setattr(shard_hosts, "members", lambda src: [])
    monkeypatch.setattr(shard_hosts.shard50m, "file_counts", lambda c: {})
    index = tmp_path / "shard0.idx"
    monkeypatch.setattr(shard_hosts, "build_range", lambda *a: (index, {"docs": 0}))
    monkeypatch.setattr(shard_hosts, "all_queries", lambda r, d: [])
    monkeypatch.setattr(shard_hosts, "calibrate", lambda *a: {})

    def never_healthy(url: str, timeout: float) -> float:
        time.sleep(1.0)  # the stand-in has written and exited by now
        raise RuntimeError(f"{url} never answered")

    monkeypatch.setattr(shard_hosts, "wait_healthy", never_healthy)
    args = argparse.Namespace(
        index=0, host="127.0.0.1", tar=tmp_path / "x.tar", results_dir=tmp_path / "res",
        out="sh", data_root=tmp_path / "data", queries_root=tmp_path, queries_dir=None,
        max_queries=0, k=10, remote_threads=1, shard_port=1, counts=None,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="never answered"):
        shard_hosts.run_shard(args)
    log = tmp_path / "res" / "sh_shard0_se-shard.log"
    assert log.read_text() == "error: index file is truncated\n"
    # the results were saved before the error went up, saying so
    assert saved[-1]["phase"] == "shard not healthy"
    assert saved[-1]["shard_log"] == log.name


# -- process groups on macOS -----------------------------------------------------


def wait_exited_unreaped(pid: int) -> None:
    """Wait for ``pid`` to exit without reaping it, so it stays a zombie."""
    if hasattr(os, "waitid"):
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
    else:  # pragma: no cover
        time.sleep(0.5)


def test_reap_group_handles_a_group_left_with_only_its_zombie_leader() -> None:
    """On macOS ``killpg`` answers EPERM, not ESRCH, when every process left
    in the group is a zombie: here the leader, exited and not yet waited for.
    reap_group used to raise PermissionError there."""
    p = subprocess.Popen(["true"], start_new_session=True)
    wait_exited_unreaped(p.pid)
    shard_hosts.reap_group(p)
    assert p.returncode == 0
    with pytest.raises(ProcessLookupError):
        os.killpg(p.pid, 0)


def pid_gone(pid: int, within: float = 10.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < within:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_group_members_lists_a_process_group() -> None:
    p = subprocess.Popen(
        ["sh", "-c", "sleep 60 & echo $!; wait"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert p.stdout is not None
    child = int(p.stdout.readline())
    try:
        assert sorted(shard_hosts.group_members(p.pid)) == sorted([p.pid, child])
        assert shard_hosts.group_members(2**22 + 12345) == []
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)


def test_reap_group_signals_each_member_when_killpg_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the group is still refused after the leader is reaped, the harness
    signals the group's members one by one, so its own children still die."""
    p = subprocess.Popen(
        ["sh", "-c", "sleep 60 & echo $!; wait"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert p.stdout is not None
    child = int(p.stdout.readline())
    refused: list[int] = []

    def killpg(pgid: int, sig: int) -> None:
        refused.append(sig)
        raise PermissionError(1, "Operation not permitted")

    real_sleep = time.sleep
    monkeypatch.setattr(shard_hosts.os, "killpg", killpg)
    monkeypatch.setattr(shard_hosts.time, "sleep", lambda s: real_sleep(min(s, 0.2)))
    try:
        shard_hosts.reap_group(p)
        assert p.returncode is not None
        assert pid_gone(child), "the backgrounded sleep survived"
        assert refused and refused[0] == signal.SIGTERM
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            p.kill()
        p.wait(10)


# -- the machine probe -----------------------------------------------------------


def probe(monkeypatch: pytest.MonkeyPatch, plat: str) -> tuple[dict, list[str]]:
    """machine() with ``sys.platform`` set to ``plat``, every subprocess
    refused and recorded, and the /proc readers replaced by markers."""
    ran: list[str] = []
    me = threading.get_ident()
    real = {"check_output": subprocess.check_output, "run": subprocess.run}

    def stub(name: str):
        def refuse(cmd, *a, **k):
            if threading.get_ident() != me:  # another test's thread runs as usual
                return real[name](cmd, *a, **k)
            ran.append(cmd[0] if isinstance(cmd, list) else str(cmd).split()[0])
            raise FileNotFoundError(cmd[0] if isinstance(cmd, list) else cmd)

        return refuse

    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(subprocess, "check_output", stub("check_output"))
    monkeypatch.setattr(subprocess, "run", stub("run"))
    monkeypatch.setattr(util, "linux_cpu", lambda: {"cpu": "from /proc/cpuinfo", "cores": 4})
    monkeypatch.setattr(util, "linux_memory", lambda: {"memory_gb": 15.6})
    monkeypatch.setattr(util, "linux_swap_used_gb", lambda: 0.25, raising=False)
    return util.machine(), ran


def test_the_machine_probe_reads_proc_on_linux_and_never_runs_sysctl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info, ran = probe(monkeypatch, "linux")
    assert "sysctl" not in ran and "memory_pressure" not in ran, ran
    assert info["cpu"] == "from /proc/cpuinfo" and info["cores"] == 4
    assert info["memory_gb"] == 15.6 and info["swap_used_gb"] == 0.25


def test_the_machine_probe_runs_sysctl_on_macos_and_never_reads_proc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info, ran = probe(monkeypatch, "darwin")
    assert ran.count("sysctl") == 4, ran  # brand string, ncpu, memsize, swapusage
    assert "memory_pressure" in ran
    assert "cpu" not in info and "memory_gb" not in info and "swap_used_gb" not in info


def test_mac_cpu_memory_keeps_each_key_it_can_read(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {"machdep.cpu.brand_string": "Apple M5\n", "hw.ncpu": "10\n"}
    me, real = threading.get_ident(), subprocess.check_output

    def sysctl(cmd, *a, **k):
        if threading.get_ident() != me:
            return real(cmd, *a, **k)
        if cmd[2] not in answers:
            raise subprocess.CalledProcessError(1, cmd)
        return answers[cmd[2]]

    monkeypatch.setattr(subprocess, "check_output", sysctl)
    assert util.mac_cpu_memory() == {"cpu": "Apple M5", "cores": 10}
    answers["hw.memsize"] = str(16 * 2**30)
    assert util.mac_cpu_memory()["memory_gb"] == 16.0


def test_linux_swap_used_reads_proc_meminfo() -> None:
    text = "MemTotal: 100 kB\nSwapTotal: 4194304 kB\nSwapFree: 3145728 kB\n"
    assert util.linux_swap_used_gb(text) == 1.0
    assert util.linux_swap_used_gb("SwapTotal: 0 kB\nSwapFree: 0 kB\n") == 0.0
    assert util.linux_swap_used_gb("SwapTotal: 5 kB\n") is None
    assert util.linux_swap_used_gb("") is None


def test_load_swap_used_mb_follows_the_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from search_engine.bench import load

    monkeypatch.setattr(load, "linux_swap_used_gb", lambda: 0.5)
    monkeypatch.setattr(sys, "platform", "linux")

    me, real = threading.get_ident(), subprocess.run

    def no_sysctl(*a, **k):
        if threading.get_ident() != me:
            return real(*a, **k)
        raise AssertionError("sysctl run on linux")

    monkeypatch.setattr(subprocess, "run", no_sysctl)
    assert load.swap_used_mb() == 512.0
    monkeypatch.setattr(sys, "platform", "win32")
    assert load.swap_used_mb() is None
