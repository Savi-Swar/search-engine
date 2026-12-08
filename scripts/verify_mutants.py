#!/usr/bin/env python3
"""Mutation checks for a PR's claim "this test catches that bug", run on Actions.

Driver of .github/workflows/verify-mutants.yml. A mutant is a deliberate bug,
given as a unified diff (`git diff` from the repository root). For one commit:

- Baseline: the build command (if any) and the test command must pass on the
  unmodified tree. If they do not, no mutant is run: a test that fails anyway
  shows nothing.
- Each mutant: the patch must apply, and the build command must still succeed
  (a mutant that does not compile is not a caught bug). Then the test command
  runs: it fails -> KILLED, it passes -> SURVIVED. The tree is restored before
  the next mutant. A command that hits the time limit counts as failed, and
  the mutant's entry carries `timed_out`. So does one whose processes pass
  the memory limit (`memory_limit` in the entry): a mutant that makes a test
  loop can make it build an enormous result, and on a runner that takes the
  whole job down, with every verdict after it.

The memory limit (--mem-limit-mb, default 4096, about a quarter of a
GitHub-hosted Linux runner; 0 for none) is on the resident memory of the
command's process group, summed from /proc once a second. Without /proc
(macOS) there is no limit. A process that leaves the group (setsid) leaves
the limit too.

Input (the MUTANTS_B64 environment variable, base64 of a text): patches, each
preceded by a line `=== mutant: <name> ===`. A text without such a line is one
mutant named "mutant". TEST_CMD and BUILD_CMD are run by `bash -c`.

Exit status:
- 0 once every mutant has a verdict, whatever the verdicts are: a surviving
  mutant is read in the summary and is not a red run.
- 1 if the baseline did not pass: no mutant ran, so there is no verdict to
  read. --baseline-may-fail (or BASELINE_MAY_FAIL=true) keeps that 0, for a
  run that asks about the baseline itself.
- 1 with --strict (or STRICT=true) unless every mutant was KILLED.
- 2 for unusable input, a tree with uncommitted changes or a sparse checkout.

The JSON report is rewritten after the baseline and after each mutant
(`mutants_given` says how many there were), so a job that runs out of time
still leaves the verdicts it reached.

The commands do not see the driver's own inputs (MUTANTS_B64, TEST_CMD,
BUILD_CMD, STRICT, BASELINE_MAY_FAIL, TIMEOUT_MIN, MEM_LIMIT_MB, WANT_SHA).

Neither the commands nor the driver's own git calls see the variables that
tie git to one repository (GIT_DIR, GIT_INDEX_FILE and the rest of `git
rev-parse --local-env-vars`). git exports them to a hook, and with them a git
command acts on the hook's repository whatever its working directory.

The commands run with PYTHONDONTWRITEBYTECODE=1: Python reuses a .pyc when the
source's size and mtime (in whole seconds) are unchanged, so bytecode written
under one tree could be imported under the next.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import functools
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

MARKER = re.compile(r"^=== mutant: (.+?) ===\s*$")
TAIL_LINES = 40
PROC = "/proc"
MEM_POLL_S = 1.0
# The driver's inputs. They stay out of the commands' environment: a test
# suite that runs this driver's own tests would otherwise read the outer
# run's build command and strictness.
OWN_VARS = (
    "MUTANTS_B64",
    "TEST_CMD",
    "BUILD_CMD",
    "STRICT",
    "BASELINE_MAY_FAIL",
    "TIMEOUT_MIN",
    "MEM_LIMIT_MB",
    "WANT_SHA",
)

# What git_local_vars drops even if git cannot be asked for its list.
GIT_LOCAL_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_PREFIX",
)


class InputError(Exception):
    pass


def split_mutants(text: str) -> list[tuple[str, str]]:
    """[(name, patch)] in order. Names are unique; every patch is non-empty."""
    lines = text.splitlines(keepends=True)
    if not any(MARKER.match(line) for line in lines):
        if not text.strip():
            raise InputError("no mutant given")
        return [("mutant", text)]
    out: list[tuple[str, list[str]]] = []
    for line in lines:
        m = MARKER.match(line)
        if m:
            out.append((m.group(1).strip(), []))
        elif out:
            out[-1][1].append(line)
        elif line.strip():
            raise InputError("text before the first `=== mutant: <name> ===` line")
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise InputError(f"mutant names repeat: {names}")
    for name, body in out:
        if not "".join(body).strip():
            raise InputError(f"mutant {name!r} has no patch")
    return [(n, "".join(b)) for n, b in out]


@functools.cache
def git_local_vars() -> frozenset[str]:
    """The variables that tie a git command to one repository whatever its
    working directory. git exports them to a hook (GIT_DIR from a linked
    worktree), so a driver or a test suite started from one would act on the
    hook's repository: `git checkout -- .` and `git clean` there, or a
    command's `git init` rewriting its config."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--local-env-vars"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        out = ""
    return frozenset(out.split()) | frozenset(GIT_LOCAL_VARS)


def repo_env() -> dict[str, str]:
    """The environment without them: git finds the repository from the
    working directory alone."""
    drop = git_local_vars()
    return {k: v for k, v in os.environ.items() if k not in drop}


def command_env() -> dict[str, str]:
    env = {k: v for k, v in repo_env().items() if k not in OWN_VARS}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@functools.cache
def page_kb() -> int:
    return os.sysconf("SC_PAGE_SIZE") // 1024


def group_rss_kb(pgid: int) -> int | None:
    """Resident memory of the processes in group `pgid`, in kB, from
    /proc/<pid>/stat (field 5 is the group, field 24 the resident pages).
    None without /proc."""
    try:
        pids = [d for d in os.listdir(PROC) if d.isdigit()]
    except OSError:
        return None
    total = 0
    for pid in pids:
        try:
            with open(os.path.join(PROC, pid, "stat"), "rb") as f:
                stat = f.read()
            # The name in field 2 may hold spaces and parentheses: count
            # from the last ")". Field 3 is then the first after it.
            fields = stat[stat.rindex(b")") + 2 :].split()
            if int(fields[2]) == pgid:
                total += int(fields[21]) * page_kb()
        except (OSError, ValueError, IndexError):
            continue  # the process ended while being read
    return total


def sh(
    cmd: str, cwd: str, timeout_s: float, mem_limit_mb: float = 0
) -> tuple[bool, str, float, bool, bool]:
    """Run `cmd` under bash. (passed, last lines of its output, seconds,
    whether it hit the time limit, whether it passed the memory limit)."""
    t0 = time.monotonic()
    timed_out = False
    # Its own process group, so a timeout stops the whole tree: a test that
    # hangs under a mutant usually hangs in a child of the test runner.
    p = subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", cmd],
        cwd=cwd,
        env=command_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    over: list[int] = []  # the group's resident kB when it passed the limit
    done = threading.Event()

    def watch() -> None:
        # While any process of the group lives, its id is not reused, so the
        # kill can only reach this command's processes.
        while not done.wait(MEM_POLL_S):
            rss = group_rss_kb(p.pid)
            if rss is None:
                return
            if rss > mem_limit_mb * 1024:
                over.append(rss)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                return

    watcher = threading.Thread(target=watch, daemon=True)
    if mem_limit_mb > 0:
        watcher.start()
    try:
        raw, _ = p.communicate(timeout=timeout_s)
        ok = p.returncode == 0
        note = "" if ok else f"\n[exit status {p.returncode}]"
    except subprocess.TimeoutExpired:
        # A timeout counts as a failure of the command, and is named: a kill
        # by timeout is worth reading before it is trusted.
        with contextlib.suppress(ProcessLookupError):  # the group is already gone
            os.killpg(p.pid, signal.SIGKILL)
        raw, _ = p.communicate()
        ok, note = False, f"\n[timed out after {timeout_s:.0f} s]"
        timed_out = True
    done.set()
    if watcher.is_alive():
        watcher.join()
    if over:
        # Named like a timeout: the test did not fail an assertion, it was
        # stopped before it could take the runner down.
        ok = False
        note += (
            f"\n[stopped at {over[0] // 1024} MB resident, over the {mem_limit_mb:.0f} MB limit]"
        )
    text = raw.decode("utf-8", "replace") + note
    tail = "\n".join(text.splitlines()[-TAIL_LINES:])
    return ok, tail, time.monotonic() - t0, timed_out, bool(over)


def git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, env=repo_env(), capture_output=True, text=True, check=False
    )


def tracked_changes(cwd: str) -> str:
    return git(["status", "--porcelain", "--untracked-files=no"], cwd).stdout.strip()


def sparse_files(cwd: str) -> list[str]:
    """Tracked files a sparse checkout left out of the tree (`git status`
    calls such a tree clean)."""
    out = git(["ls-files", "-t"], cwd).stdout.splitlines()
    return [line[2:] for line in out if line.startswith("S ")]


def run(
    repo: str,
    mutants: list[tuple[str, str]],
    test_cmd: str,
    build_cmd: str = "",
    timeout_s: float = 1800,
    log=print,
    checkpoint=None,
    mem_limit_mb: float = 0,
) -> dict:
    """The baseline, then each mutant. Returns the report (see `main`).
    `checkpoint(report)` is called after the baseline and after each mutant,
    so a run that is cut off leaves the verdicts it reached. `mem_limit_mb`
    caps each command's resident memory (0: no cap)."""
    if tracked_changes(repo):
        raise InputError("the tree has uncommitted changes; refusing to mutate it")
    left_out = sparse_files(repo)
    if left_out:
        raise InputError(
            f"{len(left_out)} tracked files are not in the tree (sparse checkout), "
            f"{left_out[0]} among them; check the commit out in full"
        )
    head = git(["rev-parse", "HEAD"], repo).stdout.strip()
    report: dict = {
        "commit": head,
        "test_cmd": test_cmd,
        "build_cmd": build_cmd or None,
        "baseline": "PASSED",
        "mutants_given": len(mutants),
        "mutants": [],
    }

    timeouts: list[str] = []  # the steps that hit the time limit
    over_memory: list[str] = []  # the steps that passed the memory limit

    def step(label: str, cmd: str) -> bool:
        ok, tail, secs, timed_out, too_big = sh(cmd, repo, timeout_s, mem_limit_mb)
        if timed_out:
            timeouts.append(label)
        if too_big:
            over_memory.append(label)
        log(f"--- {label}: {'passed' if ok else 'FAILED'} in {secs:.0f} s: {cmd}")
        log(tail)
        return ok

    if build_cmd and not step("baseline build", build_cmd):
        report["baseline"] = "BUILD_FAILED"
    elif not step("baseline test", test_cmd):
        report["baseline"] = "TEST_FAILED"
    if tracked_changes(repo):
        # The commands themselves edit tracked files: restoring after a mutant
        # could not tell their edits from the mutant's.
        report["baseline"] = "COMMANDS_CHANGE_TRACKED_FILES"
        git(["checkout", "--", "."], repo)
    log(f"BASELINE: {report['baseline']}")
    if checkpoint:
        checkpoint(report)
    if report["baseline"] != "PASSED":
        return report

    for name, patch in mutants:
        timeouts_before = len(timeouts)
        over_memory_before = len(over_memory)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".patch", delete=False, encoding="utf-8", newline=""
        ) as f:
            f.write(patch)
        applied = None
        try:
            # git refuses an empty patch, so an applied patch changed something.
            applied = git(["apply", "--whitespace=nowarn", f.name], repo)
            if applied.returncode != 0:
                verdict = "APPLY_FAILED"
                log(f"--- {name}: git apply: {applied.stderr.strip()}")
            elif build_cmd and not step(f"{name}: build", build_cmd):
                verdict = "BUILD_FAILED"
            elif step(f"{name}: test", test_cmd):
                verdict = "SURVIVED"
            else:
                verdict = "KILLED"
        finally:
            # Reverse the patch (this also removes a file it added), then
            # drop whatever else changed: the tree was clean before the
            # mutant, so nothing of the caller's is lost.
            if applied is not None and applied.returncode == 0:
                git(["apply", "-R", "--whitespace=nowarn", f.name], repo)
            git(["checkout", "--", "."], repo)
            os.unlink(f.name)
        if tracked_changes(repo):
            raise InputError(f"could not restore the tree after mutant {name!r}")
        entry: dict = {"name": name, "verdict": verdict}
        if len(timeouts) > timeouts_before:
            # A kill by timeout is a hang or a slow runner, not a failed
            # assertion: the report says so, the log says which command.
            entry["timed_out"] = True
        if len(over_memory) > over_memory_before:
            # Likewise a kill by the memory limit: the test was stopped, it
            # did not fail on its own.
            entry["memory_limit"] = True
        log(f"VERDICT {name}: {verdict}{stopped_note(entry)}")
        report["mutants"].append(entry)
        if checkpoint:
            checkpoint(report)
    return report


def all_killed(report: dict) -> bool:
    ms = report["mutants"]
    return report["baseline"] == "PASSED" and bool(ms) and all(m["verdict"] == "KILLED" for m in ms)


def stopped_note(entry: dict) -> str:
    """What stopped a command under this mutant, if anything did."""
    why = []
    if entry.get("timed_out"):
        why.append("a command timed out")
    if entry.get("memory_limit"):
        why.append("a command passed the memory limit")
    return f" ({', '.join(why)})" if why else ""


def summary(report: dict) -> str:
    lines = [
        f"### verify-mutants at `{report['commit'][:12]}`",
        "",
        f"- test: `{report['test_cmd']}`",
        f"- build: `{report['build_cmd'] or '(none)'}`",
        f"- baseline: **{report['baseline']}**",
        "",
    ]
    if report["mutants"]:
        lines += ["| mutant | verdict |", "|---|---|"]
        for m in report["mutants"]:
            note = stopped_note(m)
            if note:
                note = note[:-1] + ": read the log)"
            lines.append(f"| {m['name']} | {m['verdict']}{note} |")
    else:
        lines.append("No mutant was run.")
    return "\n".join(lines) + "\n"


def say(line: str) -> None:
    # Flushed: a job that is cut off keeps the lines printed so far.
    print(line, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".", help="checkout to mutate (clean tree)")
    ap.add_argument("--out", default="", help="write the report as JSON here")
    ap.add_argument("--timeout-min", type=float, default=30, help="per command")
    ap.add_argument(
        "--mem-limit-mb",
        type=float,
        default=4096,
        help="resident memory per command, MB (0: none; needs /proc)",
    )
    ap.add_argument("--strict", action="store_true", help="exit 1 unless all KILLED")
    ap.add_argument("--baseline-may-fail", action="store_true", help="exit 0 if it fails")
    a = ap.parse_args(argv)
    test_cmd = os.environ.get("TEST_CMD", "").strip()
    build_cmd = os.environ.get("BUILD_CMD", "").strip()
    strict = a.strict or os.environ.get("STRICT", "").strip().lower() == "true"
    may_fail = os.environ.get("BASELINE_MAY_FAIL", "").strip().lower() == "true"
    may_fail = (a.baseline_may_fail or may_fail) and not strict

    def write(report: dict) -> None:
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)
                f.write("\n")

    try:
        if not test_cmd:
            raise InputError("TEST_CMD is empty")
        try:
            raw = base64.b64decode(os.environ.get("MUTANTS_B64", ""), validate=True)
            text = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as e:
            raise InputError(f"MUTANTS_B64 is not base64 of UTF-8 text: {e}") from e
        report = run(
            os.path.abspath(a.repo),
            split_mutants(text),
            test_cmd,
            build_cmd,
            a.timeout_min * 60,
            say,
            write,
            a.mem_limit_mb,
        )
    except InputError as e:
        print(f"verify-mutants: {e}", file=sys.stderr)
        return 2
    text = summary(report)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    write(report)
    if report["baseline"] != "PASSED":
        why = f"no verdict, the baseline is {report['baseline']}"
        print(f"verify-mutants: {why}", file=sys.stderr)
        return 0 if may_fail else 1
    return 1 if strict and not all_killed(report) else 0


if __name__ == "__main__":
    sys.exit(main())
