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
  the next mutant.

Input (the MUTANTS_B64 environment variable, base64 of a text): patches, each
preceded by a line `=== mutant: <name> ===`. A text without such a line is one
mutant named "mutant". TEST_CMD and BUILD_CMD are run by `bash -c`.

Exit status: 0 once every mutant has a verdict, whatever the verdicts are, so
a surviving mutant is read in the summary and is not a red run. With --strict
(or STRICT=true), 1 unless the baseline passed and every mutant was KILLED.
2 for unusable input or a tree with uncommitted changes.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

MARKER = re.compile(r"^=== mutant: (.+?) ===\s*$")
TAIL_LINES = 40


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


def sh(cmd: str, cwd: str, timeout_s: float) -> tuple[bool, str, float]:
    """Run `cmd` under bash. (passed, last lines of its output, seconds)."""
    t0 = time.monotonic()
    # Its own process group, so a timeout stops the whole tree: a test that
    # hangs under a mutant usually hangs in a child of the test runner.
    p = subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", cmd],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        raw, _ = p.communicate(timeout=timeout_s)
        ok = p.returncode == 0
        note = "" if ok else f"\n[exit status {p.returncode}]"
    except subprocess.TimeoutExpired:
        # A timeout counts as a failure of the command, and is named: a kill
        # by timeout is worth reading before it is trusted.
        os.killpg(p.pid, signal.SIGKILL)
        raw, _ = p.communicate()
        ok, note = False, f"\n[timed out after {timeout_s:.0f} s]"
    text = raw.decode("utf-8", "replace") + note
    tail = "\n".join(text.splitlines()[-TAIL_LINES:])
    return ok, tail, time.monotonic() - t0


def git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def tracked_changes(cwd: str) -> str:
    return git(["status", "--porcelain", "--untracked-files=no"], cwd).stdout.strip()


def run(
    repo: str,
    mutants: list[tuple[str, str]],
    test_cmd: str,
    build_cmd: str = "",
    timeout_s: float = 1800,
    log=print,
) -> dict:
    """The baseline, then each mutant. Returns the report (see `main`)."""
    if tracked_changes(repo):
        raise InputError("the tree has uncommitted changes; refusing to mutate it")
    head = git(["rev-parse", "HEAD"], repo).stdout.strip()
    report: dict = {
        "commit": head,
        "test_cmd": test_cmd,
        "build_cmd": build_cmd or None,
        "baseline": "PASSED",
        "mutants": [],
    }

    def step(label: str, cmd: str) -> bool:
        ok, tail, secs = sh(cmd, repo, timeout_s)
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
    if report["baseline"] != "PASSED":
        return report

    for name, patch in mutants:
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
        log(f"VERDICT {name}: {verdict}")
        report["mutants"].append({"name": name, "verdict": verdict})
    return report


def all_killed(report: dict) -> bool:
    ms = report["mutants"]
    return report["baseline"] == "PASSED" and bool(ms) and all(m["verdict"] == "KILLED" for m in ms)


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
        lines += [f"| {m['name']} | {m['verdict']} |" for m in report["mutants"]]
    else:
        lines.append("No mutant was run.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".", help="checkout to mutate (clean tree)")
    ap.add_argument("--out", default="", help="write the report as JSON here")
    ap.add_argument("--timeout-min", type=float, default=30, help="per command")
    ap.add_argument("--strict", action="store_true", help="exit 1 unless all KILLED")
    a = ap.parse_args(argv)
    test_cmd = os.environ.get("TEST_CMD", "").strip()
    build_cmd = os.environ.get("BUILD_CMD", "").strip()
    strict = a.strict or os.environ.get("STRICT", "").strip().lower() == "true"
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
        )
    except InputError as e:
        print(f"verify-mutants: {e}", file=sys.stderr)
        return 2
    text = summary(report)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
    return 1 if strict and not all_killed(report) else 0


if __name__ == "__main__":
    sys.exit(main())
