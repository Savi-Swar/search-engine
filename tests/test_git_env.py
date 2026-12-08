"""The suite must not act on the repository a git hook points at.

Git runs the pre-push hook with ``GIT_DIR`` set, and the hook runs this suite
(``scripts/check.sh``). ``tests/conftest.py`` drops git's repository variables
before any test runs; these tests check that it does, end to end."""

import os
import subprocess
import sys
from pathlib import Path

from conftest import GIT_REPO_VARS, drop_git_repo_vars, git_repo_vars

ROOT = Path(__file__).resolve().parents[1]
VERIFY_MUTANTS_TESTS = "tests/test_verify_mutants.py"
PROBE = "tests/test_git_env.py::test_git_in_a_directory_of_its_own_uses_that_directory"


def git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def test_the_repository_variables_are_dropped_and_others_kept() -> None:
    env = {"GIT_DIR": "/somewhere/.git", "GIT_INDEX_FILE": "x", "GIT_EDITOR": "true", "HOME": "/h"}
    assert drop_git_repo_vars(env) == ["GIT_DIR", "GIT_INDEX_FILE"]
    assert env == {"GIT_EDITOR": "true", "HOME": "/h"}
    assert {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"} <= git_repo_vars()
    assert not [k for k in GIT_REPO_VARS if k in os.environ]  # conftest ran before this module


def test_git_in_a_directory_of_its_own_uses_that_directory(tmp_path: Path) -> None:
    """Plain git calls with nothing cleared by hand, the way a test would
    write them. Also the probe the next test runs under a hook's GIT_DIR."""
    own = tmp_path / "own"
    assert git("init", "-q", str(own), cwd=tmp_path).returncode == 0
    (own / "probe.txt").write_text("probe\n")
    assert git("add", ".", cwd=own).returncode == 0
    commit = git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "-m",
        "p",
        cwd=own,
    )
    assert commit.returncode == 0, commit.stderr
    assert (
        Path(git("rev-parse", "--absolute-git-dir", cwd=own).stdout.strip())
        == (own / ".git").resolve()
    )


def test_tests_that_run_git_leave_a_hooks_repository_alone(tmp_path: Path) -> None:
    # A repository with a linked worktree, as the one this suite is pushed from.
    scratch, wt = tmp_path / "scratch", tmp_path / "wt"
    me = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    assert git("init", "-q", str(scratch), cwd=tmp_path).returncode == 0
    (scratch / "kept.txt").write_text("kept\n")
    assert git("add", ".", cwd=scratch).returncode == 0
    assert git(*me, "commit", "-q", "-m", "base", cwd=scratch).returncode == 0
    assert git("worktree", "add", "-q", "-b", "pushed", str(wt), cwd=scratch).returncode == 0
    config = (scratch / ".git" / "config").read_text()
    base = git("rev-parse", "HEAD", cwd=scratch).stdout

    # What the pre-push hook does there: the suite, with GIT_DIR naming the
    # worktree's git directory. The probe above runs git with nothing cleared
    # by hand, so it rests on conftest alone; test_verify_mutants runs git
    # init, add, commit, reset and checkout in temporary directories.
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            PROBE,
            VERIFY_MUTANTS_TESTS,
        ],
        cwd=ROOT,
        env={**os.environ, "GIT_DIR": str(scratch / ".git" / "worktrees" / "wt")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-1000:]

    # Without the guard: core.bare = true in the shared config, a commit of
    # the test's files on the pushed branch, and the worktree's index replaced.
    assert (scratch / ".git" / "config").read_text() == config
    assert git("rev-parse", "pushed", cwd=scratch).stdout == base
    for tree in (scratch, wt):
        status = git("status", "--porcelain", cwd=tree)
        assert (status.returncode, status.stdout) == (0, "")
    assert (wt / "kept.txt").read_text() == "kept\n"
