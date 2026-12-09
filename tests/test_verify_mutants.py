"""Tests for scripts/verify_mutants.py, on a throwaway git repository."""

import base64
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[1] / "scripts" / "verify_mutants.py"
_spec = importlib.util.spec_from_file_location("verify_mutants", _SRC)
vm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vm)

# The "code" is a file holding a number; the "test" passes while it is 1.
TEST = 'test "$(cat value)" = 1'
BUILD = "test ! -e broken"


def clean_env():
    """os.environ without the variables that point git at one repository. git
    exports them to a hook (GIT_DIR from a linked worktree), and with them the
    `git init` and `git commit` below would act on that repository, not on
    the temporary one."""
    local = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return {k: v for k, v in os.environ.items() if k not in local}


def state_of(repo):
    """What a stray git command could change in `repo`: HEAD, the refs, the
    index, the config and the files."""

    def out(*args):
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            env=clean_env(),
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    files = {}
    for root, dirs, names in os.walk(repo):
        if ".git" in dirs:
            dirs.remove(".git")
        for n in names:
            p = os.path.join(root, n)
            with open(p, "rb") as f:
                files[os.path.relpath(p, repo)] = f.read()
    with open(os.path.join(repo, ".git", "config"), encoding="utf-8") as f:
        config = f.read()
    return (
        out("rev-parse", "HEAD"),
        out("for-each-ref"),
        out("ls-files", "-s"),
        out("status", "--porcelain"),
        config,
        files,
    )


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        env=clean_env(),
        check=True,
        capture_output=True,
    )


def patch_of(repo, edit):
    """The `git diff` of `edit(repo)`, with the tree put back."""
    edit(repo)
    git(repo, "add", "-N", ".")
    out = subprocess.run(
        ["git", "diff"], cwd=repo, env=clean_env(), check=True, capture_output=True, text=True
    ).stdout
    git(repo, "reset", "-q")
    git(repo, "checkout", "--", ".")
    subprocess.run(["git", "clean", "-fdq"], cwd=repo, env=clean_env(), check=True)
    return out


def write(name, text):
    def edit(repo):
        with open(os.path.join(repo, name), "w", encoding="utf-8") as f:
            f.write(text)

    return edit


class VerifyMutants(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = self._tmp.name
        git(self.repo, "init", "-q")
        write("value", "1\n")(self.repo)
        write("other", "x\n")(self.repo)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "init")
        self.breaks = patch_of(self.repo, write("value", "2\n"))
        self.harmless = patch_of(self.repo, write("other", "y\n"))
        self.no_build = patch_of(self.repo, write("broken", "\n"))
        self.log = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_vm(self, mutants, test=TEST, build=""):
        return vm.run(self.repo, mutants, test, build, 60, self.log.append)

    def verdicts(self, report):
        return {m["name"]: m["verdict"] for m in report["mutants"]}

    def test_a_mutant_the_test_catches_is_killed_and_one_it_cannot_see_survives(self):
        r = self.run_vm([("breaks", self.breaks), ("harmless", self.harmless)])
        self.assertEqual(r["baseline"], "PASSED")
        self.assertEqual(self.verdicts(r), {"breaks": "KILLED", "harmless": "SURVIVED"})
        # An ordinary kill carries no timeout mark.
        self.assertEqual(r["mutants"][0], {"name": "breaks", "verdict": "KILLED"})
        self.assertFalse(vm.all_killed(r))
        self.assertTrue(vm.all_killed(self.run_vm([("breaks", self.breaks)])))

    def test_the_tree_is_restored_between_mutants(self):
        # Were the first mutant left applied, the second would look killed.
        r = self.run_vm([("breaks", self.breaks), ("harmless", self.harmless)])
        self.assertEqual(r["mutants"][1]["verdict"], "SURVIVED")
        with open(os.path.join(self.repo, "value"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "1\n")
        self.assertEqual(vm.tracked_changes(self.repo), "")

    def test_a_mutant_that_does_not_build_is_not_a_kill(self):
        r = self.run_vm([("no-build", self.no_build)], build=BUILD)
        self.assertEqual(self.verdicts(r), {"no-build": "BUILD_FAILED"})
        self.assertFalse(vm.all_killed(r))
        # The file the mutant added is gone again.
        self.assertFalse(os.path.exists(os.path.join(self.repo, "broken")))
        r = self.run_vm([("no-build", self.no_build), ("breaks", self.breaks)], build=BUILD)
        self.assertEqual(r["mutants"][1]["verdict"], "KILLED")

    def test_a_patch_that_does_not_apply_is_not_a_kill(self):
        stale = self.breaks.replace("-1", "-7")
        r = self.run_vm([("stale", stale), ("breaks", self.breaks)])
        self.assertEqual(self.verdicts(r), {"stale": "APPLY_FAILED", "breaks": "KILLED"})

    def test_a_failing_baseline_runs_no_mutant(self):
        r = self.run_vm([("breaks", self.breaks)], test="false")
        self.assertEqual((r["baseline"], r["mutants"]), ("TEST_FAILED", []))
        r = self.run_vm([("breaks", self.breaks)], build="false")
        self.assertEqual((r["baseline"], r["mutants"]), ("BUILD_FAILED", []))
        self.assertFalse(vm.all_killed(r))

    def test_a_timeout_under_the_mutant_is_named_and_stops_the_whole_tree(self):
        # The hang is in a child of the shell. Left running, it would write
        # its file two seconds in, under the next mutant.
        slow = 'test "$(cat value)" = 1 || { (sleep 6; touch late) & wait; }'
        # The limit applies to the baseline too: wide enough for a loaded machine.
        r = vm.run(self.repo, [("breaks", self.breaks)], slow, "", 3, self.log.append)
        self.assertEqual(r["mutants"], [{"name": "breaks", "verdict": "KILLED", "timed_out": True}])
        self.assertIn("a command timed out", vm.summary(r))
        self.assertTrue(any("timed out after 3 s" in line for line in self.log))
        time.sleep(4)
        self.assertFalse(os.path.exists(os.path.join(self.repo, "late")))

    @unittest.skipUnless(os.path.isdir("/proc/self"), "the memory limit reads /proc")
    def test_a_command_past_the_memory_limit_is_stopped_named_and_the_run_goes_on(self):
        # The memory is taken by a grandchild of the driver, as a test
        # runner's worker would take it, and kept: only the limit stops it.
        hog = (
            f'test "$(cat value)" = 1 || {sys.executable} -c '
            "\"import time; b = b'x' * (300 << 20); time.sleep(20)\""
        )
        t0 = time.monotonic()
        r = vm.run(
            self.repo,
            [("breaks", self.breaks), ("harmless", self.harmless)],
            hog,
            "",
            60,
            self.log.append,
            mem_limit_mb=100,
        )
        self.assertLess(time.monotonic() - t0, 15)
        self.assertEqual(r["baseline"], "PASSED")
        self.assertEqual(
            r["mutants"],
            [
                {"name": "breaks", "verdict": "KILLED", "memory_limit": True},
                {"name": "harmless", "verdict": "SURVIVED"},
            ],
        )
        self.assertIn("a command passed the memory limit: read the log", vm.summary(r))
        self.assertTrue(any("over the 100 MB limit" in line for line in self.log))
        # The peak is in the report and the log, for the kill and the rest.
        self.assertGreater(r["peak_mb"]["breaks: test"], 100)
        self.assertLess(r["peak_mb"]["harmless: test"], 100)
        self.assertTrue(
            any(
                line.startswith("--- breaks: test: FAILED") and "peak seen" in line
                for line in self.log
            )
        )

    @unittest.skipUnless(os.path.isdir("/proc/self"), "the peak reads /proc")
    def test_without_a_limit_the_peak_is_still_measured_and_nothing_is_stopped(self):
        big = f"{sys.executable} -c \"import time; b = b'x' * (200 << 20); time.sleep(2.5)\""
        r = vm.sh(big, self.repo, 60, mem_limit_mb=0)
        self.assertTrue(r.ok)
        self.assertFalse(r.over_memory)
        self.assertGreaterEqual(r.peak_mb, 200)
        # A command shorter than one sampling interval still has a peak.
        r = vm.sh("true", self.repo, 60, mem_limit_mb=0)
        self.assertTrue(r.ok)
        self.assertIsNotNone(r.peak_mb)

    def test_group_memory_counts_only_the_group_and_reads_odd_names(self):
        with tempfile.TemporaryDirectory() as proc:

            def stat(pid, name, pgrp, rss_pages):
                os.makedirs(os.path.join(proc, str(pid)))
                rest = ["S", "1", str(pgrp)] + ["0"] * 18 + [str(rss_pages)] + ["0"] * 20
                with open(os.path.join(proc, str(pid), "stat"), "w") as f:
                    f.write(f"{pid} ({name}) {' '.join(rest)}\n")

            stat(100, "bash", 100, 10)
            stat(101, "py (worker) 2", 100, 30)  # spaces and parentheses
            stat(102, "other", 7, 1000)  # another group
            os.makedirs(os.path.join(proc, "self"))  # not a pid
            # A member whose PSS can be read counts its PSS, not its pages:
            # its shared pages are split with the processes sharing them.
            with open(os.path.join(proc, "101", "smaps_rollup"), "w") as f:
                f.write("00400000-7fff [rollup]\nRss:  999 kB\nPss:  7 kB\n")
            with mock.patch.object(vm, "PROC", proc):
                self.assertEqual(vm.group_mem_kb(100), 10 * vm.page_kb() + 7)
                self.assertEqual(vm.group_mem_kb(5), 0)
        with mock.patch.object(vm, "PROC", os.path.join(self.repo, "no-proc")):
            self.assertIsNone(vm.group_mem_kb(100))
            # Without /proc there is no limit, and the command runs as before.
            r = vm.sh("true", self.repo, 10, mem_limit_mb=1)
        self.assertEqual((r.ok, r.timed_out, r.over_memory, r.peak_mb), (True, False, False, None))

    def test_a_baseline_stopped_by_the_time_limit_says_so(self):
        r = vm.run(self.repo, [("breaks", self.breaks)], "sleep 5", "", 1, self.log.append)
        self.assertEqual(r["baseline"], "TEST_FAILED")
        self.assertEqual(r["baseline_stopped"], "timed_out (baseline test)")
        self.assertIn("stopped: timed_out (baseline test)", vm.summary(r))
        # A baseline that fails on its own carries no such field.
        r = self.run_vm([("breaks", self.breaks)], test="false")
        self.assertEqual(r["baseline"], "TEST_FAILED")
        self.assertNotIn("baseline_stopped", r)

    @unittest.skipUnless(os.path.isdir("/proc/self"), "the memory limit reads /proc")
    def test_a_baseline_stopped_by_the_memory_limit_says_so(self):
        hog = f"{sys.executable} -c \"import time; b = b'x' * (300 << 20); time.sleep(20)\""
        r = vm.run(
            self.repo, [("breaks", self.breaks)], "true", hog, 60, self.log.append, mem_limit_mb=100
        )
        self.assertEqual(r["baseline"], "BUILD_FAILED")
        self.assertEqual(r["baseline_stopped"], "memory_limit (baseline build)")
        self.assertIn("stopped: memory_limit (baseline build)", vm.summary(r))
        self.assertGreater(r["peak_mb"]["baseline build"], 100)

    def test_a_tree_with_uncommitted_changes_is_refused(self):
        write("value", "1\n\n")(self.repo)
        with self.assertRaises(vm.InputError):
            self.run_vm([("breaks", self.breaks)])

    def test_the_report_is_handed_over_after_the_baseline_and_each_mutant(self):
        seen = []
        vm.run(
            self.repo,
            [("breaks", self.breaks), ("harmless", self.harmless)],
            TEST,
            "",
            60,
            self.log.append,
            lambda r: seen.append((r["baseline"], r["mutants_given"], len(r["mutants"]))),
        )
        self.assertEqual(seen, [("PASSED", 2, 0), ("PASSED", 2, 1), ("PASSED", 2, 2)])

    def test_a_sparse_tree_is_refused(self):
        # git status calls it clean, and every command would fail on it.
        git(self.repo, "sparse-checkout", "set", "--no-cone", "/value")
        self.assertFalse(os.path.exists(os.path.join(self.repo, "other")))
        self.assertEqual(vm.tracked_changes(self.repo), "")
        with self.assertRaisesRegex(vm.InputError, "sparse checkout"):
            self.run_vm([("breaks", self.breaks)])

    def test_bytecode_of_one_tree_is_not_imported_under_the_next(self):
        # A .pyc is reused while the source's size and mtime are unchanged.
        # The command pins the mtime, as a fast run within one second would.
        write("m.py", "X = 1\n")(self.repo)
        git(self.repo, "add", "m.py")
        git(self.repo, "commit", "-q", "-m", "m")
        same_size = patch_of(self.repo, write("m.py", "X = 2\n"))
        test = (
            f"touch -t 202001010000 m.py && {sys.executable} -c 'import sys, m; sys.exit(m.X != 1)'"
        )
        r = self.run_vm([("same-size", same_size)], test=test)
        self.assertEqual(r["baseline"], "PASSED")
        self.assertEqual(self.verdicts(r), {"same-size": "KILLED"})

    def test_a_timeout_whose_process_group_is_already_gone_still_gives_a_result(self):
        with mock.patch.object(vm.os, "killpg", side_effect=ProcessLookupError):
            ok, tail, _, timed_out, _, _ = vm.sh("sleep 1.5", self.repo, 1)
        self.assertFalse(ok)
        self.assertTrue(timed_out)
        self.assertIn("timed out after 1 s", tail)

    def test_commands_that_edit_tracked_files_are_reported_not_trusted(self):
        r = self.run_vm([("breaks", self.breaks)], test="echo z > other")
        self.assertEqual(r["baseline"], "COMMANDS_CHANGE_TRACKED_FILES")
        self.assertEqual(vm.tracked_changes(self.repo), "")

    def test_patches_split_on_their_marker_lines(self):
        text = f"=== mutant: a ===\n{self.breaks}=== mutant: b b ===\n{self.harmless}"
        self.assertEqual(vm.split_mutants(text), [("a", self.breaks), ("b b", self.harmless)])
        self.assertEqual(vm.split_mutants(self.breaks), [("mutant", self.breaks)])
        for bad in (
            "",
            f"=== mutant: a ===\n{self.breaks}=== mutant: a ===\n{self.harmless}",
            "=== mutant: a ===\n\n",
            f"stray\n=== mutant: a ===\n{self.breaks}",
        ):
            with self.assertRaises(vm.InputError):
                vm.split_mutants(bad)

    def main(self, text, strict=False, **env):
        out = os.path.join(self.repo, ".git", "report.json")
        env = {
            "MUTANTS_B64": base64.b64encode(text.encode()).decode(),
            "TEST_CMD": TEST,
            **env,
        }
        argv = ["--repo", self.repo, "--out", out, *(["--strict"] if strict else [])]
        with mock.patch.dict(os.environ, env, clear=False):
            # Inside a verify-mutants run (or any CI step) the outer inputs
            # are set: only what this call passes counts.
            for k in ("GITHUB_STEP_SUMMARY", "BUILD_CMD", "STRICT", "BASELINE_MAY_FAIL"):
                if k not in env:
                    os.environ.pop(k, None)
            rc = vm.main(argv)
        report = None
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                report = json.load(f)
        return rc, report

    def test_a_survivor_is_a_result_not_a_failed_run_unless_strict(self):
        text = f"=== mutant: a ===\n{self.breaks}=== mutant: b ===\n{self.harmless}"
        rc, report = self.main(text)
        self.assertEqual(rc, 0)
        self.assertEqual(self.verdicts(report), {"a": "KILLED", "b": "SURVIVED"})
        self.assertEqual(self.main(text, strict=True)[0], 1)
        self.assertEqual(self.main(text, STRICT="true")[0], 1)
        self.assertEqual(self.main(self.breaks, strict=True)[0], 0)
        # A failing baseline gives no verdict: a failed run, strict or not.
        rc, report = self.main(text, TEST_CMD="false")
        self.assertEqual((rc, report["baseline"]), (1, "TEST_FAILED"))
        self.assertEqual(report["mutants"], [])
        # Unless the run asks about the baseline itself; strict still wins.
        may_fail = {"TEST_CMD": "false", "BASELINE_MAY_FAIL": "true"}
        self.assertEqual(self.main(text, **may_fail)[0], 0)
        self.assertEqual(self.main(text, strict=True, **may_fail)[0], 1)
        self.assertEqual(self.main(self.breaks, strict=True, TEST_CMD="false")[0], 1)

    def test_an_outer_runs_inputs_reach_neither_the_commands_nor_these_tests(self):
        outer = {
            "BUILD_CMD": "false",
            "STRICT": "true",
            "BASELINE_MAY_FAIL": "true",
            "MUTANTS_B64": "x",
            "TEST_CMD": "false",
            "TIMEOUT_MIN": "0",
            "WANT_SHA": "x",
        }
        unset = " && ".join(f'test -z "${{{k}+x}}"' for k in outer)
        with mock.patch.dict(os.environ, outer, clear=False):
            ok, tail, _, _, _, _ = vm.sh(unset, self.repo, 60)
            self.assertTrue(ok, tail)
            text = f"=== mutant: a ===\n{self.breaks}=== mutant: b ===\n{self.harmless}"
            rc, report = self.main(text)
        self.assertEqual(rc, 0)
        self.assertEqual(report["build_cmd"], None)
        self.assertEqual(self.verdicts(report), {"a": "KILLED", "b": "SURVIVED"})

    def test_a_hooks_git_variables_reach_no_git_command(self):
        # git exports GIT_DIR and GIT_INDEX_FILE to a hook, and from a linked
        # worktree GIT_DIR names the real repository. With them these tests'
        # own `git init` and `git commit`, the driver's git calls and a
        # command's would all act on it. `theirs` stands for that repository.
        with tempfile.TemporaryDirectory() as theirs:
            git(theirs, "init", "-q")
            write("kept", "k\n")(theirs)
            git(theirs, "add", ".")
            git(theirs, "commit", "-q", "-m", "theirs")
            write("untracked", "u\n")(theirs)
            before = state_of(theirs)
            hook = {
                "GIT_DIR": os.path.join(theirs, ".git"),
                "GIT_INDEX_FILE": os.path.join(theirs, ".git", "index"),
            }
            with mock.patch.dict(os.environ, hook, clear=False):
                self.tearDown()
                self.setUp()  # the throwaway repository again, as under a hook
                own = 'test "$(git rev-parse --absolute-git-dir)" = "$(pwd -P)/.git"'
                r = self.run_vm(
                    [("breaks", self.breaks), ("harmless", self.harmless)],
                    test=f"{TEST} && {own}",
                )
            self.assertEqual(r["baseline"], "PASSED", self.log)
            self.assertEqual(self.verdicts(r), {"breaks": "KILLED", "harmless": "SURVIVED"})
            self.assertEqual(state_of(theirs), before)

    def test_unusable_input_exits_2(self):
        self.assertEqual(self.main(self.breaks, TEST_CMD="")[0], 2)
        with mock.patch.dict(os.environ, {"MUTANTS_B64": "!!", "TEST_CMD": TEST}):
            self.assertEqual(vm.main(["--repo", self.repo]), 2)


if __name__ == "__main__":
    unittest.main()
