"""Tests for scripts/verify_mutants.py, on a throwaway git repository."""

import base64
import importlib.util
import json
import os
import subprocess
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


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def patch_of(repo, edit):
    """The `git diff` of `edit(repo)`, with the tree put back."""
    edit(repo)
    git(repo, "add", "-N", ".")
    out = subprocess.run(
        ["git", "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    git(repo, "reset", "-q")
    git(repo, "checkout", "--", ".")
    subprocess.run(["git", "clean", "-fdq"], cwd=repo, check=True)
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
        slow = 'test "$(cat value)" = 1 || { (sleep 2; touch late) & wait; }'
        r = vm.run(self.repo, [("breaks", self.breaks)], slow, "", 1, self.log.append)
        self.assertEqual(self.verdicts(r), {"breaks": "KILLED"})
        self.assertTrue(any("timed out after 1 s" in line for line in self.log))
        time.sleep(2.5)
        self.assertFalse(os.path.exists(os.path.join(self.repo, "late")))

    def test_a_tree_with_uncommitted_changes_is_refused(self):
        write("value", "1\n\n")(self.repo)
        with self.assertRaises(vm.InputError):
            self.run_vm([("breaks", self.breaks)])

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
            os.environ.pop("GITHUB_STEP_SUMMARY", None)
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
        # A failing baseline is not "all killed" either.
        self.assertEqual(self.main(self.breaks, strict=True, TEST_CMD="false")[0], 1)

    def test_unusable_input_exits_2(self):
        self.assertEqual(self.main(self.breaks, TEST_CMD="")[0], 2)
        with mock.patch.dict(os.environ, {"MUTANTS_B64": "!!", "TEST_CMD": TEST}):
            self.assertEqual(vm.main(["--repo", self.repo]), 2)


if __name__ == "__main__":
    unittest.main()
