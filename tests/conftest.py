import os
import subprocess
from collections.abc import MutableMapping
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

# The variables git itself lists as naming a repository (`git rev-parse
# --local-env-vars`), kept here for a machine where that command fails.
GIT_REPO_VARS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
)


def git_repo_vars() -> set[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        out = ""
    return {*GIT_REPO_VARS, *out.split()}


def drop_git_repo_vars(environ: MutableMapping[str, str]) -> list[str]:
    """Remove the variables that point git at a repository; returns their names.

    Git exports ``GIT_DIR`` to a hook (in a linked worktree it is
    ``.git/worktrees/<name>``), and this suite runs inside the pre-push hook.
    A test that runs ``git init`` or ``git commit`` in a directory of its own
    inherits the variable and acts on this repository instead: on 2026-12-08
    that committed a test's files onto the branch being pushed and set
    ``core.bare`` in the shared config. With the variables gone, git finds
    its repository from the directory it runs in, as the tests assume."""
    dropped = sorted(k for k in git_repo_vars() if k in environ)
    for k in dropped:
        del environ[k]
    return dropped


# At import, so before any test module is imported or any fixture runs.
drop_git_repo_vars(os.environ)


@pytest.fixture
def beir_tiny() -> Path:
    return FIXTURES / "beir-tiny"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "file_backend_only: about the live index's file names or file format; "
        "skipped when SEARCH_STORE selects another store",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    store = os.environ.get("SEARCH_STORE", "")
    if store in ("", "dir"):
        return
    skip = pytest.mark.skip(reason=f"file-backend-only: checks file names, SEARCH_STORE={store}")
    for item in items:
        if "file_backend_only" in item.keywords:
            item.add_marker(skip)
