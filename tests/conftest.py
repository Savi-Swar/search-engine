import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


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
