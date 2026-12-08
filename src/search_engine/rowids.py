"""Row number -> document id, from a file that is memory-mapped, not parsed.

A dense index answers with row numbers; the server needs the document id of
each. For a small index a JSON list is fine. For the demo's two million rows
that list costs a Python string per document for as long as the server runs,
on a machine that is short of memory. ``save_row_ids`` writes the same ids as
one fixed-width array of UTF-8 bytes (a ``.npy``), and ``RowIds`` maps it: the
ids stay in the page cache and only the rows a query returns are decoded.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def save_row_ids(path: str | Path, ids: Sequence[str]) -> None:
    """Write ``ids`` in row order as a ``.npy`` of fixed-width UTF-8 bytes.

    An id may not be empty or end in a NUL byte: the width is padded with NULs
    and reading strips them."""
    raw = [i.encode() for i in ids]
    for i, b in zip(ids, raw, strict=True):
        if not b or b.endswith(b"\0"):
            raise ValueError(f"id {i!r} cannot be stored: empty or ends in NUL")
    width = max((len(b) for b in raw), default=1)
    np.save(Path(path), np.array(raw, dtype=f"S{width}"))


class RowIds:
    """Read side of :func:`save_row_ids`: ``ids[row]`` and ``len(ids)``."""

    def __init__(self, path: str | Path) -> None:
        self._rows = np.load(Path(path), mmap_mode="r")
        if self._rows.ndim != 1 or self._rows.dtype.kind != "S":
            raise ValueError(
                f"{path}: expected a 1-d array of bytes, got {self._rows.dtype} "
                f"with shape {self._rows.shape}"
            )

    def __len__(self) -> int:
        return int(self._rows.shape[0])

    def __getitem__(self, row: int) -> str:
        return bytes(self._rows[row]).decode()


def load_row_ids(path: str | Path) -> RowIds | list[str]:
    """``RowIds`` for a ``.npy``; any other file is read as a JSON list."""
    import json

    p = Path(path)
    if p.suffix == ".npy":
        return RowIds(p)
    return json.loads(p.read_text())
