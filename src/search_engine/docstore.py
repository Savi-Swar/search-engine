"""Disk-backed document store for snippets.

The serving process needs a title and a snippet for each hit, not every
abstract in memory. ``DocStore`` scans the JSONL once, keeps only the byte
offset of each document, and reads a line from a memory map on lookup. On the
2M-document demo corpus that replaces several GB of Python strings with one
integer per document. Documents added or deleted through the live-index
endpoints go into an in-memory overlay.
"""

from __future__ import annotations

import json
import mmap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

Doc = dict[str, str]


class DocStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._offsets: dict[str, int] = {}
        self._overlay: dict[str, Doc] = {}
        self._deleted: set[str] = set()
        with self.path.open("rb") as f:
            pos = 0
            for line in f:
                if line.strip():
                    # The id is the first key build_demo writes; parse the
                    # line only when it is not, to keep the scan cheap.
                    doc_id = _leading_id(line)
                    if doc_id is None:
                        doc_id = json.loads(line)["_id"]
                    self._offsets[doc_id] = pos
                pos += len(line)
        self._file = self.path.open("rb")
        size = self.path.stat().st_size
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ) if size else None

    def _read(self, doc_id: str) -> Doc | None:
        off = self._offsets.get(doc_id)
        if off is None or self._map is None:
            return None
        end = self._map.find(b"\n", off)
        d = json.loads(self._map[off : end if end != -1 else len(self._map)])
        return {"title": d.get("title", ""), "text": d.get("text", "")}

    def get(self, doc_id: str, default: Any = None) -> Any:
        if doc_id in self._overlay:
            return self._overlay[doc_id]
        if doc_id in self._deleted:
            return default
        d = self._read(doc_id)
        return default if d is None else d

    def __getitem__(self, doc_id: str) -> Doc:
        d = self.get(doc_id)
        if d is None:
            raise KeyError(doc_id)
        return d

    def __setitem__(self, doc_id: str, doc: Doc) -> None:
        self._overlay[doc_id] = doc
        self._deleted.discard(doc_id)

    def pop(self, doc_id: str, default: Any = None) -> Any:
        d = self.get(doc_id, default)
        self._overlay.pop(doc_id, None)
        if doc_id in self._offsets:
            self._deleted.add(doc_id)
        return d

    def __contains__(self, doc_id: object) -> bool:
        return isinstance(doc_id, str) and self.get(doc_id) is not None

    def __iter__(self) -> Iterator[str]:
        for k in self._offsets:
            if k not in self._deleted and k not in self._overlay:
                yield k
        yield from self._overlay

    def __len__(self) -> int:
        base = sum(1 for k in self._deleted if k in self._offsets)
        extra = sum(1 for k in self._overlay if k not in self._offsets or k in self._deleted)
        return len(self._offsets) - base + extra

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
        self._file.close()


_PREFIX = b'{"_id": "'


def _leading_id(line: bytes) -> str | None:
    """``abc`` from a line starting ``{"_id": "abc", ...`` with no escapes in the id."""
    if not line.startswith(_PREFIX):
        return None
    end = line.find(b'"', len(_PREFIX))
    if end == -1:
        return None
    raw = line[len(_PREFIX) : end]
    if b"\\" in raw:
        return None
    return raw.decode()
