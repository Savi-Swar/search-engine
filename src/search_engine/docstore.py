"""Disk-backed document store for snippets.

The serving process needs a title and a snippet for each hit, not every
abstract in memory. ``DocStore`` reads a line of the JSONL from a memory map on
lookup, and finds the line through a sidecar file next to it
(``<docs>.ids``): the 64-bit hash of every document id, sorted, with the byte
offset of its line. Both arrays are memory-mapped too, so on the 2M-document
demo corpus the store holds 32 MB of page cache and no per-document Python
objects, where a dict of ids to offsets held several hundred MB of heap.

The sidecar is built on first open (one scan of the file) and rebuilt when the
JSONL's size or modification time no longer match the ones it records. If it
cannot be written next to the file, the same arrays are kept in memory.
Documents added or deleted through the live-index endpoints go into an
in-memory overlay.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

Doc = dict[str, str]

_MAGIC = b"SEDOCID1"
# magic, documents, distinct ids, source size, source mtime_ns
_HEADER = struct.Struct("<8sQQQQ")


def id_hash(doc_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "little")


class DocStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.sidecar = self.path.with_name(self.path.name + ".ids")
        self._overlay: dict[str, Doc] = {}
        self._deleted: set[str] = set()
        self._file = self.path.open("rb")
        size = os.fstat(self._file.fileno()).st_size
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ) if size else None
        self._keys, self._offs, self._distinct = self._open_ids()

    # -- the id sidecar -------------------------------------------------------

    def _source_stamp(self) -> tuple[int, int]:
        st = os.fstat(self._file.fileno())
        return st.st_size, st.st_mtime_ns

    def _open_ids(self) -> tuple[np.ndarray, np.ndarray, int]:
        size, mtime = self._source_stamp()
        if (found := self._map_ids(size, mtime)) is not None:
            return found
        keys, offs, distinct = self._scan()
        try:
            self._write_ids(keys, offs, distinct, size, mtime)
        except OSError:
            return keys, offs, distinct  # read-only directory: keep them in memory
        return self._map_ids(size, mtime) or (keys, offs, distinct)

    def _map_ids(self, size: int, mtime: int) -> tuple[np.ndarray, np.ndarray, int] | None:
        """The sidecar's arrays, mapped, if it matches the JSONL as it is now."""
        try:
            with self.sidecar.open("rb") as f:
                magic, n, distinct, s_size, s_mtime = _HEADER.unpack(f.read(_HEADER.size))
            if magic != _MAGIC or (s_size, s_mtime) != (size, mtime):
                return None
            if n == 0:
                empty = np.zeros(0, dtype="<u8")
                return empty, empty, 0
            keys = np.memmap(self.sidecar, "<u8", "r", _HEADER.size, (n,))
            offs = np.memmap(self.sidecar, "<u8", "r", _HEADER.size + 8 * n, (n,))
            return keys, offs, distinct
        except (OSError, struct.error, ValueError):
            return None

    def _scan(self) -> tuple[np.ndarray, np.ndarray, int]:
        hashes: list[int] = []
        offsets: list[int] = []
        pos = 0
        if self._map is not None:
            m = self._map
            while pos < len(m):
                end = m.find(b"\n", pos)
                end = len(m) if end == -1 else end + 1
                line = m[pos:end]
                if line.strip():
                    hashes.append(id_hash(_line_id(line)))
                    offsets.append(pos)
                pos = end
        keys = np.array(hashes, dtype="<u8")
        offs = np.array(offsets, dtype="<u8")
        # Stable, so lines with the same id stay in file order and a lookup can
        # take the last, as a dict built in file order did.
        order = np.argsort(keys, kind="stable")
        keys, offs = keys[order], offs[order]
        # Distinct ids: one per run of equal hashes, plus the extra distinct ids
        # inside a run (a hash collision). Only runs longer than one line are
        # read again, so this is linear in the lines plus the repeated ones.
        distinct = 0
        if len(keys):
            starts = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
            ends = np.append(starts[1:], len(keys))
            distinct = len(starts)
            for i in np.flatnonzero(ends - starts > 1):
                ids = {self._id_at(int(offs[j])) for j in range(starts[i], ends[i])}
                distinct += len(ids) - 1
        return keys, offs, distinct

    def _write_ids(
        self, keys: np.ndarray, offs: np.ndarray, distinct: int, size: int, mtime: int
    ) -> None:
        tmp = self.sidecar.with_name(f"{self.sidecar.name}.tmp{os.getpid()}")
        try:
            with tmp.open("wb") as f:
                f.write(_HEADER.pack(_MAGIC, len(keys), distinct, size, mtime))
                f.write(keys.astype("<u8").tobytes())
                f.write(offs.astype("<u8").tobytes())
            os.replace(tmp, self.sidecar)
        finally:
            tmp.unlink(missing_ok=True)

    # -- lookups --------------------------------------------------------------

    def _line_at(self, off: int) -> bytes:
        assert self._map is not None
        end = self._map.find(b"\n", off)
        return self._map[off : end if end != -1 else len(self._map)]

    def _id_at(self, off: int) -> str:
        return _line_id(self._line_at(off))

    def _find(self, doc_id: str) -> int | None:
        """Byte offset of the last line with ``doc_id``, if any."""
        if self._map is None or not len(self._keys):
            return None
        h = np.uint64(id_hash(doc_id))
        lo = int(np.searchsorted(self._keys, h, "left"))
        hi = int(np.searchsorted(self._keys, h, "right"))
        for i in range(hi - 1, lo - 1, -1):
            off = int(self._offs[i])
            if self._id_at(off) == doc_id:
                return off
        return None

    def _in_base(self, doc_id: str) -> bool:
        return self._find(doc_id) is not None

    def _read(self, doc_id: str) -> Doc | None:
        off = self._find(doc_id)
        if off is None:
            return None
        d = json.loads(self._line_at(off))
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
        if self._in_base(doc_id):
            self._deleted.add(doc_id)
        return d

    def __contains__(self, doc_id: object) -> bool:
        return isinstance(doc_id, str) and self.get(doc_id) is not None

    def __iter__(self) -> Iterator[str]:
        """Ids in file order, then the overlay's. Scans the whole file."""
        seen: set[str] = set()
        if self._map is not None:
            for off in np.sort(np.asarray(self._offs)):
                i = self._id_at(int(off))
                if i not in seen and i not in self._deleted and i not in self._overlay:
                    seen.add(i)
                    yield i
        yield from self._overlay

    def __len__(self) -> int:
        base = sum(1 for k in self._deleted if self._in_base(k))
        extra = sum(1 for k in self._overlay if k in self._deleted or not self._in_base(k))
        return self._distinct - base + extra

    def close(self) -> None:
        for a in (self._keys, self._offs):
            mm = getattr(a, "_mmap", None)
            if mm is not None:
                mm.close()
        if self._map is not None:
            self._map.close()
        self._file.close()


_PREFIX = b'{"_id": "'


def _line_id(line: bytes) -> str:
    """The ``_id`` of a JSONL line: read from the prefix ``build_demo`` writes,
    parsed as JSON otherwise."""
    if line.startswith(_PREFIX):
        end = line.find(b'"', len(_PREFIX))
        if end != -1:
            raw = line[len(_PREFIX) : end]
            if b"\\" not in raw:
                return raw.decode()
    return json.loads(line)["_id"]
