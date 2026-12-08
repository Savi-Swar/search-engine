"""Where a live index keeps its segments: a directory (the default) or rkv.

:class:`~search_engine.live.LiveIndex` reads and writes through a
:class:`SegmentStore`. A store holds, per index:

- the **manifest** (which segments are live and the next segment number),
  replaced atomically;
- per **segment**, one immutable inverted index and the segment's documents;
- per segment, a growing set of **tombstones** (deleted document ids).

A segment is written before the manifest names it, so a crash in between
leaves an unreferenced segment that opening the index ignores.

:class:`DirectoryStore` is the file layout the live index has always used
(``manifest.json``, ``seg-<n>.idx``, ``seg-<n>.jsonl``, ``seg-<n>.deleted``);
indexes are memory-mapped from their files. :class:`RkvStore` keeps the same
things as keys in an rkv cluster (Savi-Swar/storage-engine), reached with
:mod:`search_engine.rkv`. It is off unless asked for: pass ``store=`` to
``LiveIndex.open`` or set ``SEARCH_STORE=rkv://host:port,host:port``.

rkv layout, under the prefix ``s/<index>/``:

- ``manifest``: the manifest as JSON. One Put replaces it, which rkv applies
  atomically, so no transaction is needed.
- ``seg/<name>/idx/<part>`` and ``seg/<name>/docs/<part>``: the index bytes
  and the documents (JSON lines), cut into parts of at most 512 KiB
  (``<part>`` is 8 decimal digits, so parts scan in order).
- ``head/<name>``: part counts, byte counts and SHA-256 of both, written
  after every part. A segment without a head was never finished.
- ``del/<name>/<hex of the document id>``: one key per tombstone (hex keeps
  the reserved byte pair ``00 00`` out of keys).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

from search_engine import InvertedIndex
from search_engine.rkv import Client

# Why 512 KiB and not more: a storage-engine Raft append carries up to 256
# log entries with no byte cap, and a frame over 256 MiB is refused. A
# follower that fell 256 full parts behind would be sent a batch it drops,
# again and again; at 512 KiB a full batch is 128 MiB. Raise it once
# storage-engine caps appends by bytes.
PART_BYTES = 512 << 10


class SegmentStore(Protocol):
    def read_manifest(self) -> dict[str, Any] | None:
        """The manifest, or None for an index that has never written one."""

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """Replace the manifest atomically."""

    def write_segment(
        self, name: str, index: InvertedIndex, docs: Iterable[tuple[str, str]]
    ) -> None:
        """Save a built index and its ``(id, text)`` documents as segment ``name``."""

    def load_index(self, name: str, k1: float, b: float) -> InvertedIndex: ...

    def read_docs(self, name: str) -> Iterator[tuple[str, str]]:
        """The segment's ``(id, text)`` documents, in the order written."""

    def add_tombstone(self, name: str, doc_id: str) -> None: ...

    def tombstones(self, name: str) -> set[str]: ...

    def delete_segment(self, name: str) -> None:
        """Remove a segment and its tombstones (a missing one is not an error)."""

    def segment_names(self) -> list[str]:
        """Every complete segment in the store, published or not, sorted."""


class DirectoryStore:
    """Segments as files in one directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def read_manifest(self) -> dict[str, Any] | None:
        path = self.directory / "manifest.json"
        if not path.exists():
            return None
        manifest: dict[str, Any] = json.loads(path.read_text())
        return manifest

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        tmp = self.directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest))
        tmp.replace(self.directory / "manifest.json")

    def write_segment(
        self, name: str, index: InvertedIndex, docs: Iterable[tuple[str, str]]
    ) -> None:
        with (self.directory / f"{name}.jsonl").open("w") as f:
            for doc_id, text in docs:
                f.write(json.dumps({"_id": doc_id, "text": text}) + "\n")
        index.save(str(self.directory / f"{name}.idx"))

    def load_index(self, name: str, k1: float, b: float) -> InvertedIndex:
        return InvertedIndex.load(str(self.directory / f"{name}.idx"), k1, b)

    def read_docs(self, name: str) -> Iterator[tuple[str, str]]:
        with (self.directory / f"{name}.jsonl").open() as f:
            for line in f:
                d = json.loads(line)
                yield d["_id"], d["text"]

    def add_tombstone(self, name: str, doc_id: str) -> None:
        with (self.directory / f"{name}.deleted").open("a") as f:
            f.write(doc_id + "\n")

    def tombstones(self, name: str) -> set[str]:
        path = self.directory / f"{name}.deleted"
        return set(path.read_text().split()) if path.exists() else set()

    def delete_segment(self, name: str) -> None:
        for suffix in (".idx", ".jsonl", ".deleted"):
            (self.directory / f"{name}{suffix}").unlink(missing_ok=True)

    def segment_names(self) -> list[str]:
        return sorted(
            p.stem for p in self.directory.glob("*.idx") if p.with_suffix(".jsonl").exists()
        )


def _parts(data: bytes) -> list[bytes]:
    return [data[i : i + PART_BYTES] for i in range(0, len(data), PART_BYTES)]


def _after(prefix: bytes) -> bytes:
    """The smallest key above every key that starts with ``prefix``."""
    return prefix[:-1] + bytes([prefix[-1] + 1])


class RkvStore:
    """Segments as keys in an rkv cluster, under ``s/<index>/``."""

    def __init__(self, client: Client, index: str) -> None:
        if not index or "/" in index or "\x00" in index:
            raise ValueError(f"bad index name {index!r}")
        self.client = client
        self.index = index
        self.prefix = f"s/{index}/".encode()

    def _key(self, *parts: str) -> bytes:
        return self.prefix + "/".join(parts).encode()

    def _scan(self, prefix: bytes, page: int = 256) -> Iterator[tuple[bytes, bytes]]:
        return self.client.scan_all(prefix, _after(prefix), page)

    def read_manifest(self) -> dict[str, Any] | None:
        raw = self.client.get(self._key("manifest"))
        if raw is None:
            return None
        manifest: dict[str, Any] = json.loads(raw)
        return manifest

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self.client.put(self._key("manifest"), json.dumps(manifest).encode())

    def _put_blob(self, name: str, what: str, data: bytes) -> dict[str, Any]:
        parts = _parts(data)
        for i, part in enumerate(parts):
            self.client.put(self._key("seg", name, what, f"{i:08d}"), part)
        return {"parts": len(parts), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def _get_blob(self, name: str, what: str) -> bytes:
        raw = self.client.get(self._key("head", name))
        if raw is None:
            raise FileNotFoundError(f"rkv: no segment {name} in index {self.index}")
        head = json.loads(raw)[what]
        data = b"".join(
            self.client.get(self._key("seg", name, what, f"{i:08d}")) or b""
            for i in range(head["parts"])
        )
        if len(data) != head["bytes"] or hashlib.sha256(data).hexdigest() != head["sha256"]:
            raise OSError(f"rkv: segment {name} {what} does not match its head")
        return data

    def write_segment(
        self, name: str, index: InvertedIndex, docs: Iterable[tuple[str, str]]
    ) -> None:
        lines = "".join(json.dumps({"_id": d, "text": t}) + "\n" for d, t in docs)
        head = {
            "docs": self._put_blob(name, "docs", lines.encode()),
            "idx": self._put_blob(name, "idx", index.to_bytes()),
        }
        self.client.put(self._key("head", name), json.dumps(head).encode())

    def load_index(self, name: str, k1: float, b: float) -> InvertedIndex:
        return InvertedIndex.from_bytes(self._get_blob(name, "idx"), k1, b)

    def read_docs(self, name: str) -> Iterator[tuple[str, str]]:
        for line in self._get_blob(name, "docs").decode().splitlines():
            d = json.loads(line)
            yield d["_id"], d["text"]

    def add_tombstone(self, name: str, doc_id: str) -> None:
        self.client.put(self._key("del", name, doc_id.encode().hex()), b"")

    def tombstones(self, name: str) -> set[str]:
        prefix = self._key("del", name, "")
        return {bytes.fromhex(k[len(prefix) :].decode()).decode() for k, _ in self._scan(prefix)}

    def delete_segment(self, name: str) -> None:
        # The head goes first, so a half-deleted segment reads as unfinished.
        # Parts are up to PART_BYTES each: list them a few at a time.
        self.client.delete(self._key("head", name))
        for prefix, page in ((self._key("seg", name, ""), 4), (self._key("del", name, ""), 256)):
            for k, _ in list(self._scan(prefix, page)):
                self.client.delete(k)

    def segment_names(self) -> list[str]:
        prefix = self._key("head", "")
        return sorted(k[len(prefix) :].decode() for k, _ in self._scan(prefix))


def index_name(directory: str | Path) -> str:
    """A stable rkv index name for a live-index directory: the same path
    reopens the same index, and two paths on one machine never share one.

    The name is a hash of the resolved path and nothing else, which has two
    consequences. Deleting the directory does not delete the index: a new live
    index at the same path opens the old manifest and segments. And two
    machines that use the same path against one cluster share one index, with
    nothing to stop both from writing (each would write ``manifest`` and reuse
    segment numbers). One writer per index is the caller's job."""
    return hashlib.sha256(str(Path(directory).resolve()).encode()).hexdigest()[:24]


def store_for(directory: str | Path, url: str | None = None) -> SegmentStore:
    """The store for a live index at ``directory``: files there, unless ``url``
    (default: the ``SEARCH_STORE`` environment variable) is
    ``rkv://host:port[,host:port...]``."""
    url = os.environ.get("SEARCH_STORE", "") if url is None else url
    if not url or url == "dir":
        return DirectoryStore(directory)
    if not url.startswith("rkv://") or not url[6:]:
        raise ValueError(f"SEARCH_STORE: expected 'dir' or 'rkv://host:port,...', got {url!r}")
    return RkvStore(Client(url[6:].split(",")), index_name(directory))
