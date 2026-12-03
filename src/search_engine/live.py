"""A live (incrementally updatable) lexical index built from immutable segments.

Documents added through :meth:`LiveIndex.add` sit in a pending buffer until
:meth:`LiveIndex.refresh` turns the buffer into a new immutable segment (one
Rust ``InvertedIndex`` plus the segment's documents as JSONL, so segments can be
merged later). Searches fan out over all segments, each scored with the global
collection statistics (total documents, total length, per-term document
frequency summed over segments), so a score is the same number it would be in a
single index over the whole collection. Deletes are tombstones in the segment
holding the document; a re-add of an existing id deletes the old copy first.
:meth:`LiveIndex.merge` rewrites all segments into one, dropping tombstoned
documents.

Freshness is the refresh interval: a document is visible to the next search
after the refresh that follows its add. The directory layout is
``seg-<n>.idx``, ``seg-<n>.jsonl``, ``seg-<n>.deleted`` (one id per line) and
``manifest.json``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from search_engine import InvertedIndex


@dataclass
class Segment:
    name: str
    index: InvertedIndex
    live_docs: int

    def total_len(self) -> int:
        return self.index.total_len


@dataclass
class LiveIndex:
    directory: Path
    k1: float = 0.9
    b: float = 0.4
    segments: list[Segment] = field(default_factory=list)
    pending: dict[str, str] = field(default_factory=dict)
    _where: dict[str, str] = field(default_factory=dict)  # doc id -> segment name
    _next: int = 0

    @classmethod
    def open(cls, directory: str | Path, k1: float = 0.9, b: float = 0.4) -> LiveIndex:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        li = cls(d, k1, b)
        manifest = d / "manifest.json"
        if manifest.exists():
            m = json.loads(manifest.read_text())
            li._next = m["next"]
            for name in m["segments"]:
                li._load_segment(name)
        return li

    def _load_segment(self, name: str) -> None:
        ix = InvertedIndex.load(str(self.directory / f"{name}.idx"), self.k1, self.b)
        deleted_path = self.directory / f"{name}.deleted"
        deleted = set(deleted_path.read_text().split()) if deleted_path.exists() else set()
        with (self.directory / f"{name}.jsonl").open() as f:
            for line in f:
                doc_id = json.loads(line)["_id"]
                if doc_id in deleted:
                    ix.delete(doc_id)
                else:
                    self._where[doc_id] = name
        self.segments.append(Segment(name, ix, ix.num_docs - ix.num_deleted))

    def _write_manifest(self) -> None:
        payload = {"next": self._next, "segments": [s.name for s in self.segments]}
        tmp = self.directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(payload))
        tmp.replace(self.directory / "manifest.json")

    # -- writes -----------------------------------------------------------

    def add(self, doc_id: str, text: str) -> None:
        """Buffer a document; visible after the next refresh. Replaces an
        existing document with the same id."""
        if doc_id in self._where:
            self.delete(doc_id)
        self.pending[doc_id] = text

    def delete(self, doc_id: str) -> bool:
        if self.pending.pop(doc_id, None) is not None:
            return True
        name = self._where.pop(doc_id, None)
        if name is None:
            return False
        seg = next(s for s in self.segments if s.name == name)
        if seg.index.delete(doc_id):
            seg.live_docs -= 1
            with (self.directory / f"{name}.deleted").open("a") as f:
                f.write(doc_id + "\n")
        return True

    def refresh(self) -> float:
        """Turn the pending buffer into a segment. Returns seconds taken (0 if
        nothing was pending)."""
        if not self.pending:
            return 0.0
        t0 = time.perf_counter()
        name = f"seg-{self._next:06d}"
        self._next += 1
        ix = InvertedIndex(self.k1, self.b)
        with (self.directory / f"{name}.jsonl").open("w") as f:
            for doc_id, text in self.pending.items():
                ix.add(doc_id, text)
                f.write(json.dumps({"_id": doc_id, "text": text}) + "\n")
        ix.build()
        ix.save(str(self.directory / f"{name}.idx"))
        for doc_id in self.pending:
            self._where[doc_id] = name
        self.segments.append(Segment(name, ix, len(self.pending)))
        self.pending = {}
        self._write_manifest()
        return time.perf_counter() - t0

    def merge(self) -> float:
        """Rewrite every segment (and the pending buffer) into one segment
        without tombstoned documents. Returns seconds taken."""
        t0 = time.perf_counter()
        docs: dict[str, str] = {}
        for seg in self.segments:
            with (self.directory / f"{seg.name}.jsonl").open() as f:
                for line in f:
                    d = json.loads(line)
                    if not seg.index.is_deleted(d["_id"]):
                        docs[d["_id"]] = d["text"]
        docs.update(self.pending)
        old = [s.name for s in self.segments]
        self.segments = []
        self._where = {}
        self.pending = docs
        self.refresh()
        for name in old:
            for suffix in (".idx", ".jsonl", ".deleted"):
                (self.directory / f"{name}{suffix}").unlink(missing_ok=True)
        self._write_manifest()
        return time.perf_counter() - t0

    # -- reads ------------------------------------------------------------

    @property
    def num_docs(self) -> int:
        return sum(s.live_docs for s in self.segments)

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._where or doc_id in self.pending

    def global_stats(self, query: str) -> tuple[int, int, dict[str, int]]:
        """Collection statistics over live documents in all segments. Document
        lengths of tombstoned documents still count in ``total_len`` until a
        merge, as in Lucene."""
        df: dict[str, int] = {}
        for seg in self.segments:
            for t, n in seg.index.term_stats(query):
                df[t] = df.get(t, 0) + n
        return (
            sum(s.index.num_docs for s in self.segments),
            sum(s.total_len() for s in self.segments),
            df,
        )

    def search(
        self, query: str, k: int = 10, stats: tuple[int, int, dict[str, int]] | None = None
    ) -> list[tuple[str, float]]:
        """Top-k over all segments. ``stats`` overrides the collection
        statistics (a coordinator passes the statistics of the whole corpus)."""
        if not self.segments:
            return []
        stats = stats or self.global_stats(query)
        hits: list[tuple[str, float]] = []
        for seg in self.segments:
            hits.extend(seg.index.search(query, k, stats))
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:k]
