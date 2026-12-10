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
after the refresh that follows its add. Segments, tombstones and the manifest
live in a :class:`~search_engine.segment_store.SegmentStore`. The default is
the index's directory: ``seg-<n>.idx``, ``seg-<n>.jsonl``, ``seg-<n>.deleted``
(one id per line) and ``manifest.json``. ``SEARCH_STORE=rkv://host:port,...``
(or ``store=``) keeps them in an rkv cluster instead.

A live index can sit on top of a prebuilt index (``base``), such as the
2M-document demo build: the base is a read-only first segment whose deletes go
to ``base.deleted`` in the live directory, and a merge rewrites only the
segments added since. That is how the demo picks up new arXiv papers from the
crawler (``search_engine.crawl``) without rebuilding the whole corpus.

Writes (add, delete, refresh, merge) take one lock, so writers on different
threads (the server's thread pool and the crawler) run one at a time: an add
or delete waits for a refresh or merge in progress instead of changing the
buffer it is writing out. Searches do not wait for writes: a search reads the
segment list, which a write replaces in one assignment, and each segment's
deletes as they stood when the search started (a delete never waits for a
search either; see ``InvertedIndex.delete``).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.segment_store import SegmentStore, store_for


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
    base: Segment | None = None
    # Where the segments live. None: ``store_for(directory)``, which reads
    # SEARCH_STORE; a store that is passed in is used as it is, and the
    # environment is not looked at.
    store: SegmentStore | None = None
    # Held by every write; reentrant because add deletes an older copy.
    _write_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.store is None:
            self.store = store_for(self.directory)

    @classmethod
    def open(
        cls,
        directory: str | Path,
        k1: float = 0.9,
        b: float = 0.4,
        base: str | Path | None = None,
        store: SegmentStore | None = None,
    ) -> LiveIndex:
        """Open (or create) the live index at ``directory``. ``store`` says
        where its segments live; the default is ``store_for(directory)``: the
        directory itself unless ``SEARCH_STORE`` names an rkv cluster. The
        ``base`` index is always a file."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        li = cls(d, k1, b, store=store)
        if base is not None:
            ix = InvertedIndex.load(str(base), k1, b)
            for doc_id in li.store.tombstones("base"):
                ix.delete(doc_id)
            li.base = Segment("base", ix, ix.num_docs - ix.num_deleted)
            li.segments.append(li.base)
        m = li.store.read_manifest()
        if m is not None:
            li._next = m["next"]
            for name in m["segments"]:
                li._load_segment(name)
        return li

    def _load_segment(self, name: str) -> None:
        ix = self.store.load_index(name, self.k1, self.b)
        deleted = self.store.tombstones(name)
        for doc_id, _ in self.store.read_docs(name):
            if doc_id in deleted:
                ix.delete(doc_id)
            else:
                self._where[doc_id] = name
        self.segments.append(Segment(name, ix, ix.num_docs - ix.num_deleted))

    def _write_manifest(self) -> None:
        names = [s.name for s in self.segments if s is not self.base]
        self.store.write_manifest({"next": self._next, "segments": names})

    # -- writes -----------------------------------------------------------

    def add(self, doc_id: str, text: str) -> None:
        """Buffer a document; visible after the next refresh. Replaces an
        existing document with the same id."""
        with self._write_lock:
            if doc_id in self._where or self._in_base(doc_id):
                self.delete(doc_id)
            self.pending[doc_id] = text

    def _in_base(self, doc_id: str) -> bool:
        return (
            self.base is not None
            and self.base.index.contains(doc_id)
            and not self.base.index.is_deleted(doc_id)
        )

    def delete(self, doc_id: str) -> bool:
        with self._write_lock:
            return self._delete(doc_id)

    def _delete(self, doc_id: str) -> bool:
        if self.pending.pop(doc_id, None) is not None:
            return True
        name = self._where.get(doc_id)
        if name is None:
            if not self._in_base(doc_id):
                return False
            name = "base"
        seg = self.base if name == "base" else next(s for s in self.segments if s.name == name)
        assert seg is not None
        # The store first, memory second. A store can fail (a network one
        # gives up after its deadline, and the write may or may not have been
        # applied): then the caller gets the error and this index still has
        # the document, so a retry does the whole delete again. The other
        # order would hide the document now and bring it back at the next
        # open.
        self.store.add_tombstone(name, doc_id)
        # Memory last, and the id is forgotten only after the segment has
        # marked it: if anything fails before then, a retry still finds the
        # document and does the whole delete again.
        if seg.index.delete(doc_id):
            seg.live_docs -= 1
        self._where.pop(doc_id, None)
        return True

    def _write_segment(self, docs: dict[str, str]) -> Segment:
        """Build and save a segment from ``docs`` without touching the live
        state; the caller publishes it."""
        name = f"seg-{self._next:06d}"
        self._next += 1
        ix = InvertedIndex(self.k1, self.b)
        for doc_id, text in docs.items():
            ix.add(doc_id, text)
        ix.build()
        self.store.write_segment(name, ix, docs.items())
        return Segment(name, ix, len(docs))

    def refresh(self) -> float:
        """Turn the pending buffer into a segment. Returns seconds taken (0 if
        nothing was pending). A crash between saving the segment and writing
        the manifest leaves an unreferenced segment that ``open`` ignores."""
        with self._write_lock:
            return self._refresh()

    def _refresh(self) -> float:
        if not self.pending:
            return 0.0
        t0 = time.perf_counter()
        docs = self.pending
        seg = self._write_segment(docs)
        for doc_id in docs:
            self._where[doc_id] = seg.name
        # One list assignment publishes the segment: a concurrent search sees
        # either the old list or the new one, never a partial one.
        self.segments = [*self.segments, seg]
        self.pending = {}
        self._write_manifest()
        return time.perf_counter() - t0

    def merge(self) -> float:
        """Rewrite every segment (and the pending buffer) into one segment
        without tombstoned documents. Returns seconds taken. The merged segment
        is built first and published with one assignment, so searches during a
        merge keep seeing the old segments rather than an empty index."""
        with self._write_lock:
            return self._merge()

    def _merge(self) -> float:
        t0 = time.perf_counter()
        old_segments = [s for s in self.segments if s is not self.base]
        docs: dict[str, str] = {}
        for seg in old_segments:
            for doc_id, text in self.store.read_docs(seg.name):
                if not seg.index.is_deleted(doc_id):
                    docs[doc_id] = text
        docs.update(self.pending)
        merged = self._write_segment(docs)
        self.segments = [self.base, merged] if self.base is not None else [merged]
        self._where = dict.fromkeys(docs, merged.name)
        self.pending = {}
        self._write_manifest()
        for seg in old_segments:
            self.store.delete_segment(seg.name)
        return time.perf_counter() - t0

    # -- reads ------------------------------------------------------------

    @property
    def num_docs(self) -> int:
        return sum(s.live_docs for s in self.segments)

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._where or doc_id in self.pending or self._in_base(doc_id)

    def global_stats(
        self, query: str, segments: list[Segment] | None = None
    ) -> tuple[int, int, dict[str, int]]:
        """Collection statistics over live documents in all segments. Document
        lengths of tombstoned documents still count in ``total_len`` until a
        merge, as in Lucene."""
        segments = self.segments if segments is None else segments
        df: dict[str, int] = {}
        for seg in segments:
            for t, n in seg.index.term_stats(query):
                df[t] = df.get(t, 0) + n
        return (
            sum(s.index.num_docs for s in segments),
            sum(s.total_len() for s in segments),
            df,
        )

    def search(
        self, query: str, k: int = 10, stats: tuple[int, int, dict[str, int]] | None = None
    ) -> list[tuple[str, float]]:
        """Top-k over all segments. ``stats`` overrides the collection
        statistics (a coordinator passes the statistics of the whole corpus)."""
        segments = self.segments  # one consistent view for this query
        if not segments:
            return []
        stats = stats or self.global_stats(query, segments)
        hits: list[tuple[str, float]] = []
        for seg in segments:
            hits.extend(seg.index.search(query, k, stats))
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:k]
