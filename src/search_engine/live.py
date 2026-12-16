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

One writer per directory: every ``LiveIndex`` on a directory store takes an
exclusive ``flock`` on ``LOCK`` in its directory for as long as it is open (until :meth:`close`, the
end of a ``with`` block, or garbage collection). A second ``LiveIndex`` on the
same directory, in another process or in the same one, fails at once with
:class:`LiveIndexLocked` instead of writing segments the first one does not
know about. ``open`` also refuses a directory whose manifest names segments
that are not in the store (:class:`LiveIndexDamaged`), so damage shows when
the index is opened rather than as a failed search later. An index in an
rkv cluster takes no lock: two writers on one cluster prefix are not guarded
against.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import secrets
import threading
import time
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from search_engine import InvertedIndex
from search_engine.segment_store import DirectoryStore, SegmentStore, store_for

LOCK_NAME = "LOCK"
# Display fields (title, text) of documents added to the live index, one JSON
# line per document, appended while the directory's lock is held, so a
# restarted server can show crawled papers with their titles and snippets.
DOC_LOG_NAME = "crawl_docs.jsonl"

log = logging.getLogger(__name__)


class LiveIndexLocked(RuntimeError):
    """Another ``LiveIndex`` (in this process or another) has the directory open."""


class LiveIndexClosed(RuntimeError):
    """A write to a ``LiveIndex`` after :meth:`LiveIndex.close`."""


class LiveIndexDamaged(RuntimeError):
    """The manifest names segments that are missing from the store."""


def _take_writer_lock(directory: Path) -> IO[str]:
    """An exclusive, non-blocking ``flock`` on ``directory/LOCK``, holding the
    holder's pid. ``flock`` belongs to the open file, so a second open of the
    same file conflicts even inside one process."""
    f = (directory / LOCK_NAME).open("a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        holder = f.read().strip() or "unknown"
        f.close()
        raise LiveIndexLocked(
            f"{directory} is already open for writing (pid {holder}); one LiveIndex per "
            "directory: close the other one first, or share it within the process"
        ) from None
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def _release(f: IO[str] | None) -> None:
    if f is not None and not f.closed:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def check_manifest(directory: str | Path, store: SegmentStore | None = None) -> None:
    """Raise :class:`LiveIndexDamaged` if the manifest at ``directory`` names a
    segment the store does not have. Reads only names; takes no lock."""
    store = store if store is not None else store_for(Path(directory))
    m = store.read_manifest()
    if m is None:
        return
    have = set(store.segment_names())
    missing = [n for n in m["segments"] if n not in have]
    if missing:
        raise LiveIndexDamaged(
            f"{directory}: the manifest lists {len(missing)} segment(s) whose files are "
            f"missing ({', '.join(missing)}); refusing to open a damaged live index"
        )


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
    # Changes whenever the collection statistics can (a refresh or a merge
    # publishes segments); odd while a publish is under way, a seqlock that
    # term_doc_freqs reads around its snapshot. Deletes leave it alone: the
    # statistics count tombstoned documents until a merge, as in Lucene.
    generation: int = 0
    # Drawn at construction, so a reopened index (a restarted shard) never
    # repeats a token an earlier instance handed out: see ``token``.
    epoch: str = field(default_factory=lambda: secrets.token_hex(8))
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
    # The open LOCK file; see the module docstring.
    _lock_file: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.store is None:
            self.store = store_for(self.directory)
        if isinstance(self.store, DirectoryStore):
            self._lock_file = _take_writer_lock(self.directory)
            # Dropping the index drops the open file, and closing it releases
            # the flock; the finalizer only makes that explicit.
            weakref.finalize(self, _release, self._lock_file)

    def close(self) -> None:
        """Release the directory for another writer. Writes after this raise
        :class:`LiveIndexClosed`; searches still work. Waits for a write in
        progress (it holds the write lock), so the directory is never handed
        to another writer while this one is still writing to it."""
        with self._write_lock:
            _release(self._lock_file)

    @contextmanager
    def _writing(self) -> Iterator[None]:
        with self._write_lock:
            if self._lock_file is not None and self._lock_file.closed:
                raise LiveIndexClosed(
                    f"{self.directory}: this LiveIndex was closed; another writer may hold "
                    "the directory now, so open it again to write"
                )
            yield

    def __enter__(self) -> LiveIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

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
        li = cls(d, k1, b, store=store)
        try:
            check_manifest(d, li.store)
            li._load(base)
        except BaseException:
            li.close()
            raise
        return li

    def _load(self, base: str | Path | None) -> None:
        if base is not None:
            ix = InvertedIndex.load(str(base), self.k1, self.b)
            for doc_id in self.store.tombstones("base"):
                ix.delete(doc_id)
            self.base = Segment("base", ix, ix.num_docs - ix.num_deleted)
            self.segments.append(self.base)
        m = self.store.read_manifest()
        if m is not None:
            self._next = m["next"]
            for name in m["segments"]:
                self._load_segment(name)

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
        with self._writing():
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
        with self._writing():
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
        with self._writing():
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
        self.generation += 1
        self.segments = [*self.segments, seg]
        self.generation += 1
        self.pending = {}
        self._write_manifest()
        return time.perf_counter() - t0

    def merge(self) -> float:
        """Rewrite every segment (and the pending buffer) into one segment
        without tombstoned documents. Returns seconds taken. The merged segment
        is built first and published with one assignment, so searches during a
        merge keep seeing the old segments rather than an empty index."""
        with self._writing():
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
        self.generation += 1
        self.segments = [self.base, merged] if self.base is not None else [merged]
        self.generation += 1
        self._where = dict.fromkeys(docs, merged.name)
        self.pending = {}
        self._write_manifest()
        for seg in old_segments:
            self.store.delete_segment(seg.name)
        self._compact_doc_log()
        return time.perf_counter() - t0

    # -- display fields ---------------------------------------------------

    @property
    def _doc_log(self) -> Path | None:
        # Only a directory store has the lock that makes appends safe.
        return self.directory / DOC_LOG_NAME if self._lock_file is not None else None

    def record_docs(self, docs: Mapping[str, Mapping[str, str]]) -> None:
        """Append ``{doc id: {"title": ..., "text": ...}}`` to the directory's
        doc log, so a restarted server can show these documents. Holds the
        write lock (and raises :class:`LiveIndexClosed` once closed); does
        nothing on an rkv store, which has no directory lock."""
        path = self._doc_log
        if path is None or not docs:
            return
        lines = "".join(
            json.dumps({"_id": doc_id, **dict(d)}, ensure_ascii=False) + "\n"
            for doc_id, d in docs.items()
        )
        with self._writing(), path.open("a+b") as f:
            # A crash mid-append leaves a last line without its newline; end it
            # first, so the torn line stays one bad line instead of swallowing
            # the next record.
            if f.seek(0, os.SEEK_END) > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(lines.encode())
            f.flush()

    def read_doc_log(self) -> dict[str, dict[str, str]]:
        """Display fields from the doc log for documents live in this index;
        the last line for an id wins. A line that does not parse (a crash
        mid-append) is skipped with a warning rather than failing the load."""
        path = self._doc_log
        if path is None or not path.exists():
            return {}
        out: dict[str, dict[str, str]] = {}
        skipped = 0
        with path.open("rb") as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                    doc_id = rec.pop("_id")
                except (ValueError, KeyError, AttributeError, TypeError):
                    skipped += 1
                    continue
                if doc_id in self._where:
                    out[doc_id] = rec
        if skipped:
            log.warning(
                "%s: skipped %d unreadable line(s) in %s", self.directory, skipped, DOC_LOG_NAME
            )
        return out

    def _compact_doc_log(self) -> None:
        """Rewrite the doc log to the documents still live; called by merge,
        under the write lock."""
        path = self._doc_log
        if path is None or not path.exists():
            return
        keep = self.read_doc_log()
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for doc_id, rec in keep.items():
                f.write(json.dumps({"_id": doc_id, **rec}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # a power loss must not leave an empty log
        tmp.replace(path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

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

    def token(self, generation: int | None = None) -> str:
        """This instance's epoch and a generation (the current one by
        default): equal tokens mean equal collection statistics."""
        return f"{self.epoch}.{self.generation if generation is None else generation}"

    def term_doc_freqs(self, terms: list[str]) -> tuple[str, int, int, list[int]]:
        """``(token, documents, total length, document frequencies)`` of
        already-analyzed ``terms`` over one consistent set of segments, the
        token naming the generation those segments were published at."""
        while True:
            gen = self.generation
            segments = self.segments
            if gen % 2 == 0 and self.generation == gen:
                break
            time.sleep(0)
        dfs = [0] * len(terms)
        for seg in segments:
            for i, n in enumerate(seg.index.doc_freqs(terms)):
                dfs[i] += n
        return (
            self.token(gen),
            sum(s.index.num_docs for s in segments),
            sum(s.total_len() for s in segments),
            dfs,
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
