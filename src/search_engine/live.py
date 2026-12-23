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

Merges never block searches, and policy merges and the first rounds of
:meth:`LiveIndex.merge` do not block writes either; the last round of
``merge()``, run only when writes kept arriving through its first rounds,
holds the write lock throughout, so writes wait for it. A merge round picks
its input segments under the write lock, builds the merged segment from them
outside it (the index is built with the GIL released,
``InvertedIndex.from_docs``), and takes the lock again only to publish:
anything that happened to the inputs meanwhile is carried over (a document
deleted from, or replaced in, an input during the build is tombstoned in the
merged segment), and segments that refreshes added meanwhile stay. One merge
runs at a time. With a merge policy (:class:`TieredMergePolicy`,
:meth:`LiveIndex.start_merging`) a background thread merges segments of
similar size after each refresh that adds one, so a merge's cost follows the
recent write volume, not everything ever added.
:class:`RefreshTimer` refreshes on a fixed delay.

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

Writes (add, delete, refresh, a merge's choice and publish) take one lock, so
writers on different threads (the server's thread pool and the crawler) run
one at a time: an add or delete waits for a refresh in progress instead of
changing the buffer it is writing out. A merge's build does not hold it.
Searches do not wait for writes: a search reads the segment list, which a
write replaces in one assignment, and each segment's deletes as they stood
when the search started (a delete never waits for a search either; see
``InvertedIndex.delete``).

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
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from search_engine import InvertedIndex
from search_engine.segment_store import DirectoryStore, SegmentStore, store_for

LOCK_NAME = "LOCK"
# merge() builds outside the write lock; writes that keep arriving can leave
# more than one segment after a round, so it tries this many rounds and then
# finishes the last one under the lock, to return with everything in one.
MERGE_ROUNDS = 3
# A policy merge rewrites the doc log only once it has doubled since the last
# rewrite (and is at least this big): the rewrite reads the whole log under the
# write lock, which a merge of recent segments should not pay every time.
DOC_LOG_COMPACT_MIN_BYTES = 1 << 20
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


@dataclass(frozen=True)
class TieredMergePolicy:
    """Merge only segments of similar size: Lucene's TieredMergePolicy idea,
    simplified.

    A segment's size is its document count including tombstoned documents
    (what a merge reads and rebuilds). Sizes fall into tiers by powers of
    ``segments_per_tier`` above ``floor_docs``: tier 0 is below
    ``floor_docs * segments_per_tier`` documents, tier 1 below that times
    ``segments_per_tier``, and so on (segments under the floor count as the
    floor, as Lucene's ``floorSegmentMB`` does, so tiny refreshes are merged in
    groups instead of one by one). When a tier holds ``segments_per_tier``
    segments, its smallest ``segments_per_tier`` are merged, as many as fit in
    ``max_merge_docs``; the result lands about one tier up. A segment over half
    of ``max_merge_docs`` is finished and never merged again, so no merge
    reads more than ``max_merge_docs`` documents however much has been added,
    and a merge of tier t follows about ``floor_docs * segments_per_tier**(t+1)``
    documents of writes. The policy only sees the segments it is given;
    :class:`LiveIndex` never gives it the base.

    Simplified from Lucene: no scoring of candidate merges by skew, no
    reclaiming of deletes (a finished segment keeps its tombstones), and sizes
    are document counts, not bytes."""

    segments_per_tier: int = 10
    floor_docs: int = 10
    max_merge_docs: int = 100_000

    def __post_init__(self) -> None:
        if self.segments_per_tier < 2 or self.floor_docs < 1 or self.max_merge_docs < 2:
            raise ValueError(f"bad merge policy {self}")

    @staticmethod
    def size(seg: Segment) -> int:
        return seg.index.num_docs

    def tier(self, docs: int) -> int:
        t, bound = 0, self.floor_docs * self.segments_per_tier
        while docs >= bound:
            t += 1
            bound *= self.segments_per_tier
        return t

    def select(self, segments: list[Segment]) -> list[Segment] | None:
        """The segments to merge next, in their order in ``segments``, or
        None. The lowest tier with enough segments goes first."""
        tiers: dict[int, list[Segment]] = {}
        for seg in segments:
            if self.size(seg) <= self.max_merge_docs // 2:
                tiers.setdefault(self.tier(self.size(seg)), []).append(seg)
        for t in sorted(tiers):
            group = tiers[t]
            if len(group) < self.segments_per_tier:
                continue
            chosen: set[str] = set()
            total = 0
            # smallest first; sorted() is stable, so older first among equals
            for seg in sorted(group, key=self.size)[: self.segments_per_tier]:
                if total + self.size(seg) > self.max_merge_docs:
                    break
                chosen.add(seg.name)
                total += self.size(seg)
            if len(chosen) >= 2:
                return [s for s in segments if s.name in chosen]
        return None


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
    # One merge at a time, from its choice of inputs to its publish. Taken
    # before the write lock, never while holding it.
    _merge_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    # Set by close(): a merge stops at its next checkpoint.
    _closing: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False, compare=False
    )
    # Background merges (start_merging); None while off.
    merge_policy: TieredMergePolicy | None = field(default=None, init=False, compare=False)
    _merger: threading.Thread | None = field(default=None, init=False, repr=False, compare=False)
    _merge_wake: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False, compare=False
    )
    _merge_stop: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False, compare=False
    )
    merges: int = field(default=0, init=False, compare=False)
    merge_errors: int = field(default=0, init=False, compare=False)
    # The last merges: inputs, documents read, carried tombstones, seconds.
    merge_log: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=256), init=False, repr=False, compare=False
    )
    _doc_log_compacted_bytes: int = field(default=0, init=False, repr=False, compare=False)
    # Ids record_docs wrote while a merge is under way (None otherwise): the
    # merge's doc-log rewrite keeps their lines even if their add has not
    # been refreshed yet, or has not happened yet.
    _recorded_since: set[str] | None = field(default=None, init=False, repr=False, compare=False)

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
        :class:`LiveIndexClosed`; searches still work. Stops background merges
        and waits for a write in progress, a merge included (it stops at its
        next checkpoint, or publishes if it is past the last one), so the
        directory is never handed to another writer while this one is still
        writing to it."""
        self._closing.set()
        self.stop_merging()
        with self._merge_lock, self._write_lock:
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

    def _write_manifest(self, segments: list[Segment] | None = None) -> None:
        segments = self.segments if segments is None else segments
        names = [s.name for s in segments if s is not self.base]
        self.store.write_manifest({"next": self._next, "segments": names})

    def _new_name(self) -> str:
        """The next segment name; under the write lock."""
        name = f"seg-{self._next:06d}"
        self._next += 1
        return name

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

    def _write_segment(self, docs: dict[str, str], name: str | None = None) -> Segment:
        """Build and save a segment from ``docs`` without touching the live
        state; the caller publishes it. Without ``name`` it takes the next
        one, which needs the write lock; a merge reserves its name under the
        lock and builds here without it. The build releases the GIL."""
        if name is None:
            name = self._new_name()
        ix = InvertedIndex.from_docs(list(docs), list(docs.values()), self.k1, self.b)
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
        if self._merger is not None:
            self._merge_wake.set()  # a new segment: the policy may want a merge
        return time.perf_counter() - t0

    def merge(self) -> float:
        """Rewrite every segment (and the pending buffer) into one segment
        without tombstoned documents. Returns seconds taken. The merged segment
        is built outside the write lock and published with one assignment, so
        searches during a merge keep seeing the old segments rather than an
        empty index, and writes go on. Writes that land during the build stay
        (see :meth:`_merge_round`); if they leave more than one segment, the
        merge goes again, and after ``MERGE_ROUNDS`` rounds it finishes under
        the write lock, so it returns with everything in one segment."""
        t0 = time.perf_counter()
        with self._merge_lock, self._tracking_recorded():
            for _ in range(MERGE_ROUNDS):
                if self._merge_round(self._everything, fold_pending=True, compact=True) is None:
                    break
                if self._merged_into_one():
                    break
            else:
                with self._writing():
                    self._merge_round(self._everything, fold_pending=True, compact=True)
        return time.perf_counter() - t0

    @staticmethod
    def _everything(segments: list[Segment]) -> list[Segment]:
        return segments

    def _merged_into_one(self) -> bool:
        with self._write_lock:
            return not self.pending and sum(s is not self.base for s in self.segments) <= 1

    def maybe_merge(self) -> bool:
        """One merge the policy asks for, if any; True if one ran. Waits for a
        merge in progress first."""
        policy = self.merge_policy
        if policy is None:
            return False
        with self._merge_lock, self._tracking_recorded():
            return self._merge_round(policy.select, fold_pending=False, compact=False) is not None

    @contextmanager
    def _tracking_recorded(self) -> Iterator[None]:
        """Collect the ids record_docs writes from here on (see
        ``_recorded_since``); the caller holds ``_merge_lock``."""
        with self._write_lock:
            self._recorded_since = set()
        try:
            yield
        finally:
            with self._write_lock:
                self._recorded_since = None

    def _check_open_for_merge(self) -> None:
        if self._closing.is_set():
            raise LiveIndexClosed(f"{self.directory}: closed during a merge")

    def _merge_round(
        self,
        choose: Callable[[list[Segment]], list[Segment] | None],
        *,
        fold_pending: bool,
        compact: bool,
    ) -> dict[str, Any] | None:
        """One merge of the segments ``choose`` picks from the crawled ones
        (never the base). The caller holds ``_merge_lock``. Returns its log
        entry, or None if there was nothing to merge.

        1. Under the write lock: fold the pending buffer into a segment (if
           asked), choose the inputs, reserve the merged segment's name and
           write the manifest, so the reserved number is never handed out
           again, even after a crash.
        2. Without the lock: read the inputs' live documents and build and
           save the merged segment (the build releases the GIL).
        3. Under the lock: publish (``_publish_merge``)."""
        t0 = time.perf_counter()
        with self._writing():
            self._check_open_for_merge()
            if fold_pending:
                self._refresh()
            inputs = choose([s for s in self.segments if s is not self.base])
            if not inputs:
                return None
            name = self._new_name()
            self._write_manifest()
        source: dict[str, str] = {}  # doc id -> the input it was read from
        docs: dict[str, str] = {}
        for seg in inputs:
            self._check_open_for_merge()
            for doc_id, text in self.store.read_docs(seg.name):
                if not seg.index.is_deleted(doc_id):
                    docs[doc_id] = text
                    source[doc_id] = seg.name
        self._check_open_for_merge()
        merged = self._write_segment(docs, name)
        t_built = time.perf_counter()
        with self._writing():
            carried = self._publish_merge(inputs, merged, source)
            if compact or self._doc_log_grew():
                self._compact_doc_log()
        entry = {
            "segment": name,
            "inputs": [s.name for s in inputs],
            "input_docs": sum(s.index.num_docs for s in inputs),
            "docs": len(docs),
            "carried": carried,
            "build_s": t_built - t0,
            "seconds": time.perf_counter() - t0,
        }
        self.merges += 1
        self.merge_log.append(entry)
        return entry

    def _publish_merge(self, inputs: list[Segment], merged: Segment, source: dict[str, str]) -> int:
        """Swap ``merged`` in for ``inputs``; under the write lock. Returns the
        number of carried tombstones.

        A document read from an input is live now only if the index still
        places it in that input; otherwise it was deleted or replaced during
        the build and is tombstoned in the merged segment. Segments published
        meanwhile keep their place. Order, for crash safety: the carried
        tombstones, then the manifest naming the merged segment, then the
        in-memory publish (between two generation bumps), and only then the
        inputs are deleted from the store."""
        dead = [d for d, seg in source.items() if self._where.get(d) != seg]
        for doc_id in dead:
            self.store.add_tombstone(merged.name, doc_id)
        for doc_id in dead:
            if merged.index.delete(doc_id):
                merged.live_docs -= 1
        gone = {s.name for s in inputs}
        segments: list[Segment] = []
        placed = False
        for seg in self.segments:
            if seg.name not in gone:
                segments.append(seg)
            elif not placed:
                segments.append(merged)  # where the first input was
                placed = True
        self._write_manifest(segments)
        self.generation += 1
        self.segments = segments
        self.generation += 1
        for doc_id, seg_name in source.items():
            if self._where.get(doc_id) == seg_name:
                self._where[doc_id] = merged.name
        for seg in inputs:
            self.store.delete_segment(seg.name)
        return len(dead)

    # -- background merges -------------------------------------------------

    def start_merging(self, policy: TieredMergePolicy) -> None:
        """Merge in a background thread whenever ``policy`` asks for it:
        checked at start and after every refresh that adds a segment. Stopped
        by :meth:`stop_merging` or :meth:`close`."""
        with self._write_lock:
            if self._merger is not None:
                raise RuntimeError("background merging is already on")
            self.merge_policy = policy
            self._merge_stop.clear()
            self._merger = threading.Thread(target=self._merge_loop, name="live-merge", daemon=True)
            self._merger.start()
            self._merge_wake.set()

    def stop_merging(self, timeout: float | None = None) -> None:
        """Stop the background merges; waits for a merge in progress. The
        policy is dropped too, so the crawler goes back to its own merges."""
        t = self._merger
        if t is None:
            return
        self._merge_stop.set()
        self._merge_wake.set()
        if t is not threading.current_thread():
            t.join(timeout)
        self._merger = None
        self.merge_policy = None

    def _merge_loop(self) -> None:
        while not self._merge_stop.is_set():
            self._merge_wake.wait()
            self._merge_wake.clear()
            while not self._merge_stop.is_set():
                try:
                    if not self.maybe_merge():
                        break
                except LiveIndexClosed:
                    return
                except Exception:  # logged and counted; the next refresh tries again
                    self.merge_errors += 1
                    log.exception("%s: background merge failed", self.directory)
                    break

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
            if self._recorded_since is not None:
                self._recorded_since.update(docs)
            # A crash mid-append leaves a last line without its newline; end it
            # first, so the torn line stays one bad line instead of swallowing
            # the next record.
            if f.seek(0, os.SEEK_END) > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(lines.encode())
            f.flush()

    def read_doc_log(self, keep: Callable[[str], bool] | None = None) -> dict[str, dict[str, str]]:
        """Display fields from the doc log for documents live in this index
        (or, with ``keep``, for the ids it accepts); the last line for an id
        wins. A line that does not parse (a crash mid-append) is skipped with
        a warning rather than failing the load."""
        keep = keep if keep is not None else self._where.__contains__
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
                if keep(doc_id):
                    out[doc_id] = rec
        if skipped:
            log.warning(
                "%s: skipped %d unreadable line(s) in %s", self.directory, skipped, DOC_LOG_NAME
            )
        return out

    def _doc_log_grew(self) -> bool:
        path = self._doc_log
        if path is None or not path.exists():
            return False
        size = path.stat().st_size
        return size >= DOC_LOG_COMPACT_MIN_BYTES and size > 2 * self._doc_log_compacted_bytes

    def _compact_doc_log(self) -> None:
        """Rewrite the doc log to the documents still live, those still in
        the pending buffer, and those recorded since the merge began (an add
        that lands while a merge builds, recorded and refreshed after the
        publish, keeps its line; so does a record that comes before its add);
        called by merge, under the write lock (by a policy merge only once
        the log has doubled, ``_doc_log_grew``)."""
        path = self._doc_log
        if path is None or not path.exists():
            return
        recorded = self._recorded_since or set()
        keep = self.read_doc_log(lambda i: i in self._where or i in self.pending or i in recorded)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for doc_id, rec in keep.items():
                f.write(json.dumps({"_id": doc_id, **rec}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # a power loss must not leave an empty log
        tmp.replace(path)
        self._doc_log_compacted_bytes = path.stat().st_size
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


class RefreshTimer:
    """Refreshes ``live`` every ``interval_s`` seconds on a background thread,
    with a fixed delay: the next refresh starts one interval after the last
    one returned, so a slow refresh (one that waited for a merge's publish, or
    a large buffer) is never followed by make-up refreshes back to back.
    ``wait`` is the pause between refreshes (default: the stop event's
    ``wait``, which returns True once :meth:`stop` is called); tests pass
    their own. A failed refresh is logged and counted, and the timer goes
    on; it ends when the index is closed."""

    def __init__(
        self,
        live: LiveIndex,
        interval_s: float,
        wait: Callable[[float], bool] | None = None,
    ) -> None:
        if not interval_s > 0:
            raise ValueError(f"refresh interval must be positive, got {interval_s}")
        self.live = live
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._wait = wait if wait is not None else self._stop.wait
        self.refreshes = 0
        self.errors = 0
        self.last_error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> RefreshTimer:
        self._thread = threading.Thread(target=self._run, name="live-refresh", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._wait(self.interval_s) and not self._stop.is_set():
            try:
                self.live.refresh()
                self.refreshes += 1
            except LiveIndexClosed:
                return
            except Exception as exc:  # logged and counted; the next tick tries again
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("%s: timed refresh failed (%s)", self.live.directory, self.last_error)

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop the timer and wait for a refresh in progress."""
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
