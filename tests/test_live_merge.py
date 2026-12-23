"""Merges that block neither writes nor searches, the tiered merge policy, and
the GIL-free segment build (DESIGN.md section 10).

A merge chooses its inputs under the write lock, builds without it and
publishes under it again. The races are made deterministic by holding the
build (``Held``: the merged segment's ``_write_segment`` waits on an event)
while the test writes, the way ``_RecordingLive`` in tests/test_coordinator.py
races the seqlock. Exactness is checked against one index built from the
surviving documents: with the live index's own collection statistics at every
step (tombstoned documents count in them until a merge rewrites their segment,
as in Lucene), and with its natural statistics once a quiet ``merge()`` has
left one clean segment.
"""

from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path

import pytest
from fake_rkv import FakeRkv

from search_engine import InvertedIndex, rkv
from search_engine.live import LiveIndex, LiveIndexClosed, Segment, TieredMergePolicy
from search_engine.segment_store import DirectoryStore, RkvStore

WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta", "zeta"]
QUERIES = ["alpha beta", "gamma", "delta omega sigma", "kappa theta zeta alpha", "beta zeta"]


def text(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 8)))


def whole(docs: dict[str, str]) -> InvertedIndex:
    ix = InvertedIndex()
    for d, t in docs.items():
        ix.add(d, t)
    ix.build()
    return ix


def ranked(hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return sorted(hits, key=lambda h: (-h[1], h[0]))


def assert_exact(li: LiveIndex, visible: dict[str, str], natural: bool = False) -> None:
    """Every query returns exactly what one index over ``visible`` returns,
    scored with the live index's statistics (or, with ``natural``, with the
    one index's own, which needs the live index to hold no tombstones)."""
    assert li.num_docs == len(visible)
    ref = whole(visible) if visible else None
    n = len(visible) + 10
    for q in QUERIES:
        if ref is None:
            assert li.search(q, n) == []
            continue
        stats = None if natural else li.global_stats(q)
        got = li.search(q, n, stats)
        want = ranked(ref.search(q, n, stats) if stats else ref.search(q, n))
        assert got == want, q


class Gate:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()


class Held(LiveIndex):
    """A LiveIndex whose next merge waits after reading its inputs and before
    building the merged segment, until the test releases ``gate``. (A plain
    class attribute: the dataclass fields are LiveIndex's.)"""

    gate: Gate | None = None
    builds: int = 0

    def _write_segment(self, docs, name=None):
        if name is not None:  # a merge's build; a refresh takes the next name itself
            type(self).builds += 1
            g, self.gate = self.gate, None
            if g is not None:
                g.entered.set()
                assert g.release.wait(10), "the test never released the merge"
        return super()._write_segment(docs, name)


def in_thread(f, errors: list[BaseException]) -> threading.Thread:
    def run() -> None:
        try:
            f()
        except BaseException as e:  # reported by the caller
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    return t


def held_merge(li: Held, merge) -> tuple[Gate, threading.Thread, list[BaseException]]:
    """Start ``merge`` in a thread and return once its build is held."""
    gate = Gate()
    li.gate = gate
    errors: list[BaseException] = []
    t = in_thread(merge, errors)
    assert gate.entered.wait(10), "the merge never reached its build"
    return gate, t, errors


def finish(gate: Gate, t: threading.Thread, errors: list[BaseException]) -> None:
    gate.release.set()
    t.join(30)
    assert not t.is_alive() and errors == []


# -- the GIL-free build ---------------------------------------------------


def test_from_docs_is_add_then_build():
    rng = random.Random(1)
    docs = {f"d{i}": text(rng) for i in range(300)}
    a = whole(docs)
    b = InvertedIndex.from_docs(list(docs), list(docs.values()), 0.9, 0.4)
    assert b.to_bytes() == a.to_bytes()
    for q in QUERIES:
        assert b.search(q, 50) == a.search(q, 50)
    k = InvertedIndex.from_docs(["x"], ["alpha beta"], 1.2, 0.75)
    assert (k.num_docs, k.lucene_norms) == (1, False)
    assert InvertedIndex.from_docs([], []).num_docs == 0
    with pytest.raises(ValueError, match="2 ids but 1 texts"):
        InvertedIndex.from_docs(["x", "y"], ["alpha"])


def test_a_search_thread_runs_while_from_docs_builds():
    """``from_docs`` releases the GIL, so a search thread completes searches
    while it builds. Holding the GIL, no search could finish inside the
    build: a search that releases it to score needs it back to return."""
    small = whole(
        {f"s{i}": " ".join(WORDS[(i * j) % 9] for j in range(1, 12)) for i in range(2000)}
    )
    ids = [f"d{i}" for i in range(400_000)]
    texts = [
        " ".join(WORDS[(i * j + j) % 9] for j in range(1, 9)) + f" t{i}" for i in range(400_000)
    ]
    done: list[float] = []
    stop = threading.Event()

    def searching() -> None:
        while not stop.is_set():
            small.search("alpha beta gamma", 10)
            done.append(time.perf_counter())

    t = threading.Thread(target=searching)
    t.start()
    try:
        while not done:  # the search thread is running
            time.sleep(0.001)
        t0 = time.perf_counter()
        ix = InvertedIndex.from_docs(ids, texts)
        t1 = time.perf_counter()
    finally:
        stop.set()
        t.join(10)
    assert ix.num_docs == 400_000
    took = t1 - t0
    assert took > 0.1, f"the build took {took:.3f} s, too short to tell"
    # Leave out the ends: at the start the lists are copied out of Python
    # (that part holds the GIL), and a search that waited for the GIL during
    # the build gets it back just after the build returns, before t1 is read.
    during = [x for x in done if t0 + took / 4 < x < t1 - took / 4]
    assert len(during) > 0, f"no search finished during a {took:.2f} s build"


# -- merges that block neither writes nor searches --------------------------


def test_a_delete_and_a_replace_mid_merge_stay_and_writes_do_not_wait(tmp_path: Path):
    li = Held.open(tmp_path)
    visible = {"a": "alpha one", "b": "alpha beta old", "c": "gamma three", "d": "alpha delta"}
    for d, t in visible.items():
        li.add(d, t)
        li.refresh()
    gate, t, errors = held_merge(li, li.merge)
    # The build is held; every write below returns at once.
    assert li.delete("a")
    li.add("b", "beta replaced")  # deletes the old b now, visible after a refresh
    li.add("n", "alpha new")
    li.refresh()
    del visible["a"]
    visible.pop("b")
    visible.update({"b": "beta replaced", "n": "alpha new"})
    assert_exact(li, visible)  # searches during the build see the old segments
    finish(gate, t, errors)
    assert li.merges == 2  # the refresh left two segments; merge() went round again
    assert len(li.segments) == 1
    assert_exact(li, visible)
    assert [d for d, _ in li.search("one")] == [] and [d for d, _ in li.search("old")] == []
    assert [d for d, _ in li.search("replaced")] == ["b"]
    # the replaced copy lives where the index says: deleting it removes it
    assert li.delete("b") and li.search("replaced") == []
    del visible["b"]
    li.merge()  # quiet: one clean segment
    assert_exact(li, visible, natural=True)
    li.close()
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible, natural=True)


def test_a_policy_merge_keeps_carried_tombstones_and_new_segments(tmp_path: Path):
    li = Held.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    visible = {"a": "alpha one", "b": "alpha beta"}
    for d, t in visible.items():
        li.add(d, t)
        li.refresh()
    first, second = (s.name for s in li.segments)
    gate, t, errors = held_merge(li, li.maybe_merge)
    li.add("a", "kappa replaced")
    li.refresh()
    assert li.delete("b")
    li.add("c", "gamma new")
    li.refresh()
    visible = {"a": "kappa replaced", "c": "gamma new"}
    finish(gate, t, errors)
    (merged, *rest) = li.segments
    assert merged.name not in (first, second) and len(rest) == 2  # refreshes kept
    assert merged.index.num_docs == 2 and merged.index.num_deleted == 2
    assert merged.live_docs == 0 and li.merge_log[-1]["carried"] == 2
    assert_exact(li, visible)
    assert li.store.tombstones(merged.name) == {"a", "b"}
    assert first not in li.store.segment_names() and second not in li.store.segment_names()
    li.close()
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible)
        assert [s.name for s in back.segments] == [s.name for s in li.segments]


@pytest.mark.parametrize("seed", range(6))
def test_any_interleaving_with_background_merges_matches_one_index(tmp_path: Path, seed: int):
    """Random adds, deletes, replaces and refreshes, with policy merges held
    mid-build while they run, and the occasional full merge; after every step
    the searches equal one index over the surviving documents."""
    rng = random.Random(seed)
    li = Held.open(tmp_path)
    policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=10_000)
    li.merge_policy = policy
    visible: dict[str, str] = {}
    pending: dict[str, str] = {}
    inflight: tuple[Gate, threading.Thread, list[BaseException]] | None = None
    merged = 0
    for _ in range(400):
        op = rng.random()
        doc = f"d{rng.randrange(40)}"
        if op < 0.35:
            t = text(rng)
            li.add(doc, t)
            visible.pop(doc, None)
            pending[doc] = t
        elif op < 0.47:
            assert li.delete(doc) == (doc in visible or doc in pending)
            visible.pop(doc, None)
            pending.pop(doc, None)
        elif op < 0.7:
            li.refresh()
            visible.update(pending)
            pending.clear()
        elif op < 0.97:
            if inflight is None:
                crawled = [s for s in li.segments if s is not li.base]
                if policy.select(crawled):
                    inflight = held_merge(li, li.maybe_merge)
            else:
                finish(*inflight)
                inflight = None
                merged += 1
        elif inflight is None:
            li.merge()  # folds the pending buffer
            visible.update(pending)
            pending.clear()
            assert sum(s is not li.base for s in li.segments) <= 1
        assert_exact(li, visible)
    if inflight is not None:
        finish(*inflight)
        merged += 1
    assert merged >= 3, "too few merges overlapped writes to test anything"
    li.merge()
    visible.update(pending)
    assert_exact(li, visible, natural=True)
    li.close()
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible, natural=True)


def test_only_one_merge_runs_at_a_time(tmp_path: Path):
    li = Held.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    for d in "abcd":
        li.add(d, f"alpha {d}")
        li.refresh()
    Held.builds = 0
    gate, t, errors = held_merge(li, li.maybe_merge)
    second: list[BaseException] = []
    t2 = in_thread(li.merge, second)
    t2.join(0.3)
    assert t2.is_alive() and Held.builds == 1  # the full merge waits for the first
    finish(gate, t, errors)
    t2.join(10)
    assert not t2.is_alive() and second == [] and Held.builds == 2
    assert len(li.segments) == 1 and li.num_docs == 4


def test_close_waits_for_a_background_merge_and_stops_the_next(tmp_path: Path):
    li = Held.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.refresh()
    gate, t, errors = held_merge(li, li.maybe_merge)
    closer = in_thread(li.close, errors)
    closer.join(0.3)
    assert closer.is_alive()  # waiting for the merge's publish
    gate.release.set()
    t.join(10)
    closer.join(10)
    assert errors == [] and len(li.segments) == 1
    with pytest.raises(LiveIndexClosed):
        li.merge()
    with LiveIndex.open(tmp_path) as back:
        assert sorted(d for d, _ in back.search("alpha")) == ["a", "b"]


# -- generation and seqlock ---------------------------------------------------


class Recording(Held):
    """Records the generation at each assignment of the segment list."""

    recording: list[int] | None = None

    def __setattr__(self, name: str, value: object) -> None:
        if name == "segments" and self.recording is not None:
            self.recording.append(self.generation)
        object.__setattr__(self, name, value)


def test_a_background_merge_publishes_under_an_odd_generation_and_never_holds_one(
    tmp_path: Path,
):
    li = Recording.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    for d, t in [("a", "alpha beta"), ("b", "alpha gamma")]:
        li.add(d, t)
        li.refresh()
    li.recording = []
    gen = li.generation
    before = li.term_doc_freqs(["alpha", "beta"])
    gate, t, errors = held_merge(li, li.maybe_merge)
    # While the build runs nothing is being published: the generation is the
    # old one, even, so readers do not wait, and they get the old numbers.
    assert li.generation == gen and gen % 2 == 0
    assert li.term_doc_freqs(["alpha", "beta"]) == before
    li.add("c", "alpha delta")
    li.refresh()
    assert li.generation == gen + 2
    finish(gate, t, errors)
    assert li.recording == [gen + 1, gen + 3] and li.generation == gen + 4
    token, n, _, dfs = li.term_doc_freqs(["alpha", "beta"])
    assert token == li.token(gen + 4) and n == 3 and dfs == [3, 1]
    li.close()


class RacingRead(Held):
    """On the first read of the segment list by ``reader`` after ``armed``,
    a whole merge publish lands (``publish``) before the read returns."""

    armed = False
    reads = 0

    def __getattribute__(self, name: str) -> object:
        cls = object.__getattribute__(self, "__class__")
        if name == "segments" and cls.armed and threading.current_thread() is cls.reader:
            cls.reads += 1
            if cls.reads == 1:
                cls.publish()
        return object.__getattribute__(self, name)


def test_a_reader_racing_the_merge_publish_reads_again(tmp_path: Path):
    """A whole merge publish lands between a reader's generation read and its
    segment read; the reader must read again and return the new numbers."""
    li = RacingRead.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    for d, t in [("a", "alpha beta"), ("b", "alpha gamma")]:
        li.add(d, t)
        li.refresh()
    gen = li.generation
    gate, t, errors = held_merge(li, li.maybe_merge)
    assert li.delete("b")  # carried into the merged segment at publish
    RacingRead.reader = threading.current_thread()
    RacingRead.publish = staticmethod(lambda: finish(gate, t, errors))
    RacingRead.armed = True
    try:
        token, n, _, dfs = li.term_doc_freqs(["alpha", "gamma"])
    finally:
        RacingRead.armed = False
    assert RacingRead.reads >= 2 and li.merges == 1
    # the merged segment still counts the carried tombstone, as a delete would
    assert (token, n, dfs) == (li.token(gen + 2), 2, [2, 1])
    li.close()


# -- crash safety ---------------------------------------------------------------


class FailWhen:
    """A store that passes everything through, except that it raises on the
    first call ``fails(method, args)`` picks: the process dies there."""

    def __init__(self, inner, fails) -> None:
        self.inner, self.fails, self.done = inner, fails, False

    def __getattr__(self, name: str):
        real = getattr(self.inner, name)
        if not callable(real):
            return real

        def call(*args):
            if not self.done and self.fails(name, args):
                self.done = True
                raise OSError(f"crash in {name}")
            return real(*args)

        return call


def crash_mid_merge(tmp_path: Path, fails, then=None) -> dict[str, str]:
    """Merge two segments with a delete landing mid-build; the store fails
    where ``fails`` says during the publish; ``then(li)`` runs on the index
    the failed merge left, before it closes. Returns the surviving docs."""
    li = Held.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000)
    for d, t in [("a", "alpha one"), ("b", "alpha two")]:
        li.add(d, t)
        li.refresh()
    inputs = {s.name for s in li.segments}
    li.store = FailWhen(li.store, lambda m, a: fails(m, a, inputs))
    gate, t, errors = held_merge(li, li.maybe_merge)
    assert li.delete("a")
    gate.release.set()
    t.join(10)
    assert [str(e) for e in errors] and "crash" in str(errors[0])
    visible = {"b": "alpha two"}
    if then is not None:
        then(li, visible)
    li.close()
    return visible


def names_new_segment(m, a, inputs) -> bool:
    return m == "write_manifest" and not set(a[0]["segments"]) & inputs


def test_a_crash_before_the_manifest_names_the_merge_loses_nothing(tmp_path: Path):
    visible = crash_mid_merge(tmp_path, names_new_segment)
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible)
        # The merged segment's number was reserved before its build: a new
        # segment never reuses it, so the orphan's tombstones (a) never apply.
        back.add("a", "alpha again")
        back.refresh()
        visible["a"] = "alpha again"
    with LiveIndex.open(tmp_path) as again:
        assert_exact(again, visible)


def test_a_failed_manifest_write_leaves_the_old_segments_in_memory_too(tmp_path: Path):
    """The manifest is written before the in-memory swap: when it fails, the
    index keeps serving and writing the old segments, so a delete made after
    the failure lands where a reopen finds it."""

    def delete_b(li: LiveIndex, visible: dict[str, str]) -> None:
        assert li.num_docs == 1 and len(li.segments) == 2
        assert li.delete("b")
        del visible["b"]

    visible = crash_mid_merge(tmp_path, names_new_segment, delete_b)
    assert visible == {}
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible)
        assert not back.contains("b")


def test_a_crash_writing_a_carried_tombstone_loses_no_delete(tmp_path: Path):
    visible = crash_mid_merge(
        tmp_path, lambda m, a, inputs: m == "add_tombstone" and a[0] not in inputs
    )
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible)
        assert not back.contains("a")


def test_a_crash_deleting_the_inputs_leaves_the_merged_segment_published(tmp_path: Path):
    visible = crash_mid_merge(tmp_path, lambda m, a, inputs: m == "delete_segment")
    with LiveIndex.open(tmp_path) as back:
        assert_exact(back, visible)
        assert len(back.segments) == 1


# -- reopen after close, both stores -----------------------------------------------


@pytest.fixture(params=["dir", "rkv"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "dir":
        yield lambda: DirectoryStore(tmp_path / "live")
        return
    with FakeRkv() as node:
        yield lambda: RkvStore(rkv.Client([node.addr], timeout=3.0), "t")


def test_background_merges_then_reopen_bring_the_same_documents_back(tmp_path: Path, store):
    rng = random.Random(7)
    li = LiveIndex.open(tmp_path / "live", store=store())
    li.start_merging(TieredMergePolicy(segments_per_tier=3, floor_docs=2, max_merge_docs=10_000))
    visible: dict[str, str] = {}
    for i in range(60):
        d = f"d{rng.randrange(80)}"
        t = text(rng)
        li.add(d, t)
        visible[d] = t
        if i % 7 == 3:
            gone = rng.choice(sorted(visible))
            assert li.delete(gone)
            del visible[gone]
        li.refresh()
    deadline = time.monotonic() + 20
    while li.merges < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    li.close()  # stops the merger after the merge in progress
    assert li.merges >= 5 and li.merge_errors == 0
    assert_exact(li, visible)
    back = LiveIndex.open(tmp_path / "live", store=store())
    assert [s.name for s in back.segments] == [s.name for s in li.segments]
    assert_exact(back, visible)
    for q in QUERIES:
        assert back.search(q, 100) == li.search(q, 100)
    back.close()


# -- the tiered policy ----------------------------------------------------------


class Sized:
    def __init__(self, n: int) -> None:
        self.num_docs = n


def seg(name: str, n: int) -> Segment:
    return Segment(name, Sized(n), n)  # type: ignore[arg-type]


def test_the_policy_merges_only_a_full_tier_smallest_first():
    p = TieredMergePolicy(segments_per_tier=3, floor_docs=10, max_merge_docs=1000)
    assert [p.tier(n) for n in (0, 1, 29, 30, 89, 90, 269, 270)] == [0, 0, 0, 1, 1, 2, 2, 3]
    assert p.select([seg("a", 5), seg("b", 40), seg("c", 7)]) is None  # no tier is full
    got = p.select([seg("a", 5), seg("b", 40), seg("c", 7), seg("d", 3), seg("e", 2)])
    assert [s.name for s in got] == ["a", "d", "e"]  # the three smallest of tier 0, in order
    got = p.select([seg("a", 40), seg("b", 50), seg("c", 3), seg("d", 60)])
    assert [s.name for s in got] == ["a", "b", "d"]  # tier 1; tier 0 has one segment
    # over half the max is finished; a merge never passes the max
    assert p.select([seg("a", 501), seg("b", 600), seg("c", 700)]) is None
    # 270 + 510 would fit under the max, but 510 is finished: tier 3 has one
    assert p.select([seg("a", 270), seg("b", 510), seg("c", 600)]) is None
    got = p.select([seg("a", 400), seg("b", 450), seg("c", 300)])
    assert [s.name for s in got] == ["a", "c"]  # 300 + 400 fits, + 450 would not
    with pytest.raises(ValueError):
        TieredMergePolicy(segments_per_tier=1)


def test_policy_merges_never_touch_the_base_and_stay_bounded_as_volume_grows(tmp_path: Path):
    base = whole({"b0": "alpha base", "b1": "beta base"})
    base.save(str(tmp_path / "base.idx"))
    policy = TieredMergePolicy(segments_per_tier=3, floor_docs=2, max_merge_docs=200)
    li = LiveIndex.open(tmp_path / "live", base=tmp_path / "base.idx")
    li.merge_policy = policy
    rng = random.Random(3)
    log: list[dict] = []
    biggest: list[int] = []  # the largest merge so far, after each 300 documents
    segments_seen: list[int] = []
    for i in range(1200):
        li.add(f"d{i}", text(rng))
        if i % 2:
            li.refresh()
            while li.maybe_merge():
                log.append(li.merge_log[-1])
        if i % 300 == 299:
            biggest.append(max(e["input_docs"] for e in log))
        segments_seen.append(len(li.segments))
    assert len(log) > 50
    assert li.segments[0] is li.base and li.base.index.num_docs == 2
    for e in log:
        assert "base" not in e["inputs"]
        assert e["input_docs"] <= policy.max_merge_docs
    # the largest merge stops growing with the volume: the same after 600
    # documents as after 1,200, and under the cap
    assert biggest[1] == biggest[2] == biggest[3] <= policy.max_merge_docs
    assert biggest[3] > policy.max_merge_docs // 2  # merges did reach the top
    # segments: the base, at most a tier's worth below each tier merges
    # still read, and the finished ones (over half the cap each)
    tiers = policy.tier(policy.max_merge_docs // 2) + 1
    finished = 1200 // (policy.max_merge_docs // 2)
    assert max(segments_seen) <= 1 + tiers * (policy.segments_per_tier - 1) + finished
    li.close()


def test_each_policy_merge_reads_segments_of_one_tier(tmp_path: Path):
    policy = TieredMergePolicy(segments_per_tier=3, floor_docs=2, max_merge_docs=10_000)

    tiers: list[set[int]] = []
    li = LiveIndex.open(tmp_path)
    li.merge_policy = policy
    rng = random.Random(5)
    real = policy.select

    def select(segments):
        got = real(segments)
        if got:
            tiers.append({policy.tier(policy.size(s)) for s in got})
        return got

    object.__setattr__(policy, "select", select)
    for i in range(600):
        li.add(f"d{i}", text(rng))
        if rng.random() < 0.5:
            li.refresh()
            while li.maybe_merge():
                pass
    assert len(tiers) > 20 and all(len(t) == 1 for t in tiers)
    assert max(max(t) for t in tiers) >= 2  # merges went past the first tiers
    li.close()


def test_the_crawler_leaves_merging_to_a_policy(tmp_path: Path):
    from search_engine.crawl import Crawler, Paper, ReplaySource

    def paper(i: int) -> Paper:
        return Paper(f"2412.{i:05d}", 1, f"title {i}", "alpha abstract", f"t{i}", "p", ("cs.IR",))

    feeds = [[paper(i)] for i in range(6)]
    li = LiveIndex.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=4, floor_docs=1, max_merge_docs=1000)

    def no_full_merge() -> float:
        raise AssertionError("the crawler ran a full merge despite the policy")

    li.merge = no_full_merge  # type: ignore[method-assign]
    c = Crawler(li, ReplaySource(feeds), max_segments=1)
    for _ in feeds:
        c.poll()
    assert len(li.segments) == 6 and li.num_docs == 6
    li.close()


# -- more of merge()'s contract -------------------------------------------------


class Busy(LiveIndex):
    """Every merge build starts a writer thread (an add and a refresh) and
    gives it a second to finish: it can unless the round holds the write
    lock. Records whether each writer was held and the crawled segment count
    right after each publish."""

    blocked: list[bool]
    after_publish: list[int]
    writers: list[threading.Thread]

    def _write_segment(self, docs, name=None):
        if name is not None:
            i = len(self.writers)

            def write() -> None:
                self.add(f"w{i}", f"alpha writer {i}")
                self.refresh()

            w = threading.Thread(target=write)
            w.start()
            # a free writer finishes well inside this; a blocked one stays
            # alive however long the wait, so the margin costs no bite
            w.join(5.0)
            self.blocked.append(w.is_alive())
            self.writers.append(w)
        return super()._write_segment(docs, name)

    def _publish_merge(self, inputs, merged, source):
        out = super()._publish_merge(inputs, merged, source)
        self.after_publish.append(sum(s is not self.base for s in self.segments))
        return out


def test_merge_returns_with_one_segment_while_writes_keep_coming(tmp_path: Path):
    li = Busy.open(tmp_path)
    li.blocked, li.after_publish, li.writers = [], [], []
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.refresh()
    li.merge()
    # each free round let its writer add a segment, so merge() went round
    # again; the last round held the lock, so it published one segment
    assert li.blocked == [False] * 3 + [True]
    assert li.after_publish == [2, 2, 2, 1] and li.merges == 4
    for w in li.writers:
        w.join(10)
    assert sorted(d for d, _ in li.search("alpha", 10)) == ["a", "b", "w0", "w1", "w2", "w3"]
    li.close()


def test_merge_folds_an_add_that_lands_during_the_build(tmp_path: Path):
    li = Held.open(tmp_path)
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.refresh()
    gate, t, errors = held_merge(li, li.merge)
    li.add("p", "alpha pending")  # no refresh: still pending when round one ends
    finish(gate, t, errors)
    assert li.pending == {} and len(li.segments) == 1 and li.merges == 2
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b", "p"]
    li.close()


def test_merge_of_a_pending_buffer_only(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha one")
    li.add("b", "alpha two")
    li.merge()
    assert li.pending == {} and len(li.segments) == 1
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b"]
    li.close()
    with LiveIndex.open(tmp_path) as back:
        assert sorted(d for d, _ in back.search("alpha")) == ["a", "b"]


@pytest.mark.parametrize("kind", ["dir", "rkv"])
def test_a_merge_after_close_raises_and_writes_nothing(tmp_path: Path, kind: str):
    """On rkv no LOCK file refuses writes after close; the merge's own check
    must, before it folds the buffer or reserves a name."""
    node = FakeRkv() if kind == "rkv" else None
    try:
        store = (
            DirectoryStore(tmp_path)
            if node is None
            else RkvStore(rkv.Client([node.addr], timeout=3.0), "t")
        )
        li = LiveIndex.open(tmp_path, store=store)
        li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=99)
        for d in "ab":
            li.add(d, f"alpha {d}")
            li.refresh()
        li.add("p", "alpha pending")
        li.close()
        names, manifest = store.segment_names(), store.read_manifest()
        with pytest.raises(LiveIndexClosed):
            li.merge()
        with pytest.raises(LiveIndexClosed):
            li.maybe_merge()
        assert store.segment_names() == names and store.read_manifest() == manifest
        assert li.pending == {"p": "alpha pending"}
    finally:
        if node is not None:
            node.close()


def wait_until(cond, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_failed_background_merge_is_counted_and_the_next_one_runs(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.store = FailWhen(li.store, lambda m, a: m == "read_docs")  # merges read docs
    li.start_merging(TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000))
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.refresh()
    wait_until(lambda: li.merge_errors == 1)
    li.add("c", "alpha c")
    li.refresh()  # wakes the merger again
    wait_until(lambda: li.merges >= 1)
    assert li.merge_errors == 1
    li.close()
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b", "c"]


def test_the_recorded_set_is_dropped_after_every_merge(tmp_path: Path):
    """``record_docs`` adds to ``_recorded_since`` only while a merge runs; a
    set left behind would grow with every record until the next merge."""
    li = LiveIndex.open(tmp_path)
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=99)
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.refresh()
    assert li._recorded_since is None
    good = li.store
    for run in (li.maybe_merge, li.merge):  # a merge that raises
        li.store = FailWhen(good, lambda m, a: m == "read_docs")
        with pytest.raises(OSError, match="crash in read_docs"):
            run()
        assert li._recorded_since is None
    li.store = good
    assert li.maybe_merge()
    assert li._recorded_since is None
    li.add("c", "alpha c")
    li.refresh()
    li.merge()
    assert li._recorded_since is None
    assert sorted(d for d, _ in li.search("alpha")) == ["a", "b", "c"]
    li.close()


def test_start_merging_looks_at_the_segments_already_there(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    for d in "abcd":
        li.add(d, f"alpha {d}")
        li.refresh()
    li.start_merging(TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=1000))
    wait_until(lambda: li.merges >= 1)  # no refresh came after the start
    li.close()


def test_stop_merging_drops_the_policy_so_the_crawler_merges_again(tmp_path: Path):
    from search_engine.crawl import Crawler, Paper, ReplaySource

    li = LiveIndex.open(tmp_path)
    li.start_merging(TieredMergePolicy(segments_per_tier=50, floor_docs=1, max_merge_docs=1000))
    assert li.merge_policy is not None
    li.stop_merging()
    assert li.merge_policy is None and li._merger is None
    feeds = [
        [Paper(f"2412.{i:05d}", 1, f"t{i}", "alpha", f"u{i}", "p", ("cs.IR",))] for i in range(3)
    ]
    c = Crawler(li, ReplaySource(feeds), max_segments=1)
    for _ in feeds:
        c.poll()
    assert len(li.segments) == 1 and li.num_docs == 3  # the crawler's own full merge
    li.close()


# -- the doc log across a merge ----------------------------------------------------


def doc_log_race(tmp_path: Path, which: str, record_first: bool = False) -> None:
    """An add and its record_docs land while a merge builds without the lock
    (the crawler's order, and POST /index under SE_REFRESH_INTERVAL); the
    refresh comes after the publish. The merge's doc-log rewrite must keep
    the new line. ``record_first``: the record lands during the build, the
    add only after the publish."""
    li = Held.open(tmp_path, store=DirectoryStore(tmp_path))
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.record_docs({d: {"title": f"T{d}", "text": f"alpha {d}"}})
        li.refresh()
    li.add("gone", "alpha stale")
    li.record_docs({"gone": {"title": "Tgone", "text": "alpha stale"}})
    li.refresh()
    assert li.delete("gone")
    if which == "policy":
        li.merge_policy = TieredMergePolicy(segments_per_tier=3, floor_docs=1, max_merge_docs=99)
        merge = li.maybe_merge
    else:
        merge = li.merge
    gate, t, errors = held_merge(li, merge)
    if not record_first:
        li.add("n", "alpha new")
    li.record_docs({"n": {"title": "Tn", "text": "alpha new"}})
    finish(gate, t, errors)
    if record_first:
        li.add("n", "alpha new")
    li.refresh()
    li.close()
    with LiveIndex.open(tmp_path, store=DirectoryStore(tmp_path)) as back:
        assert sorted(d for d, _ in back.search("alpha")) == ["a", "b", "n"]
        log = back.read_doc_log()
        assert log["n"] == {"title": "Tn", "text": "alpha new"}
        assert sorted(log) == ["a", "b", "n"]
    lines = (tmp_path / "crawl_docs.jsonl").read_text().splitlines()
    assert not any('"gone"' in ln for ln in lines)  # the rewrite did happen


@pytest.mark.parametrize("record_first", [False, True])
def test_a_merge_keeps_the_doc_log_line_of_an_add_during_its_build(
    tmp_path: Path, record_first: bool
):
    doc_log_race(tmp_path, "merge", record_first)


@pytest.mark.parametrize("record_first", [False, True])
def test_a_policy_merge_keeps_the_doc_log_line_of_an_add_during_its_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_first: bool
):
    from search_engine import live

    monkeypatch.setattr(live, "DOC_LOG_COMPACT_MIN_BYTES", 1)  # rewrite at once
    doc_log_race(tmp_path, "policy", record_first)


def test_policy_merges_rewrite_the_doc_log_once_it_has_doubled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from search_engine import live

    li = LiveIndex.open(tmp_path, store=DirectoryStore(tmp_path))
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=99)
    log = tmp_path / "crawl_docs.jsonl"
    for d in "abc":
        li.add(d, f"alpha {d}")
        li.record_docs({d: {"title": d, "text": f"alpha {d}"}})
        li.refresh()
    li.delete("c")
    monkeypatch.setattr(live, "DOC_LOG_COMPACT_MIN_BYTES", 10**9)
    assert li.maybe_merge()
    assert len(log.read_text().splitlines()) == 3  # too small to rewrite
    monkeypatch.setattr(live, "DOC_LOG_COMPACT_MIN_BYTES", 1)
    li.add("d", "alpha d")
    li.refresh()
    assert li.maybe_merge()
    assert sorted(json.loads(x)["_id"] for x in log.read_text().splitlines()) == ["a", "b"]
    li.close()


# -- more of the policy and the build -------------------------------------------------


def test_the_policy_boundaries_tier_order_and_sizes():
    p = TieredMergePolicy(segments_per_tier=3, floor_docs=10, max_merge_docs=1000)
    # exactly half the cap is still eligible, and a total exactly at the cap fits
    got = p.select([seg("a", 500), seg("b", 500), seg("c", 500)])
    assert [s.name for s in got] == ["a", "b"]
    # the lowest full tier goes first
    both = [seg("x", 40), seg("y", 50), seg("z", 60), seg("a", 5), seg("b", 6), seg("c", 7)]
    assert [s.name for s in p.select(both)] == ["a", "b", "c"]
    # size counts tombstoned documents: 40 documents with 2 live is tier 1
    mostly_deleted = Segment("t", Sized(40), 2)  # type: ignore[arg-type]
    assert p.size(mostly_deleted) == 40
    got = p.select([mostly_deleted, seg("a", 5), seg("b", 6), seg("c", 7)])
    assert [s.name for s in got] == ["a", "b", "c"]
    for bad in (
        {"floor_docs": 0},
        {"floor_docs": -1},
        {"segments_per_tier": 1},
        {"max_merge_docs": 1},
    ):
        with pytest.raises(ValueError):
            TieredMergePolicy(**bad)


def test_from_docs_keeps_lucene_norms():
    rng = random.Random(4)
    # long, varied lengths: one-byte norms round them, short ones are exact
    docs = {
        f"d{i}": " ".join(rng.choice(WORDS) for _ in range(rng.randint(40, 400)))
        for i in range(200)
    }
    a = InvertedIndex(lucene_norms=True)
    for d, t in docs.items():
        a.add(d, t)
    a.build()
    b = InvertedIndex.from_docs(list(docs), list(docs.values()), 0.9, 0.4, lucene_norms=True)
    assert b.lucene_norms
    plain = InvertedIndex.from_docs(list(docs), list(docs.values()))
    differ = False
    for q in QUERIES:
        assert b.search(q, 50) == a.search(q, 50)
        differ |= b.search(q, 50) != plain.search(q, 50)
    assert differ  # the switch changes scores, so the equality above means something


def test_a_search_thread_runs_while_to_bytes_serialises():
    """``to_bytes`` releases the GIL while it serialises (an rkv store calls
    it for every segment it writes)."""
    small = whole(
        {f"s{i}": " ".join(WORDS[(i * j) % 9] for j in range(1, 12)) for i in range(2000)}
    )
    n = 400_000
    big = InvertedIndex.from_docs(
        [f"d{i}" for i in range(n)],
        [
            " ".join(WORDS[(i * j + j) % 9] for j in range(1, 9)) + f" t{i} u{i % 997}"
            for i in range(n)
        ],
    )
    done: list[float] = []
    stop = threading.Event()

    def searching() -> None:
        while not stop.is_set():
            small.search("alpha beta gamma", 10)
            done.append(time.perf_counter())

    t = threading.Thread(target=searching)
    t.start()
    spans: list[tuple[float, float]] = []
    try:
        while not done:
            time.sleep(0.001)
        while sum(b - a for a, b in spans) < 0.5 and len(spans) < 200:
            t0 = time.perf_counter()
            raw = big.to_bytes(packed=True)
            spans.append((t0, time.perf_counter()))
    finally:
        stop.set()
        t.join(10)
    assert len(raw) > 0
    took = sum(b - a for a, b in spans)
    assert took >= 0.5, f"serialising took {took:.3f} s, too short to tell"
    # leave out both ends of each call, as in the from_docs test
    during = [x for x in done for a, b in spans if a + (b - a) / 4 < x < b - (b - a) / 4]
    assert len(during) > 0, f"no search finished during {took:.2f} s of to_bytes"


def test_a_record_kept_through_every_round_of_merge(tmp_path: Path):
    """merge() tracks records across its rounds: a record during the first
    round's build, whose add comes after merge() returns, survives the
    second round's rewrite too."""
    li = Held.open(tmp_path, store=DirectoryStore(tmp_path))
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.record_docs({d: {"title": d, "text": f"alpha {d}"}})
        li.refresh()
    gate, t, errors = held_merge(li, li.merge)
    li.record_docs({"q": {"title": "Tq", "text": "alpha q"}})
    li.add("w", "alpha w")  # a refresh during the build: merge() goes round again
    li.refresh()
    finish(gate, t, errors)
    assert li.merges == 2
    li.add("q", "alpha q")
    li.refresh()
    li.close()
    with LiveIndex.open(tmp_path, store=DirectoryStore(tmp_path)) as back:
        assert back.read_doc_log()["q"] == {"title": "Tq", "text": "alpha q"}


def test_a_policy_merge_keeps_the_doc_log_line_of_a_pending_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A policy merge does not fold the buffer: a document added and
    recorded before the merge, still pending when the log is rewritten,
    keeps its line."""
    from search_engine import live

    monkeypatch.setattr(live, "DOC_LOG_COMPACT_MIN_BYTES", 1)
    li = LiveIndex.open(tmp_path, store=DirectoryStore(tmp_path))
    li.merge_policy = TieredMergePolicy(segments_per_tier=2, floor_docs=1, max_merge_docs=99)
    for d in "ab":
        li.add(d, f"alpha {d}")
        li.record_docs({d: {"title": d, "text": f"alpha {d}"}})
        li.refresh()
    li.add("p", "alpha pending")
    li.record_docs({"p": {"title": "Tp", "text": "alpha pending"}})
    assert li.maybe_merge() and "p" in li.pending
    li.refresh()
    li.close()
    with LiveIndex.open(tmp_path, store=DirectoryStore(tmp_path)) as back:
        assert back.read_doc_log()["p"] == {"title": "Tp", "text": "alpha pending"}
