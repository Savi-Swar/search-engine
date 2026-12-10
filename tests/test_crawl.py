import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from search_engine import InvertedIndex
from search_engine.crawl import Crawler, ReplaySource, parse_atom
from search_engine.live import LiveIndex

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_bytes()


def _wait_for[T](read: Callable[[], T], done: Callable[[T], bool], cap_s: float = 60.0) -> T:
    """Poll ``read`` until ``done`` holds; the cap only stops a hung test.

    The background crawler runs on its own thread, so how soon it lands depends
    on machine load (and timer coalescing under ``taskpolicy -b``); a short
    wall-clock deadline fails on a busy machine without anything being wrong.
    """
    end = time.monotonic() + cap_s
    value = read()
    while not done(value) and time.monotonic() < end:
        time.sleep(0.02)
        value = read()
    return value


def test_parse_atom() -> None:
    papers = parse_atom(FEED)
    assert [p.id for p in papers] == ["2412.00001", "2412.00002"]  # error entry skipped
    p = papers[0]
    assert p.version == 2 and p.title == "Sparse Retrieval with Learned Term Weights"
    assert p.abstract == "We train a sparse retriever that expands queries and documents."
    assert p.categories == ("cs.IR", "cs.CL") and p.updated == "2024-12-02T10:00:00Z"


def _base(tmp_path: Path) -> Path:
    ix = InvertedIndex()
    ix.add("old1", "classical information retrieval with tf idf weighting")
    ix.add("2412.00002", "an outdated abstract about molecules")
    ix.build()
    path = tmp_path / "base.idx"
    ix.save(str(path))
    return path


def test_crawler_adds_new_and_revised_papers_on_top_of_a_base(tmp_path: Path) -> None:
    papers = parse_atom(FEED)
    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    assert live.num_docs == 2
    docs: dict = {}
    c = Crawler(live, ReplaySource([papers, papers]), docs=docs, state=tmp_path / "seen.json")
    st = c.poll()
    assert (st.fetched, st.new, st.revised) == (2, 1, 1)  # 00002 replaces the base copy
    assert st.refresh_s > 0 and st.visible_at >= st.started_at
    assert live.num_docs == 3
    assert live.search("learned term weights sparse", 1)[0][0] == "2412.00001"
    assert live.search("message passing molecular graphs", 1)[0][0] == "2412.00002"
    assert live.search("outdated abstract", 5) == []  # the base copy is tombstoned
    assert docs["2412.00001"]["title"].startswith("Sparse Retrieval")
    # the same feed again adds nothing
    st2 = c.poll()
    assert (st2.new, st2.revised, st2.refresh_s) == (0, 0, 0.0)
    # state survives a restart: a new crawler over the same live index skips them
    again = Crawler(live, ReplaySource([papers]), state=tmp_path / "seen.json")
    assert again.poll().new_ids == []
    # a newer version of a seen paper is a revision
    newer = [replace(papers[0], version=3, updated="2024-12-03T00:00:00Z", abstract="v3 text")]
    st3 = Crawler(live, ReplaySource([newer]), state=tmp_path / "seen.json").poll()
    assert (st3.new, st3.revised) == (0, 1) and live.num_docs == 3


def test_base_deletes_survive_reopen_and_merge_keeps_base(tmp_path: Path) -> None:
    base = _base(tmp_path)
    live = LiveIndex.open(tmp_path / "live", base=base)
    assert live.delete("old1") and not live.contains("old1")
    live.add("new1", "brand new paper on retrieval")
    live.refresh()
    live.close()
    reopened = LiveIndex.open(tmp_path / "live", base=base)
    assert not reopened.contains("old1") and reopened.contains("new1")
    assert reopened.num_docs == 2
    reopened.add("new2", "another new paper")
    reopened.merge()
    assert reopened.segments[0] is reopened.base and len(reopened.segments) == 2
    assert {d for d, _ in reopened.search("paper", 10)} == {"new1", "new2"}
    assert reopened.contains("2412.00002")  # base documents untouched by the merge
    assert base.exists()


def test_background_poller_stops(tmp_path: Path) -> None:
    from search_engine.crawl import run_in_background

    live = LiveIndex.open(tmp_path / "live")
    errors: list[Exception] = []

    class Boom:
        def latest(self, n: int):
            raise RuntimeError("network down")

    c = Crawler(live, Boom())
    stop = run_in_background(c, 0.01, errors.append)
    _wait_for(lambda: len(errors), bool)
    stop.set()
    assert errors and isinstance(errors[0], RuntimeError)


def test_serve_crawler_makes_new_papers_searchable(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from search_engine.serve import Engine, create_app, start_crawler

    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    engine = Engine(lexical=live, docs={})
    start_crawler(engine, 0.01, source=ReplaySource([parse_atom(FEED)]))
    client = TestClient(create_app(engine))
    # wait on the event itself: the first poll that adds papers, or an error
    status = _wait_for(
        lambda: client.get("/health").json()["crawler"],
        lambda st: st["added"] > 0 or st["errors"] > 0,
    )
    assert status["added"] == 2 and status["errors"] == 0
    assert status["last_fetch_to_visible_s"] >= 0
    hit = client.get("/search", params={"q": "learned term weights"}).json()["hits"][0]
    assert hit["doc_id"] == "2412.00001" and hit["title"].startswith("Sparse Retrieval")


def test_crawler_merges_small_segments(tmp_path: Path) -> None:
    papers = parse_atom(FEED)
    feeds = [[replace(papers[0], id=f"2412.1{i:04d}", updated=str(i))] for i in range(5)]
    live = LiveIndex.open(tmp_path / "live", base=_base(tmp_path))
    c = Crawler(live, ReplaySource(feeds), max_segments=2)
    for _ in feeds:
        c.poll()
    crawled = [s for s in live.segments if s is not live.base]
    assert len(crawled) <= 2 and live.num_docs == 2 + 5
