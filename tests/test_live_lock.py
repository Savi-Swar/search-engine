"""One writer per live index directory, and a damaged manifest refused.

On 2026-12-10 two first requests to a starting demo server each built their
own Engine, so one process held two LiveIndex objects with two crawlers on one
directory; one merged away nine segments the other's manifest still named.
These tests pin the guards added after it."""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from search_engine import serve
from search_engine.live import (
    LiveIndex,
    LiveIndexClosed,
    LiveIndexDamaged,
    LiveIndexLocked,
    check_manifest,
)

pytestmark = pytest.mark.file_backend_only

HOLD = textwrap.dedent(
    """
    import sys
    from search_engine.live import LiveIndex
    li = LiveIndex.open(sys.argv[1])
    li.add("held", "held by the other process")
    li.refresh()
    print("ready", flush=True)
    sys.stdin.readline()
    """
)


def hold_in_another_process(directory: Path) -> subprocess.Popen[str]:
    p = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert p.stdout is not None and p.stdout.readline().strip() == "ready"
    return p


def test_a_second_process_is_refused_while_the_first_has_the_directory(tmp_path: Path):
    p = hold_in_another_process(tmp_path)
    try:
        with pytest.raises(LiveIndexLocked, match=f"pid {p.pid}"):
            LiveIndex.open(tmp_path)
    finally:
        assert p.stdin is not None
        p.stdin.write("\n")
        p.stdin.close()
        p.wait(30)
    # Once it has exited the directory is free, and its writes are there.
    with LiveIndex.open(tmp_path) as li:
        assert li.contains("held")


def test_a_killed_writer_does_not_leave_the_directory_locked(tmp_path: Path):
    p = hold_in_another_process(tmp_path)
    os.kill(p.pid, signal.SIGKILL)
    p.wait(30)
    with LiveIndex.open(tmp_path) as li:  # the kernel dropped the lock with the process
        assert li.contains("held")


def test_a_second_instance_in_the_same_process_is_refused(tmp_path: Path):
    first = LiveIndex.open(tmp_path)
    with pytest.raises(LiveIndexLocked, match="already open for writing"):
        LiveIndex.open(tmp_path)
    first.add("a", "alpha")
    first.refresh()
    first.close()
    with LiveIndex.open(tmp_path) as second:
        assert second.contains("a")
    LiveIndex.open(tmp_path).close()  # the with block released it


def test_an_index_that_is_dropped_releases_the_directory(tmp_path: Path):
    LiveIndex.open(tmp_path).add("a", "alpha")
    LiveIndex.open(tmp_path).close()


def damaged(tmp_path: Path) -> Path:
    with LiveIndex.open(tmp_path) as li:
        for d in ("a", "b", "c"):
            li.add(d, f"alpha {d}")
            li.refresh()
    for suffix in (".idx", ".jsonl"):
        (tmp_path / f"seg-000001{suffix}").unlink()
    return tmp_path


def test_a_manifest_naming_missing_segments_is_refused(tmp_path: Path):
    damaged(tmp_path)
    with pytest.raises(LiveIndexDamaged, match=r"1 segment\(s\).*seg-000001"):
        check_manifest(tmp_path)
    with pytest.raises(LiveIndexDamaged, match="seg-000001") as refused:
        LiveIndex.open(tmp_path)
    # The refusal released the lock, even while the traceback (and with it the
    # half-opened index) is still alive: a repair tool can open the directory.
    assert refused.tb is not None
    (tmp_path / "manifest.json").write_text('{"next": 3, "segments": ["seg-000000", "seg-000002"]}')
    with LiveIndex.open(tmp_path) as li:
        assert sorted(d for d, _ in li.search("alpha")) == ["a", "c"]


def test_the_server_refuses_to_start_on_a_damaged_live_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    damaged(tmp_path)
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    with pytest.raises(LiveIndexDamaged), TestClient(serve.create_app()):
        pass


def test_concurrent_first_requests_build_one_engine(monkeypatch: pytest.MonkeyPatch):
    built = []

    def slow_from_env() -> serve.Engine:
        built.append(threading.get_ident())
        time.sleep(0.5)  # the demo's index takes tens of seconds to load
        return serve.Engine()

    monkeypatch.setattr(serve.Engine, "from_env", staticmethod(slow_from_env))
    client = TestClient(serve.create_app())
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda: codes.append(client.get("/health").status_code))
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert codes == [200] * 6
    assert len(built) == 1


def test_writes_after_close_are_refused_and_searches_still_work(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    li.add("a", "alpha")
    li.refresh()
    li.close()
    for write in (
        lambda: li.add("b", "beta"),
        lambda: li.delete("a"),
        li.refresh,
        li.merge,
    ):
        with pytest.raises(LiveIndexClosed, match="was closed"):
            write()
    assert [d for d, _ in li.search("alpha")] == ["a"]
    with LiveIndex.open(tmp_path) as again:  # the next writer is not raced
        assert again.num_docs == 1


def test_a_second_server_on_a_held_directory_fails_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    held = LiveIndex.open(tmp_path)
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    with pytest.raises(LiveIndexLocked), TestClient(serve.create_app()):
        pass
    held.close()
    with TestClient(serve.create_app()) as client:  # free again: it starts
        assert client.get("/health").status_code == 200


def test_a_crawler_that_fails_to_start_releases_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(serve, "start_crawler", broken)
    monkeypatch.setenv("SE_LIVE_INDEX", str(tmp_path))
    monkeypatch.setenv("SE_CRAWL_INTERVAL", "300")
    with pytest.raises(OSError, match="no network") as failed, TestClient(serve.create_app()):
        pass
    assert failed.tb is not None  # the failed Engine may still be referenced
    LiveIndex.open(tmp_path).close()


def test_close_waits_for_a_write_in_progress_before_releasing(tmp_path: Path):
    li = LiveIndex.open(tmp_path)
    write = li._write_segment
    entered = threading.Event()

    def slow_write(docs):  # a refresh that takes a while to write its segment
        entered.set()
        time.sleep(1.0)
        return write(docs)

    li._write_segment = slow_write  # type: ignore[method-assign]
    li.add("a", "alpha")
    refresher = threading.Thread(target=li.refresh)
    refresher.start()
    assert entered.wait(10)
    closer = threading.Thread(target=li.close)
    closer.start()
    time.sleep(0.2)
    # close() is waiting for the refresh, so the directory is still held.
    assert closer.is_alive()
    with pytest.raises(LiveIndexLocked):
        LiveIndex.open(tmp_path)
    refresher.join(10)
    closer.join(10)
    with LiveIndex.open(tmp_path) as again:  # released only once the write finished
        assert again.contains("a")
