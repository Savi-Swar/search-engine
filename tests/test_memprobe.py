import os
from pathlib import Path

from search_engine.bench.memprobe import cache_resident, evict, memory


def test_memory_of_this_process() -> None:
    m = memory(os.getpid())
    assert m["resident"] > 0 and m["footprint"] > 0
    assert m["peak_footprint"] >= m["footprint"] or m["peak_footprint"] == 0


def test_cache_residency_is_a_share_and_eviction_never_raises(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    f.write_bytes(os.urandom(1 << 20))
    f.read_bytes()
    share = cache_resident(f)
    assert 0.0 <= share <= 1.0
    evict(f)  # how much is dropped depends on the file system; it must not fail
    assert 0.0 <= cache_resident(f) <= 1.0
    empty = tmp_path / "e.bin"
    empty.write_bytes(b"")
    assert cache_resident(empty) == 0.0
    evict(empty)
