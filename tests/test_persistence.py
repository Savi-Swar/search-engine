from pathlib import Path

import numpy as np
import pytest

from search_engine import Hnsw, InvertedIndex


def test_inverted_index_round_trip(tmp_path: Path) -> None:
    ix = InvertedIndex()
    for d, t in {"a": "the quick brown fox", "b": "quick quick dog", "c": "lazy dog"}.items():
        ix.add(d, t)
    ix.build()
    ix.save(str(tmp_path / "x.idx"))
    back = InvertedIndex.load(str(tmp_path / "x.idx"))
    assert back.num_docs == 3 and back.num_terms == ix.num_terms
    assert back.search("quick dog", k=5) == ix.search("quick dog", k=5)


def test_hnsw_round_trip(tmp_path: Path) -> None:
    x = np.random.default_rng(3).standard_normal((800, 16)).astype(np.float32)
    idx = Hnsw(x, m=8, ef_construction=64)
    idx.save(str(tmp_path / "g.hnsw"))
    back = Hnsw.load(str(tmp_path / "g.hnsw"))
    assert len(back) == 800 and back.dim == 16 and back.max_level == idx.max_level
    assert back.search_batch(x[:50], k=5, ef=32) == idx.search_batch(x[:50], k=5, ef=32)
    # A loaded index reads its vectors from the mapped file; a built one holds them.
    assert back.vectors_mapped and not idx.vectors_mapped
    assert back.memory_bytes == idx.memory_bytes


def test_hnsw_quantised_storage(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1000, 32)).astype(np.float32)
    idx = Hnsw(x, m=8, ef_construction=64)
    assert idx.storage == "f32"
    sizes = {}
    for storage in ("f32", "f16", "i8"):
        path = tmp_path / f"{storage}.hnsw"
        idx.save(str(path), storage=storage)
        sizes[storage] = path.stat().st_size
        back = Hnsw.load(str(path))
        assert back.storage == storage and back.vectors_mapped
        back.will_need()
        # The graph is the same, so most top hits survive the rounding.
        ids, _ = back.search(x[0], k=10, ef=64)
        want, _ = idx.search(x[0], k=10, ef=64)
        assert len(set(ids) & set(want)) >= 8
        # Saving without a storage keeps the one it has.
        back.save(str(tmp_path / "again.hnsw"))
        assert (tmp_path / "again.hnsw").read_bytes() == path.read_bytes()
    assert sizes["f32"] - sizes["f16"] == 1000 * 32 * 2
    assert sizes["f32"] - sizes["i8"] == 1000 * 32 * 3
    with pytest.raises(ValueError, match="storage must be"):
        idx.save(str(tmp_path / "x.hnsw"), storage="f8")
