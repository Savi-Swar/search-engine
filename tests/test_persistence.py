from pathlib import Path

import numpy as np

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
