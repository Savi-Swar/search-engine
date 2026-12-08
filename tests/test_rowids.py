import json
from pathlib import Path

import numpy as np
import pytest

from search_engine import Hnsw
from search_engine.bench.serve_memory import dense_files
from search_engine.rowids import RowIds, load_row_ids, save_row_ids
from search_engine.serve import Engine

IDS = ["2301.00001", "cs/0501001", "a", "naïve-ü", "x" * 40]


def test_ids_round_trip_through_a_mapped_file(tmp_path: Path):
    path = tmp_path / "ids.npy"
    save_row_ids(path, IDS)
    ids = RowIds(path)
    assert len(ids) == len(IDS)
    assert [ids[i] for i in range(len(ids))] == IDS
    assert isinstance(ids._rows, np.memmap)  # mapped, not read into memory
    # One fixed-width record per row: 40 bytes is the longest id here.
    assert ids._rows.dtype.itemsize == 40


def test_ids_that_would_not_survive_the_padding_are_refused(tmp_path: Path):
    for bad in ("", "ends-in-nul\0"):
        with pytest.raises(ValueError, match="cannot be stored"):
            save_row_ids(tmp_path / "ids.npy", ["ok", bad])


def test_a_file_that_is_not_an_id_table_is_refused(tmp_path: Path):
    np.save(tmp_path / "floats.npy", np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="1-d array of bytes"):
        RowIds(tmp_path / "floats.npy")


def test_load_picks_the_reader_by_suffix(tmp_path: Path):
    save_row_ids(tmp_path / "ids.npy", IDS)
    (tmp_path / "ids.json").write_text(json.dumps(IDS))
    assert isinstance(load_row_ids(tmp_path / "ids.npy"), RowIds)
    assert load_row_ids(tmp_path / "ids.json") == IDS


class OneHot:
    """Stands in for the bi-encoder: the query "3" encodes to row 3's vector."""

    def encode(self, texts, query: bool = False) -> np.ndarray:
        return np.eye(len(IDS), dtype=np.float32)[[int(t) for t in texts]]


def test_the_server_answers_dense_queries_from_mapped_ids(tmp_path: Path):
    save_row_ids(tmp_path / "ids.npy", IDS)
    index = Hnsw(np.eye(len(IDS), dtype=np.float32), m=4, ef_construction=16, metric="cosine")
    engine = Engine(dense=index, dense_ids=RowIds(tmp_path / "ids.npy"), encoder=OneHot())
    for row, doc_id in enumerate(IDS):
        hits = engine.search_dense(str(row), k=1)
        assert hits[0][0] == doc_id and hits[0][1] == pytest.approx(1.0)


def test_the_memory_benchmark_prefers_the_mapped_id_table(tmp_path: Path):
    assert dense_files(tmp_path) == (tmp_path / "dense.hnsw", tmp_path / "dense_ids.json")
    save_row_ids(tmp_path / "dense_ids.npy", IDS)
    assert dense_files(tmp_path) == (tmp_path / "dense.hnsw", tmp_path / "dense_ids.npy")


def test_a_two_dimensional_table_of_bytes_is_refused(tmp_path: Path):
    # Right dtype, wrong shape: one row per id is what the server indexes.
    np.save(tmp_path / "ids.npy", np.array([[b"a", b"b"], [b"c", b"d"]], dtype="S1"))
    with pytest.raises(ValueError, match=r"1-d array of bytes.*shape \(2, 2\)"):
        RowIds(tmp_path / "ids.npy")
