import json
from pathlib import Path

import numpy as np
import pytest

from search_engine.bench.build_demo_dense import (
    assemble,
    check_cover,
    check_ids,
    load_records,
    recall,
)
from search_engine.bench.embed_demo import ids_sha256

IDS = [f"doc{i}" for i in range(10)]


def write_shard(d: Path, start: int, end: int, complete: bool = True, **over) -> None:
    emb = np.full((end - start, 4), start, dtype=np.float16)
    np.save(d / f"demo_emb_{start}_{end}.npy", emb)
    rec = {
        "model": "m",
        "dim": 4,
        "dtype": "float16",
        "normalized": True,
        "corpus_rows": len(IDS),
        "corpus_ids_sha256": ids_sha256(IDS),
        "rows_requested": [start, end],
        "rows_done": [start, end],
        "complete": complete,
        "ids_sha256": ids_sha256(IDS[start:end]),
        "encode_seconds": 1.0,
        **over,
    }
    (d / f"demo_emb_{start}_{end}.json").write_text(json.dumps(rec))


def test_complete_shards_assemble_in_row_order(tmp_path: Path):
    for start, end in ((6, 10), (0, 3), (3, 6)):  # written out of order
        write_shard(tmp_path, start, end)
    records = load_records(tmp_path)
    assert [r["rows_done"] for r in records] == [[0, 3], [3, 6], [6, 10]]
    assert check_cover(records) == 10
    check_ids(records, IDS)
    data = assemble(records, 10)
    assert data.dtype == np.float32 and data.shape == (10, 4) and data.flags.c_contiguous
    assert data[:, 0].tolist() == [0, 0, 0, 3, 3, 3, 6, 6, 6, 6]


@pytest.mark.parametrize(
    ("shards", "message"),
    [
        ([], "no demo_emb"),
        ([(0, 3), (5, 10)], "gap at row 3"),
        ([(0, 5), (3, 10)], "overlap at row 5"),
        ([(0, 3), (3, 6)], "end at row 6"),
        ([(2, 10)], "gap at row 0"),
    ],
)
def test_shards_that_do_not_cover_the_corpus_are_refused(tmp_path: Path, shards, message: str):
    for start, end in shards:
        write_shard(tmp_path, start, end)
    with pytest.raises(ValueError, match=message):
        check_cover(load_records(tmp_path))


def test_unfinished_or_mismatched_shards_are_refused(tmp_path: Path):
    write_shard(tmp_path, 0, 5)
    write_shard(tmp_path, 5, 10, complete=False)
    with pytest.raises(ValueError, match="not finished"):
        check_cover(load_records(tmp_path))
    write_shard(tmp_path, 5, 10, model="another")
    with pytest.raises(ValueError, match="model"):
        check_cover(load_records(tmp_path))
    write_shard(tmp_path, 5, 10, corpus_ids_sha256="0" * 64)
    with pytest.raises(ValueError, match="corpus_ids_sha256"):
        check_cover(load_records(tmp_path))


def test_ids_must_be_the_corpus_the_shards_encoded(tmp_path: Path):
    write_shard(tmp_path, 0, 5)
    write_shard(tmp_path, 5, 10, ids_sha256=ids_sha256(IDS[4:9]))  # encoded the wrong rows
    records = load_records(tmp_path)
    with pytest.raises(ValueError, match="rows 5:10 do not match"):
        check_ids(records, IDS)
    with pytest.raises(ValueError, match="not the corpus"):
        check_ids(records, [*IDS[:9], "other"])


def test_a_vector_file_of_the_wrong_shape_is_refused(tmp_path: Path):
    write_shard(tmp_path, 0, 10)
    np.save(tmp_path / "demo_emb_0_10.npy", np.zeros((9, 4), dtype=np.float16))
    with pytest.raises(ValueError, match="shape"):
        assemble(load_records(tmp_path), 10)


def test_recall_is_the_mean_overlap_per_query():
    exact = [1, 2, 3, 4, 5, 6]
    assert recall(exact, [3, 2, 1, 6, 5, 4], 3) == 1.0  # order within the top-k is free
    assert recall(exact, [1, 2, 9, 9, 9, 9], 3) == pytest.approx(2 / 6)
    assert recall(exact, [4, 5, 6, 1, 2, 3], 3) == 0.0  # right rows, wrong query
