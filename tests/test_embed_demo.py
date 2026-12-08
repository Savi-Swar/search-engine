"""Row ranges and chunked encoding for the 2M demo's dense vectors."""

import re
from pathlib import Path

import numpy as np
import pytest

from search_engine.bench.embed_demo import (
    demo_docs,
    encode_rows,
    ids_sha256,
    parse_rows,
    shard_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def test_shards_cover_every_row_once() -> None:
    for n, k in [(2_000_000, 8), (10, 3), (5, 5), (3, 7)]:
        ranges = shard_rows(n, k)
        rows = [r for a, b in ranges for r in range(a, b)]
        assert rows == list(range(n))


def test_wrapper_rows_match_shard_rows() -> None:
    # the push script computes each part's range in shell-embedded python
    text = (ROOT / "scripts" / "kaggle-demo-embed.sh").read_text()
    assert "n * i // k}:{n * (i + 1) // k" in text
    assert shard_rows(2_000_000, 8)[3] == (750_000, 1_000_000)


def test_parse_rows_checks_bounds() -> None:
    assert parse_rows("0:250000", 2_000_000) == (0, 250_000)
    assert parse_rows("1999000:", 2_000_000) == (1_999_000, 2_000_000)
    for bad in ["5:5", "-1:3", "0:2000001", "7:3"]:
        with pytest.raises(ValueError):
            parse_rows(bad, 2_000_000)


def fake_encode(batch: list[str]) -> np.ndarray:
    return np.array([[float(len(t)), 1.0] for t in batch], dtype=np.float32)


def test_encode_rows_in_chunks_matches_one_pass() -> None:
    texts = [f"doc {i}" * (i % 4 + 1) for i in range(23)]
    emb, done, _ = encode_rows(fake_encode, texts, 3, 20, chunk=5)
    assert done == 20
    assert emb.dtype == np.float16
    np.testing.assert_array_equal(emb, fake_encode(texts[3:20]).astype(np.float16))


def test_encode_rows_stops_between_chunks_at_the_time_limit() -> None:
    ticks = iter(range(100))
    texts = [str(i) for i in range(50)]
    # each clock read advances one second (start, check, progress print): the
    # check before the second chunk reads 3 and stops with one chunk done
    emb, done, _ = encode_rows(
        fake_encode, texts, 0, 50, max_seconds=3, chunk=10, clock=lambda: next(ticks)
    )
    assert done == 10
    assert emb.shape == (10, 2)


def test_ids_sha256_depends_on_order() -> None:
    assert ids_sha256(["a", "b"]) != ids_sha256(["b", "a"])
    assert re.fullmatch(r"[0-9a-f]{64}", ids_sha256([]))


def test_kernel_placeholders_are_filled_by_the_push() -> None:
    wrapper = (ROOT / "scripts" / "kaggle-demo-embed.sh").read_text()
    filled = set(re.findall(r'-e "s/(__[A-Z_0-9]+__)/', wrapper))
    text = (ROOT / "scripts" / "kaggle_demo_embed.py").read_text()
    compile(text, "kaggle_demo_embed.py", "exec")
    used = set(re.findall(r'"(__[A-Z_0-9]+__)"', text))
    assert used == filled == {"__SHA__", "__ROWS__", "__MAX_S__"}


def test_row_count_comes_from_the_demo_build() -> None:
    # the 2021 arXiv snapshot is just short of the 2M build_demo asks for
    assert demo_docs() == 1_999_486
    assert "results/demo_build.json" in (ROOT / "scripts" / "kaggle-demo-embed.sh").read_text()
