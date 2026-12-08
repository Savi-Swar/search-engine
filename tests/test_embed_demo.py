"""Row ranges and chunked encoding for the 2M demo's dense vectors."""

import re
import time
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


class FakeEncoder:
    """Stands in for the bi-encoder: two numbers per text, and a pause per
    batch so that a run can be stopped by the time limit after one chunk."""

    pause_s = 0.0

    def __init__(self, model: str, **_: object) -> None:
        self.model = model

    def encode(self, batch: list[str], batch_size: int = 128) -> np.ndarray:
        time.sleep(self.pause_s)
        return np.array([[float(len(t)), 1.0] for t in batch], dtype=np.float32)


def run_main(monkeypatch: pytest.MonkeyPatch, out: Path, ids: list[str], *args: str) -> dict:
    """``embed_demo.main()`` on a fake corpus and encoder; returns the record."""
    import json
    import sys

    from search_engine import dense
    from search_engine.bench import embed, embed_demo, util

    monkeypatch.setattr(embed, "load_cs_abstracts", lambda limit, fill_other: (ids, ids))
    monkeypatch.setattr(dense, "Encoder", FakeEncoder)
    monkeypatch.setattr(util, "machine", lambda: {"fake": True})
    argv = ["embed_demo", "--n", str(len(ids)), "--out", str(out), *args]
    monkeypatch.setattr(sys, "argv", argv)
    before = set(out.glob("*.json")) if out.exists() else set()
    embed_demo.main()
    (new,) = set(out.glob("*.json")) - before
    return json.loads(new.read_text())


def test_main_records_a_stopped_run_and_its_continuation_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resume path end to end: a run stopped by --max-seconds after one
    chunk, a second run from the row it stopped at, and the build's checks
    accept the two with a first shard beside them."""
    from search_engine.bench.build_demo_dense import assemble, check_cover, check_ids, load_records
    from search_engine.bench.embed_demo import CHUNK

    n = 3 * CHUNK
    ids = [f"id{i}" for i in range(n)]
    out = tmp_path / "out"

    first = run_main(monkeypatch, out, ids, "--rows", f"0:{CHUNK // 2}")
    assert first["complete"] and first["rows_done"] == [0, CHUNK // 2]

    monkeypatch.setattr(FakeEncoder, "pause_s", 0.05)
    stopped = run_main(
        monkeypatch, out, ids, "--rows", f"{CHUNK // 2}:{n}", "--max-seconds", "0.01"
    )
    stop = CHUNK // 2 + CHUNK  # one chunk, then the limit
    assert stopped["rows_requested"] == [CHUNK // 2, n]
    assert stopped["rows_done"] == [CHUNK // 2, stop]
    assert stopped["complete"] is False
    assert stopped["ids_sha256"] == ids_sha256(ids[CHUNK // 2 : stop])
    assert stopped["corpus_ids_sha256"] == ids_sha256(ids)
    assert np.load(out / f"demo_emb_{CHUNK // 2}_{stop}.npy").shape == (CHUNK, 2)

    monkeypatch.setattr(FakeEncoder, "pause_s", 0.0)
    rest = run_main(monkeypatch, out, ids, "--rows", f"{stop}:{n}")
    assert rest["complete"] and rest["rows_done"] == [stop, n]
    assert rest["ids_sha256"] == ids_sha256(ids[stop:n])

    records = load_records(out)
    assert check_cover(records) == n
    check_ids(records, ids)
    data = assemble(records, n)
    assert data[:, 0].tolist() == [float(len(i)) for i in ids]


def test_main_refuses_a_corpus_of_another_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="corpus has 5 rows, expected 6"):
        run_main(monkeypatch, tmp_path, [f"id{i}" for i in range(5)], "--rows", "0:3", "--n", "6")
