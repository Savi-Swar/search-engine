"""The runner probe for the whole MS MARCO v2 merge's memory shape (Linux only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

from search_engine.bench import evaluator_ab, mmap_probe, util

linux = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")


@linux
def test_the_probe_maps_reads_and_writes_what_it_says(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evaluator_ab, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "results").mkdir()
    work = tmp_path / "work"
    args = argparse.Namespace(
        out="probe_test",
        dir=work,
        anon_gib=0.05,
        parts_gb=0.064,
        files=4,
        out_gb=0.032,
        every=0.05,
        save_every=0.1,
    )
    out = mmap_probe.run(args)
    assert out["phase"] == "done"
    assert out["parts_bytes"] == 4 * (16_000_000 // (8 << 20)) * (8 << 20)
    m = out["merge_like"]
    assert m["read_bytes"] == out["parts_bytes"]
    assert 0 < m["written_bytes"] <= 32_000_000
    assert out["anon_still_held"] >= int(0.05 * 2**30) - 4096
    assert out["peak"]["RssAnon"] >= int(0.05 * 2**30)
    assert not work.exists()
    assert {"write_parts", "fill_anon", "merge_like"} <= set(out["phases"])


def test_fill_anon_touches_every_page() -> None:
    buf = mmap_probe.fill_anon(5 * 4096 + 1)
    assert buf[::4096] == b"\x01" * 6
