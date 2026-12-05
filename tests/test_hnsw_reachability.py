import json
import sys
from pathlib import Path

import numpy as np
import pytest

from search_engine.bench import hnsw_reachability as hr


def run(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["hnsw_reachability", *args])
    hr.main()


def test_build_load_report_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 32)).astype(np.float32)
    q = x[:50] + 0.01 * rng.standard_normal((50, 32)).astype(np.float32)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    truth = np.argsort(-(qn @ xn.T), axis=1)[:, :10]
    vec = tmp_path / "v.npy"
    np.save(vec, x)
    np.save(tmp_path / "v.queries.npy", q)
    np.save(tmp_path / "v.truth10.npy", truth)
    out = tmp_path / "out"
    out.mkdir()
    graph = tmp_path / "g.hnsw"
    common = ["--vectors", str(vec), "--efs", "10", "40", "--repeats", "1"]
    run(monkeypatch, "build", *common, "--save", str(graph), "--out", str(out / "build_old.json"))
    for r in (1, 2):
        for label in ("before", "after"):
            run(
                monkeypatch,
                "load",
                *common,
                "--load",
                str(graph),
                "--out",
                str(out / f"load_{label}_{r}.json"),
            )
    run(monkeypatch, "build", *common, "--out", str(out / "build_new.json"))
    run(monkeypatch, "build", *common, "--out", str(out / "build_new_2.json"))
    res_path = tmp_path / "r.json"
    run(monkeypatch, "report", "--src", str(out), "--out", str(res_path))
    res = json.loads(res_path.read_text())
    assert [row["ef"] for row in res["summary"]] == [10, 40]
    # a saved graph was already repaired when built, so loading finds nothing
    assert res["old_graph"]["unreachable_before_repair"] == 0
    assert res["fresh_build"]["unreachable"] == 0
    # the fixed insert never makes a self-link, so neither build nor load removes one
    assert res["old_graph"]["self_links_removed"] == 0
    assert res["fresh_build"]["self_links_removed"] == 0
    assert res["fresh_build_2"]["self_links_removed"] == 0
    for row in res["summary"]:
        assert row["recall_before"] == row["recall_after"]
        assert row["recall_fresh_build_2"] is not None
        assert 0.9 <= row["recall_after"] <= 1.0
    assert res["summary"][1]["recall_after"] >= 0.99
