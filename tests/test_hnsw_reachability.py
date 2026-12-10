import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def run(*args: str) -> None:
    """One step of the bench, in its own process on one Rayon thread: a
    single-threaded build inserts in order and takes its levels from the seed,
    so every build of the same vectors is the same graph and recall is one
    fixed number. With parallel inserts it varies from build to build (0.988
    to 1.0 at ef 40 on these vectors), so a bound on it was a coin flip; the
    parallel-insert races themselves are tested in Rust (hnsw.rs)."""
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "search_engine.bench.hnsw_reachability", *args]
    subprocess.run(cmd, env=env, check=True)  # pytest shows its output on failure


def test_build_load_report_round_trip(tmp_path: Path) -> None:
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
    run("build", *common, "--save", str(graph), "--out", str(out / "build_old.json"))
    for r in (1, 2):
        for label in ("before", "after"):
            run(
                "load",
                *common,
                "--load",
                str(graph),
                "--out",
                str(out / f"load_{label}_{r}.json"),
            )
    run("build", *common, "--out", str(out / "build_new.json"))
    run("build", *common, "--out", str(out / "build_new_2.json"))
    res_path = tmp_path / "r.json"
    run("report", "--src", str(out), "--out", str(res_path))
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
        # one thread: the saved, reloaded and both fresh builds are one graph
        assert row["recall_fresh_build"] == row["recall_after"]
        assert row["recall_fresh_build_2"] == row["recall_after"]
    assert res["summary"][1]["recall_after"] >= 0.99  # 0.996 on every run
