"""scripts/raw_path_time.py: the timing of one index by one build, and the
pairing of base and new runs in the order they ran."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_index_scale import corpus, write_beir

from search_engine import InvertedIndex

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location(
    "raw_path_time", ROOT / "scripts" / "raw_path_time.py"
)
raw_path_time = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw_path_time)


def run(label: str, ms: float, top: str = "t", sha: str | None = None) -> dict:
    return {
        "label": label,
        "sha": sha or label * 3,
        "queries": 2,
        "k": 10,
        "top_k_sha256": top,
        "ms_median": ms,
    }


def test_pairs_are_read_in_run_order_and_split_by_who_went_first() -> None:
    # base new | new base | new base | base new
    runs = [run("base", 2.0), run("new", 2.2), run("new", 2.0), run("base", 2.0)]
    runs += [run("new", 3.0), run("base", 2.0), run("base", 4.0), run("new", 4.4)]
    s = raw_path_time.summarize(runs)
    assert s["order"] == ["base", "new", "new", "base", "new", "base", "base", "new"]
    assert [p["first"] for p in s["pairs"]] == ["base", "new", "new", "base"]
    assert [p["ratio"] for p in s["pairs"]] == pytest.approx([1.1, 1.0, 1.5, 1.1])
    assert s["ratio_by_first"] == pytest.approx({"base": 1.1, "new": 1.25})
    assert s["ratio_median"] == pytest.approx(1.1)
    assert (s["ratio_min"], s["ratio_max"]) == pytest.approx((1.0, 1.5))
    assert s["sha"] == {"base": ["basebasebase"], "new": ["newnewnew"]}
    assert s["same_top_k"] is True and s["queries"] == [2] and s["k"] == [10]
    assert s["runs"] == runs


def test_a_different_top_k_from_either_build_shows() -> None:
    runs = [run("base", 2.0), run("new", 2.0, top="other")]
    assert raw_path_time.summarize(runs)["same_top_k"] is False


def test_a_pair_must_hold_one_run_of_each_build() -> None:
    with pytest.raises(ValueError, match="one base and one new"):
        raw_path_time.summarize([run("base", 1.0), run("base", 1.0)])
    with pytest.raises(ValueError, match="odd"):
        raw_path_time.summarize([run("base", 1.0)])
    assert raw_path_time.summarize([])["ratio_median"] is None


def test_judged_queries_are_the_ones_with_a_judgement_in_id_order(tmp_path: Path) -> None:
    write_beir(tmp_path, "toy", corpus(50))
    got = raw_path_time.judged_queries(tmp_path / "toy", "test")
    assert got == [("q1", "rare"), ("q2", "seventh third")]


def test_time_and_summary_from_the_command_line(tmp_path: Path) -> None:
    write_beir(tmp_path, "toy", corpus(700))
    ix = InvertedIndex()
    for doc_id, text in corpus(700):
        ix.add(doc_id, text)
    ix.build()
    index = tmp_path / "toy.idx"
    ix.save(str(index))
    script = str(ROOT / "scripts" / "raw_path_time.py")
    files = []
    for i, label in enumerate(["base", "new"]):
        out = tmp_path / f"raw_path_{i}.json"
        cmd = [sys.executable, script, "time", str(index), str(tmp_path / "toy")]
        cmd += ["--label", label, "--sha", f"sha-{label}", "--rounds", "2", "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True)
        files.append(out)
    one = json.loads(files[0].read_text())
    assert one["label"] == "base" and one["sha"] == "sha-base"
    assert one["queries"] == 2 and one["k"] == 10 and len(one["ms_per_query_by_round"]) == 2
    assert one["index_bytes"] == index.stat().st_size
    assert Path(one["package"]).name == "search_engine"
    summary = tmp_path / "check.json"
    cmd = [sys.executable, script, "summary", *map(str, files), "--out", str(summary)]
    done = subprocess.run(cmd, check=True, capture_output=True, text=True)
    s = json.loads(summary.read_text())
    assert s["same_top_k"] is True and len(s["pairs"]) == 1 and s["pairs"][0]["first"] == "base"
    assert s["sha"] == {"base": ["sha-base"], "new": ["sha-new"]}
    assert "machine" in s and "new over base" in done.stderr


def test_the_check_script_runs_base_and_new_in_a_balanced_order() -> None:
    text = (ROOT / "scripts" / "raw-path-check.sh").read_text()
    order = next(line for line in text.splitlines() if line.startswith("for arm in"))
    arms = order.removeprefix("for arm in ").removesuffix("; do").split()
    assert arms == ["base", "new", "new", "base", "new", "base", "base", "new"]
    # each build leads two of the four pairs
    assert [arms[i] for i in range(0, 8, 2)].count("base") == 2
    assert "raw_path_[1-8].json" in text
