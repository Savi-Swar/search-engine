"""bench/query_cost.py: the stack buckets and the in-process stages."""

from __future__ import annotations

import argparse

import pytest

from search_engine import InvertedIndex
from search_engine.bench import query_cost
from search_engine.bench.query_cost import (
    cpu_topology,
    group_of,
    in_process,
    parse_perf_report,
    served_row,
    summarize_perf,
)

BY_DSO = """\
# To display the perf.data header info, please use --header/--header-only options.
#
# Samples: 20K of event 'cpu-clock:ppp'
# Overhead  Shared Object
# ........  ....................................
#
    52.10%  _core.abi3.so
    30.00%  python3.12
     8.40%  [kernel.kallsyms]
     5.00%  libc.so.6
     3.00%  _pydantic_core.cpython-312-x86_64-linux-gnu.so
     1.50%  _json.cpython-312-x86_64-linux-gnu.so
"""

BY_SYM = """\
# Overhead  Shared Object      Symbol
    40.00%  _core.abi3.so      [.] searchcore::inverted_index::InvertedIndex::search_with
     9.00%  python3.12         [.] _PyEval_EvalFrameDefault
"""


def test_perf_objects_are_grouped() -> None:
    assert group_of("_core.abi3.so") == "rust_extension"
    assert group_of("python3.12") == "python_interpreter"
    assert group_of("[kernel.kallsyms]") == "kernel"
    assert group_of("libc.so.6") == "libc"
    assert group_of("_pydantic_core.cpython-312-x86_64-linux-gnu.so") == "pydantic_core"
    assert group_of("_json.cpython-312-x86_64-linux-gnu.so") == "other"
    assert [p for p, _ in parse_perf_report(BY_DSO)] == [52.1, 30.0, 8.4, 5.0, 3.0, 1.5]
    s = summarize_perf(BY_DSO, BY_SYM)
    assert s["groups"]["rust_extension"] == 0.521
    assert s["groups"]["other"] == 0.015
    assert abs(sum(s["groups"].values()) - 1) < 1e-9
    assert s["top_symbols"][0] == [
        0.4,
        "_core.abi3.so [.] searchcore::inverted_index::InvertedIndex::search_with",
    ]


def test_in_process_times_every_stage_for_every_query() -> None:
    ix = InvertedIndex()
    for i in range(50):
        ix.add(f"d{i}", f"apple banana word{i % 7} cherry {'apple ' * (i % 3)}")
    ix.build()
    queries = ["apple", "banana cherry", "word3 apple"]
    out = in_process(ix, queries, 5, rounds=2)
    assert set(out["stages"]) == {"rust", "search", "handler", "serialize"}
    for stage in out["stages"].values():
        assert len(stage["rounds"]) == 2
        assert all(r["n"] == len(queries) for r in stage["rounds"])
        assert stage["mean_ms"] >= 0
    assert out["work_per_query"]


def test_served_row_gives_cpu_milliseconds_per_query(monkeypatch) -> None:
    args = argparse.Namespace(k=10, seconds=1, warmup=0, client_cpus=None)
    rows = iter(
        [
            {"qps": 635.0, "server_cpu_cores": 2.8},
            {"qps": 0.0, "server_cpu_cores": 2.8},
            {"qps": 100.0, "server_cpu_cores": None},
        ]
    )
    monkeypatch.setattr(query_cost, "with_server_cpu", lambda procs, fn: next(rows))
    # 2.8 cores busy for 635 queries a second: 2.8 / 635 s = 4.41 ms each
    row = served_row("http://unused", [], args, None, 8)
    assert row["server_cpu_ms_per_query"] == pytest.approx(4.4094, abs=1e-4)
    assert served_row("http://unused", [], args, None, 8)["server_cpu_ms_per_query"] is None
    assert served_row("http://unused", [], args, None, 8)["server_cpu_ms_per_query"] is None


def test_cpu_topology_is_lines_or_empty(monkeypatch) -> None:
    assert all(isinstance(line, str) for line in cpu_topology())

    def missing(*a, **k):
        raise FileNotFoundError("lscpu")

    monkeypatch.setattr(query_cost.subprocess, "run", missing)
    assert cpu_topology() == []
