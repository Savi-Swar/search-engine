"""The compiled generator's Python driver: the schedule it hands the binary,
the rows it builds, and (when the binary is built) a run against its null server."""

import asyncio
import random
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from search_engine.bench import loadgen
from search_engine.bench.load import arrivals, closed_summary, open_summary
from search_engine.bench.load import run_open as python_run_open
from search_engine.bench.xproc_scale import free_port, wait_healthy

QUERIES = ["alpha beta", "gamma & delta", "épsilon?", "alpha beta"]


def test_addr_and_paths() -> None:
    assert loadgen.addr("http://127.0.0.1:8011") == "127.0.0.1:8011"
    with pytest.raises(ValueError):
        loadgen.addr("https://x:1")
    with pytest.raises(ValueError):
        loadgen.addr("http://127.0.0.1")
    paths = loadgen.search_paths(QUERIES, "bm25", 10)
    q = parse_qs(urlsplit(paths[1]).query)
    assert urlsplit(paths[1]).path == "/search"
    assert q == {"q": ["gamma & delta"], "mode": ["bm25"], "k": ["10"]}


def test_core_lists() -> None:
    assert loadgen.cpu_set("0-2,5") == {0, 1, 2, 5}
    assert loadgen.cpu_count("3") == 1 and loadgen.cpu_count(None) is None
    assert loadgen.pin_command("0-2") == ["taskset", "-c", "0-2"]
    assert loadgen.pin_command(None) == []


def fake_execute(captured: dict, output: dict, cpu: float = 1.5):
    def execute(spec: dict, cpus: str | None = None, threads: int = 1) -> tuple[dict, float]:
        captured.update(spec=spec, cpus=cpus, threads=threads)
        return output, cpu

    return execute


def test_open_loop_sends_the_python_generators_schedule(monkeypatch) -> None:
    captured: dict = {}
    out = {"records": [], "finished_at": [], "send_lag_ms": [], "took_ms": [], "wall_s": 3.0}
    monkeypatch.setattr(loadgen, "execute", fake_execute(captured, out))
    loadgen.run_open("http://127.0.0.1:9", QUERIES, "bm25", 10, 50.0, 2.0, 1.0, seed=7)
    spec = captured["spec"]
    # load.run_open draws the arrivals, then one rng.choice of the queries per arrival.
    rng = random.Random(7)
    offsets = arrivals(50.0, 3.0, rng)
    picks = [rng.choice(QUERIES) for _ in offsets]
    assert spec["offsets"] == offsets
    sent = [parse_qs(urlsplit(spec["paths"][i]).query)["q"][0] for i in spec["picks"]]
    assert sent == picks
    assert spec["kind"] == "open" and spec["addr"] == "127.0.0.1:9"
    assert (spec["warmup"], spec["seconds"], spec["max_in_flight"]) == (1.0, 2.0, 512)


def test_rows_are_summarised_by_the_shared_code(monkeypatch) -> None:
    captured: dict = {}
    closed_out = {
        "external_ms": [1.0, 2.0, 3.0],
        "took_ms": [0.5, 0.5],
        "errors": 1,
        "retries": 2,
        "wall_s": 2.0,
    }
    monkeypatch.setattr(loadgen, "execute", fake_execute(captured, closed_out, cpu=3.0))
    row = loadgen.run_closed("http://h:1", QUERIES, "bm25", 10, 8, 2.0, 1.0, cpus="2-3")
    expect = closed_summary("bm25", 10, 8, 2.0, 1.0, [1.0, 2.0, 3.0], [0.5, 0.5], 1, 2.0, 3.0)
    assert {k: row[k] for k in expect} == expect
    assert row["client_cpu_pct"] == 100.0  # 3 CPU s over 3 s
    assert row["generator"] == "rust" and row["generator_core_share"] == 0.5
    assert row["generator_retries"] == 2
    assert captured["cpus"] == "2-3"
    assert len(captured["spec"]["sequence"]) == loadgen.SEQUENCE_LEN

    open_out = {
        "records": [[0.1, 4.0, 200], [0.2, None, -1], [0.3, None, -2]],
        "finished_at": [0.2],
        "send_lag_ms": [0.1, 0.2],
        "took_ms": [1.0],
        "retries": 0,
        "wall_s": 5.0,
    }
    monkeypatch.setattr(loadgen, "execute", fake_execute(captured, open_out, cpu=1.0))
    row = loadgen.run_open("http://h:1", QUERIES, "bm25", 10, 3.0, 1.0, 0.0)
    expect = open_summary(
        "bm25",
        10,
        3.0,
        1.0,
        1,
        512,
        [(0.1, 4.0, 200), (0.2, None, -1), (0.3, None, -2)],
        [0.2],
        [0.1, 0.2],
        [1.0],
        5.0,
        1.0,
    )
    assert {k: row[k] for k in expect} == expect
    assert row["failed"] == {"shed": 1, "unfinished": 1}
    assert row["generator_retries"] == 0


def test_other_paths_are_sent_as_given(monkeypatch) -> None:
    captured: dict = {}
    out = {"external_ms": [], "took_ms": [], "errors": 0, "wall_s": 1.0}
    monkeypatch.setattr(loadgen, "execute", fake_execute(captured, out))
    loadgen.run_closed("http://h:1", QUERIES, "bm25", 10, 1, 1.0, 0.0, paths=["/health"])
    assert captured["spec"]["paths"] == ["/health"]
    assert set(captured["spec"]["sequence"]) == {0}


def test_several_urls_go_to_the_generator_as_addresses(monkeypatch) -> None:
    captured: dict = {}
    out = {"external_ms": [], "took_ms": [], "errors": 0, "wall_s": 1.0}
    monkeypatch.setattr(loadgen, "execute", fake_execute(captured, out))
    loadgen.run_closed(["http://h:1", "http://h:2"], QUERIES, "bm25", 10, 4, 1.0, 0.0)
    assert captured["spec"]["addrs"] == ["h:1", "h:2"]
    assert captured["spec"]["addr"] == "h:1"
    loadgen.run_closed("http://h:3", QUERIES, "bm25", 10, 4, 1.0, 0.0)
    assert captured["spec"]["addrs"] == ["h:3"]


def test_several_urls_need_the_compiled_generator() -> None:
    import argparse

    from search_engine.bench.xproc_scale import closed_row

    args = argparse.Namespace(generator="python")
    with pytest.raises(ValueError, match="--generator rust"):
        closed_row(["http://h:1", "http://h:2"], QUERIES, args, None, 1)


def test_a_missing_binary_says_how_to_build_it(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SE_LOADGEN", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="cargo build --release -p loadgen"):
        loadgen.binary()


built = pytest.mark.skipif(
    not loadgen.BINARY.is_file(), reason="se-loadgen not built (cargo build --release -p loadgen)"
)


@built
def test_against_the_null_server() -> None:
    port = free_port()
    server = loadgen.null_server(port)
    try:
        url = f"http://127.0.0.1:{port}"
        wait_healthy(url, timeout=30)
        row = loadgen.run_closed(url, QUERIES, "bm25", 10, 4, 0.5, 0.2)
        assert row["errors"] == 0 and row["requests"] > 50
        assert row["generator_retries"] == 0
        assert row["server_took_ms"]["p50"] == 0.0
        assert row["client_cpu_pct"] > 0
        row = loadgen.run_open(url, QUERIES, "bm25", 10, 200.0, 1.0, 0.2)
        assert row["failed"] == {} and row["ok"] == row["offered"] > 100
        assert row["sustained_share"] > 0.95
        # The same schedule as the Python generator: the same number offered.
        py = asyncio.run(python_run_open(url, QUERIES, "bm25", 10, 200.0, 1.0, 0.2))
        assert py["offered"] == row["offered"]
    finally:
        server.terminate()
        server.wait()


@built
def test_null_server_answers_plain_http() -> None:
    port = free_port()
    server = loadgen.null_server(port)
    try:
        t0 = time.perf_counter()
        while True:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/anything", timeout=1)
                break
            except httpx.HTTPError:
                assert time.perf_counter() - t0 < 10
                time.sleep(0.05)
        assert r.json() == {"took_ms": 0.0}
    finally:
        server.terminate()
        server.wait()
