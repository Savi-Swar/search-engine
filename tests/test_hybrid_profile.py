from search_engine.bench.hybrid_profile import brief, categorise, summarise_pyspy


def test_the_innermost_matching_frame_names_the_stage():
    # A torch frame under the serve handler under uvicorn: the sample is encoding.
    stack = "run (uvicorn/server.py);search (search_engine/serve.py);forward (torch/nn/modules.py)"
    assert categorise(stack) == "encode"
    # The handler waiting in fusion is fusion, even with the HTTP stack above it.
    assert categorise("handle (starlette/routing.py);rrf (search_engine/fusion.py)") == "rrf"
    assert categorise("select (selectors.py);run (asyncio/base_events.py)") == "http_and_loop"
    assert categorise("main (x.py)") == "other"
    # The handler's own lines, outside any search call, are not HTTP time.
    assert categorise("run (uvicorn/server.py);search (search_engine/serve.py)") == "handler"
    assert categorise("search_bm25 (search_engine/serve.py)") == "bm25"


def test_pyspy_summary_counts_samples_per_stage():
    raw = "\n".join(
        [
            "a (uvicorn/main.py);forward (torch/nn/linear.py) 6",
            "a (uvicorn/main.py);search_dense (search_engine/serve.py) 3",
            "a (uvicorn/main.py) 1",
            "garbage line without a count",
        ]
    )
    s = summarise_pyspy(raw)
    assert s["samples"] == 10
    assert s["share_by_stage"] == {"encode": 0.6, "hnsw": 0.3, "http_and_loop": 0.1}
    assert s["top_leaves"][0] == ["forward (torch/nn/linear.py)", 0.6]
    assert summarise_pyspy("") == {"samples": 0, "share_by_stage": {}, "top_leaves": []}


def test_brief_reads_the_load_harness_keys():
    r = {
        "qps": 134.0,
        "errors": 0,
        "external_latency_ms": {"p50": 236.0, "p99": 329.3},
        "server_took_ms": {"p99": 313.1},
    }
    assert brief(r) == {
        "qps": 134.0,
        "p50_ms": 236.0,
        "p99_ms": 329.3,
        "server_p99_ms": 313.1,
        "errors": 0,
    }
    assert brief({"qps": 0.0, "errors": 3, "external_latency_ms": None})["p99_ms"] is None
