"""The query encoder on a Mac's GPU and Neural Engine: embedding gate and
per-query speed, CoreML against ONNX on the CPU and torch.

Encodes every query of a BEIR ``queries.jsonl`` one at a time, as the server
does, with torch (CPU, the reference), ONNX Runtime on the CPU, and ONNX
Runtime's CoreML provider for each ``--units`` setting (the static copy from
``onnx_encoder.make_static``). For each it reports the cosine to torch per
query (the gate is the minimum), how many queries were longer than the static
length and so went to the CPU, single-query latency, and calls per second at
``--threads`` threads for ``--seconds``.

    uv run --group bench python -m search_engine.bench.coreml_gate \\
        --onnx-dir data/demo/onnx/bge-small --queries data/beir/scidocs/queries.jsonl

Writes ``results/<out>.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from search_engine.bench.onnx_encoder_eval import cosines, pct, rate
from search_engine.bench.util import machine, save


def per_query(encode, queries: list[str]) -> tuple[np.ndarray, list[float]]:
    vecs, ms = [], []
    for q in queries:
        t0 = time.perf_counter()
        vecs.append(encode([q], query=True)[0])
        ms.append((time.perf_counter() - t0) * 1e3)
    return np.stack(vecs), ms


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx-dir", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--units", nargs="+", default=["ALL", "CPUAndGPU", "CPUAndNeuralEngine"])
    ap.add_argument("--static-len", type=int, default=64)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--gate", type=float, default=0.9999)
    ap.add_argument("--out", default="coreml_gate_mac")
    args = ap.parse_args(argv)

    from search_engine.dense import DEFAULT_MODEL, Encoder
    from search_engine.onnx_encoder import OnnxEncoder

    queries = [json.loads(line)["text"] for line in args.queries.open()]
    encoders: dict[str, object] = {"torch": Encoder(DEFAULT_MODEL, device="cpu")}
    encoders["onnx_cpu"] = OnnxEncoder(args.onnx_dir, "fp32", provider="cpu")
    start_s = {}
    for u in args.units:
        t0 = time.perf_counter()
        encoders[f"coreml_{u}"] = OnnxEncoder(
            args.onnx_dir, "fp32", provider="coreml", coreml_units=u, static_len=args.static_len
        )
        start_s[u] = time.perf_counter() - t0
    tok = encoders["onnx_cpu"].tokenizer  # type: ignore[attr-defined]
    from search_engine.dense import QUERY_PREFIX

    prefix = QUERY_PREFIX.get(DEFAULT_MODEL, "")
    lengths = [len(e.ids) for e in tok.encode_batch([prefix + q for q in queries])]
    over = sum(n > args.static_len for n in lengths)

    out: dict = {
        "machine": machine(),
        "queries": len(queries),
        "static_len": args.static_len,
        "queries_over_static_len": over,
        "token_lengths": {"p50": pct(lengths, 0.5), "p99": pct(lengths, 0.99), "max": max(lengths)},
        "session_start_s": start_s,
        "gate_min_cosine": args.gate,
        "encoders": {},
    }
    ref = None
    for name, e in encoders.items():
        enc = e.encode  # type: ignore[attr-defined]
        for q in queries[:20]:  # warm
            enc([q], query=True)
        vecs, ms = per_query(enc, queries)
        if ref is None:
            ref = vecs
        r = {
            "single_ms": {"p50": pct(ms, 0.5), "p90": pct(ms, 0.9), "p99": pct(ms, 0.99)},
            "vs_torch": cosines(ref, vecs),
            "rate": [
                rate(
                    lambda i, enc=enc: enc([queries[i]], query=True), len(queries), t, args.seconds
                )
                for t in args.threads
            ],
        }
        if name != "torch":
            r["passes_gate"] = r["vs_torch"]["min"] >= args.gate
        out["encoders"][name] = r
        print(name, json.dumps(r), flush=True)
    passing = [
        n for n, r in out["encoders"].items() if n.startswith("coreml_") and r["passes_gate"]
    ]
    best = max(passing, key=lambda n: out["encoders"][n]["rate"][-1]["calls_per_s"], default=None)
    out["best_passing_coreml"] = best
    print("best_passing_coreml", best, flush=True)
    save(args.out, out)


if __name__ == "__main__":
    main()
