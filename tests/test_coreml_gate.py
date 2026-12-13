import json
from types import SimpleNamespace

import numpy as np

from search_engine.bench import coreml_gate


class FakeTok:
    def encode_batch(self, texts):
        return [SimpleNamespace(ids=list(t)) for t in texts]


class FakeEnc:
    """Unit vectors; ``tilt`` moves every vector off the reference."""

    def __init__(self, tilt=0.0, *a, **kw):
        self.tilt = tilt
        self.tokenizer = FakeTok()

    def encode(self, texts, query=False):
        v = np.array([[1.0, self.tilt]] * len(texts), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_gate_and_best_unit(tmp_path, monkeypatch):
    q = tmp_path / "queries.jsonl"
    q.write_text("".join(json.dumps({"_id": str(i), "text": "x" * i}) + "\n" for i in range(1, 30)))
    tilts = {"ALL": 0.1, "CPUAndGPU": 0.001}  # cos 0.995 fails, cos 0.9999995 passes

    def onnx(path, variant, provider="cpu", coreml_units=None, static_len=64):
        return FakeEnc(tilts.get(coreml_units, 0.0))

    monkeypatch.setattr("search_engine.dense.Encoder", lambda *a, **kw: FakeEnc())
    monkeypatch.setattr("search_engine.onnx_encoder.OnnxEncoder", onnx)
    saved = {}
    monkeypatch.setattr(coreml_gate, "save", lambda name, p: saved.update(p))
    coreml_gate.main(
        [
            "--onnx-dir",
            str(tmp_path),
            "--queries",
            str(q),
            "--units",
            "ALL",
            "CPUAndGPU",
            "--threads",
            "1",
            "--seconds",
            "0.05",
            "--static-len",
            "40",
        ]
    )
    enc = saved["encoders"]
    assert enc["onnx_cpu"]["passes_gate"]
    assert not enc["coreml_ALL"]["passes_gate"]
    assert enc["coreml_CPUAndGPU"]["passes_gate"]
    assert saved["best_passing_coreml"] == "coreml_CPUAndGPU"
    # The prefix adds tokens: with a 40-token copy, the longest queries go to the CPU.
    assert saved["queries_over_static_len"] > 0
