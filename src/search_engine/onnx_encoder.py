"""The demo's bi-encoder run by ONNX Runtime instead of torch.

``export`` writes the model as an ONNX graph that returns the normalised CLS
embedding (bge-small's pooling: the CLS token, then L2 normalisation), next to
the model's own ``tokenizer.json``; ``quantize`` writes a dynamic int8 copy
(weights int8, activations quantised per call). ``OnnxEncoder`` encodes with
it and never imports torch: the tokenizer is the ``tokenizers`` library on the
same ``tokenizer.json`` (lowercasing, WordPiece, ``[CLS]``/``[SEP]``), with
truncation at ``max_seq_length`` tokens as ``dense.Encoder`` sets it.

    uv run --group bench python -m search_engine.onnx_encoder data/onnx/bge-small

``make_static`` writes a copy with the shape fixed at one row of ``length``
tokens. On a Mac, ``provider="coreml"`` (or ``SE_ONNX_PROVIDER=coreml``) runs
that copy through ONNX Runtime's CoreML provider (the GPU and Neural Engine,
``coreml_units`` / ``SE_ONNX_COREML_UNITS``: ``ALL``, ``CPUAndGPU``,
``CPUAndNeuralEngine`` or ``CPUOnly``) for each text of at most ``length``
tokens, padded with a zero attention mask; longer texts go to the CPU session.
CoreML runs one call at a time, so ``provider="hybrid"`` (``SE_ONNX_PROVIDER=hybrid``)
sends a short text to CoreML only when no other call is using it and to the
CPU session otherwise: the two run side by side. ``counts`` records how many
texts took each path.
A static shape matters: on the dynamic graph CoreML takes the nodes in about
30 pieces with CPU work between them, on the static one in 4.

Exporting needs torch and transformers (the ``bench`` group), and
``make_static`` needs onnx; encoding needs only onnxruntime, tokenizers and
numpy.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from search_engine.dense import DEFAULT_MODEL, QUERY_PREFIX

FP32 = "model.onnx"
INT8 = "model.int8.onnx"
TOKENIZER = "tokenizer.json"
STATIC = "model.static{}.onnx"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
COREML_UNITS = ("ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly")


def export(out: str | Path, model: str = DEFAULT_MODEL, opset: int = 17) -> Path:
    """``out/model.onnx`` (inputs ``input_ids``, ``attention_mask``,
    ``token_type_ids``, dynamic batch and length; output ``embedding``) and
    ``out/tokenizer.json``."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model)
    hf = AutoModel.from_pretrained(model, attn_implementation="eager").eval()

    class ClsEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = hf

        def forward(self, input_ids, attention_mask, token_type_ids):
            h = self.m(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(h, p=2.0, dim=-1)

    dummy = tok(
        ["a query", "a longer second query for the export"], padding=True, return_tensors="pt"
    )
    args = tuple(dummy[k] for k in INPUTS)
    axes = {k: {0: "batch", 1: "seq"} for k in INPUTS} | {"embedding": {0: "batch"}}
    path = out / FP32
    kw = dict(input_names=list(INPUTS), output_names=["embedding"], opset_version=opset)
    with torch.no_grad():
        try:
            torch.onnx.export(
                ClsEmbedding(), args, str(path), dynamic_axes=axes, dynamo=False, **kw
            )
        except (TypeError, RuntimeError, NotImplementedError) as exc:
            # A torch without the TorchScript exporter: the dynamo one.
            print(f"TorchScript export unavailable ({exc}); using dynamo=True")
            torch.onnx.export(ClsEmbedding(), args, str(path), dynamic_axes=axes, dynamo=True, **kw)
    tok.backend_tokenizer.save(str(out / TOKENIZER))
    return path


def make_static(out: str | Path, length: int = 64) -> Path:
    """``out/model.static{length}.onnx``: ``model.onnx`` with every input fixed
    at shape ``(1, length)``, for the CoreML provider."""
    import onnx
    from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_input_shape_fixed

    out = Path(out)
    m = onnx.load(str(out / FP32))
    for i in m.graph.input:
        make_input_shape_fixed(m.graph, i.name, [1, length])
    fix_output_shapes(m)
    path = out / STATIC.format(length)
    onnx.save(m, str(path))
    return path


def quantize(out: str | Path) -> Path:
    """``out/model.int8.onnx``: dynamic int8 quantisation of ``out/model.onnx``."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = Path(out)
    quantize_dynamic(str(out / FP32), str(out / INT8), weight_type=QuantType.QInt8)
    return out / INT8


class OnnxEncoder:
    """Drop-in for ``dense.Encoder.encode`` on an exported model directory.

    ``variant`` is ``"fp32"`` or ``"int8"``; ``threads`` is ONNX Runtime's
    intra-op thread count (0 or None: its default, one per physical core; the
    environment variable ``SE_ONNX_THREADS`` overrides None); ``spin`` False
    stops its idle intra-op threads from spin-waiting between calls, which
    otherwise keeps cores busy that other threads of the process (the event
    loop, other requests) could use (``SE_ONNX_SPIN=0`` sets it when None)."""

    def __init__(
        self,
        path: str | Path,
        variant: str = "fp32",
        model: str = DEFAULT_MODEL,
        max_seq_length: int = 256,
        threads: int | None = None,
        spin: bool | None = None,
        provider: str | None = None,
        coreml_units: str | None = None,
        static_len: int | None = None,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(path)
        self.model_name = model
        self.variant = variant
        self.tokenizer = Tokenizer.from_file(str(d / TOKENIZER))
        self.tokenizer.enable_truncation(max_length=max_seq_length)
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        if threads is None and os.environ.get("SE_ONNX_THREADS"):
            threads = int(os.environ["SE_ONNX_THREADS"])
        opts.intra_op_num_threads = threads or 0
        if spin is None:
            spin = os.environ.get("SE_ONNX_SPIN", "1") != "0"
        self.spin = spin
        if not spin:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        file = {"fp32": FP32, "int8": INT8}[variant]
        self.session = ort.InferenceSession(str(d / file), opts, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]
        self.provider = provider or os.environ.get("SE_ONNX_PROVIDER", "cpu")
        self.coreml: Any = None
        self.coreml_inputs: list[str] = []
        self.static_len = static_len or int(os.environ.get("SE_ONNX_STATIC_LEN", "64"))
        self.counts = {"coreml": 0, "cpu": 0}
        self._counts_lock = threading.Lock()
        # Hybrid: at most one call holds CoreML; the rest go to the CPU.
        self._coreml_slot = threading.Lock() if self.provider == "hybrid" else None
        if self.provider in ("coreml", "hybrid"):
            units = coreml_units or os.environ.get("SE_ONNX_COREML_UNITS", "ALL")
            if units not in COREML_UNITS:
                raise ValueError(f"coreml_units must be one of {COREML_UNITS}, not {units!r}")
            self.coreml_units = units
            coreml = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": units,
                # The compiled model, so a restart skips the ~17 s compile.
                "ModelCacheDirectory": str(d / "coreml-cache" / units),
            }
            self.coreml = ort.InferenceSession(
                str(d / STATIC.format(self.static_len)),
                opts,
                providers=[("CoreMLExecutionProvider", coreml), "CPUExecutionProvider"],
            )
            self.coreml_inputs = [i.name for i in self.coreml.get_inputs()]
        elif self.provider != "cpu":
            raise ValueError(f"provider must be cpu, coreml or hybrid, not {self.provider!r}")

    def encode(
        self, texts: Sequence[str], batch_size: int = 128, query: bool = False
    ) -> np.ndarray:
        prefix = QUERY_PREFIX.get(self.model_name, "") if query else ""
        texts = [prefix + t for t in texts]
        rows: list[Any] = [None] * len(texts)
        coreml = getattr(self, "coreml", None)
        slot = getattr(self, "_coreml_slot", None)
        counts = getattr(self, "counts", None)
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + batch_size])
            rest = []
            for j, e in enumerate(enc):
                if coreml is None or len(e.ids) > self.static_len:
                    rest.append(j)
                elif slot is None:
                    rows[i + j] = _run(coreml, self.coreml_inputs, [e], self.static_len)[0]
                elif slot.acquire(blocking=False):
                    try:
                        rows[i + j] = _run(coreml, self.coreml_inputs, [e], self.static_len)[0]
                    finally:
                        slot.release()
                else:
                    rest.append(j)  # CoreML is busy: the CPU takes it
            if counts is not None:
                with self._counts_lock:
                    counts["coreml"] += len(enc) - len(rest)
                    counts["cpu"] += len(rest)
            if rest:
                emb = _run(self.session, self.inputs, [enc[j] for j in rest])
                for k, j in enumerate(rest):
                    rows[i + j] = emb[k]
        if not rows:
            return np.zeros((0, 384), dtype=np.float32)
        return np.ascontiguousarray(np.stack(rows), dtype=np.float32)


def _run(session: Any, inputs: list[str], enc: Sequence[Any], length: int | None = None) -> Any:
    """Embeddings of ``enc`` (tokenizer encodings) in one call, padded with zeros
    (and a zero attention mask) to ``length`` or to the longest row."""
    n = length or max(len(e.ids) for e in enc)
    feeds = {k: np.zeros((len(enc), n), dtype=np.int64) for k in INPUTS}
    for j, e in enumerate(enc):
        m = len(e.ids)
        feeds["input_ids"][j, :m] = e.ids
        feeds["attention_mask"][j, :m] = e.attention_mask
        feeds["token_type_ids"][j, :m] = e.type_ids
    (emb,) = session.run(["embedding"], {k: feeds[k] for k in inputs})
    return emb


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="export bge-small to ONNX (fp32 and int8)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--static", type=int, default=64, help="token length of the CoreML copy")
    ap.add_argument("--static-only", action="store_true", help="only write the static copy")
    args = ap.parse_args()
    if not args.static_only:
        print(export(args.out, args.model))
        print(quantize(args.out))
    print(make_static(args.out, args.static))


if __name__ == "__main__":
    main()
