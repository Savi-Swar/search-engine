"""The demo's bi-encoder run by ONNX Runtime instead of torch.

``export`` writes the model as an ONNX graph that returns the normalised CLS
embedding (bge-small's pooling: the CLS token, then L2 normalisation), next to
the model's own ``tokenizer.json``; ``quantize`` writes a dynamic int8 copy
(weights int8, activations quantised per call). ``OnnxEncoder`` encodes with
it and never imports torch: the tokenizer is the ``tokenizers`` library on the
same ``tokenizer.json`` (lowercasing, WordPiece, ``[CLS]``/``[SEP]``), with
truncation at ``max_seq_length`` tokens as ``dense.Encoder`` sets it.

    uv run --group bench python -m search_engine.onnx_encoder data/onnx/bge-small

Exporting needs torch and transformers (the ``bench`` group); encoding needs
only onnxruntime, tokenizers and numpy.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from search_engine.dense import DEFAULT_MODEL, QUERY_PREFIX

FP32 = "model.onnx"
INT8 = "model.int8.onnx"
TOKENIZER = "tokenizer.json"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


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

    def encode(
        self, texts: Sequence[str], batch_size: int = 128, query: bool = False
    ) -> np.ndarray:
        prefix = QUERY_PREFIX.get(self.model_name, "") if query else ""
        out = []
        texts = [prefix + t for t in texts]
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + batch_size])
            n = max(len(e.ids) for e in enc)
            feeds = {k: np.zeros((len(enc), n), dtype=np.int64) for k in INPUTS}
            for j, e in enumerate(enc):
                m = len(e.ids)
                feeds["input_ids"][j, :m] = e.ids
                feeds["attention_mask"][j, :m] = e.attention_mask
                feeds["token_type_ids"][j, :m] = e.type_ids
            (emb,) = self.session.run(["embedding"], {k: feeds[k] for k in self.inputs})
            out.append(emb)
        if not out:
            return np.zeros((0, 384), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(out), dtype=np.float32)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="export bge-small to ONNX (fp32 and int8)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    print(export(args.out, args.model))
    print(quantize(args.out))


if __name__ == "__main__":
    main()
