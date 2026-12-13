import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from search_engine.dense import QUERY_PREFIX
from search_engine.onnx_encoder import OnnxEncoder

MODEL = "BAAI/bge-small-en-v1.5"


class FakeTokenizer:
    """One id per character, wrapped in [CLS]=1 ... [SEP]=2."""

    def encode_batch(self, texts):
        out = []
        for t in texts:
            ids = [1, *(ord(c) for c in t), 2]
            out.append(
                SimpleNamespace(ids=ids, attention_mask=[1] * len(ids), type_ids=[0] * len(ids))
            )
        return out


class FakeSession:
    def __init__(self):
        self.calls = []

    def run(self, outputs, feeds):
        assert outputs == ["embedding"]
        self.calls.append(feeds)
        # The embedding of a row is (number of real tokens, first id after [CLS], 0).
        n = feeds["attention_mask"].sum(axis=1).astype(np.float32)
        first = feeds["input_ids"][:, 1].astype(np.float32)
        return [np.stack([n, first, np.zeros_like(n)], axis=1)]


def encoder(inputs=("input_ids", "attention_mask", "token_type_ids")):
    e = OnnxEncoder.__new__(OnnxEncoder)
    e.model_name = MODEL
    e.variant = "fp32"
    e.tokenizer = FakeTokenizer()
    e.session = FakeSession()
    e.inputs = list(inputs)
    return e


def test_batches_are_padded_to_their_longest_row_with_a_zero_mask():
    e = encoder()
    out = e.encode(["ab", "abcd", "x"], batch_size=2)
    assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]
    assert out.shape == (3, 3)
    first, second = e.session.calls
    assert first["input_ids"].shape == (2, 6)  # "abcd" + [CLS] + [SEP]
    assert first["input_ids"][0].tolist() == [1, 97, 98, 2, 0, 0]
    assert first["attention_mask"][0].tolist() == [1, 1, 1, 1, 0, 0]
    assert first["input_ids"].dtype == np.int64
    assert second["input_ids"].shape == (1, 3)
    # Real tokens per row, so padding never counts as a token.
    assert out[:, 0].tolist() == [4, 6, 3]


def test_queries_get_the_model_prefix_and_documents_do_not():
    e = encoder()
    q = e.encode(["zz"], query=True)
    d = e.encode(["zz"])
    prefix = QUERY_PREFIX[MODEL]
    assert q[0, 0] == len(prefix) + 2 + 2
    assert q[0, 1] == ord(prefix[0])
    assert d[0, 0] == 4 and d[0, 1] == ord("z")


def test_only_the_graphs_inputs_are_fed():
    e = encoder(inputs=("input_ids", "attention_mask"))
    e.encode(["a"])
    assert set(e.session.calls[0]) == {"input_ids", "attention_mask"}


def test_nothing_to_encode():
    assert encoder().encode([]).shape == (0, 384)


# --- the constructor, against fake onnxruntime and tokenizers modules --------


class FakeOptions:
    def __init__(self):
        self.intra_op_num_threads = None
        self.graph_optimization_level = None
        self.config = {}

    def add_session_config_entry(self, key, value):
        self.config[key] = value


class FakeInferenceSession:
    def __init__(self, path, opts, providers):
        self.path, self.opts, self.providers = path, opts, providers

    def get_inputs(self):
        return [SimpleNamespace(name=n) for n in ("input_ids", "attention_mask")]


class FakeHFTokenizer:
    def __init__(self, path):
        self.path = path
        self.truncation = None
        self.padding = "unset"

    @classmethod
    def from_file(cls, path):
        return cls(path)

    def enable_truncation(self, max_length):
        self.truncation = max_length

    def no_padding(self):
        self.padding = None


@pytest.fixture
def fake_runtime(monkeypatch):
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = FakeOptions
    ort.InferenceSession = FakeInferenceSession
    ort.GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="all")
    tok = types.ModuleType("tokenizers")
    tok.Tokenizer = FakeHFTokenizer
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", tok)
    monkeypatch.delenv("SE_ONNX_SPIN", raising=False)
    monkeypatch.delenv("SE_ONNX_THREADS", raising=False)
    for v in ("SE_ONNX_PROVIDER", "SE_ONNX_COREML_UNITS", "SE_ONNX_STATIC_LEN"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_defaults_spin_and_let_onnxruntime_pick_threads(fake_runtime, tmp_path):
    e = OnnxEncoder(tmp_path)
    opts = e.session.opts
    assert e.spin is True
    assert "session.intra_op.allow_spinning" not in opts.config
    assert opts.intra_op_num_threads == 0
    assert opts.graph_optimization_level == "all"
    assert e.session.path == str(tmp_path / "model.onnx")
    assert e.session.providers == ["CPUExecutionProvider"]
    assert e.inputs == ["input_ids", "attention_mask"]
    assert e.tokenizer.path == str(tmp_path / "tokenizer.json")
    assert e.tokenizer.truncation == 256
    assert e.tokenizer.padding is None


def test_spin_off_from_the_environment_or_the_argument(fake_runtime, tmp_path):
    fake_runtime.setenv("SE_ONNX_SPIN", "0")
    e = OnnxEncoder(tmp_path)
    assert e.spin is False
    assert e.session.opts.config == {"session.intra_op.allow_spinning": "0"}
    fake_runtime.setenv("SE_ONNX_SPIN", "1")
    assert OnnxEncoder(tmp_path).session.opts.config == {}
    e = OnnxEncoder(tmp_path, spin=False)
    assert e.session.opts.config == {"session.intra_op.allow_spinning": "0"}
    # An explicit argument wins over the environment.
    fake_runtime.setenv("SE_ONNX_SPIN", "0")
    assert OnnxEncoder(tmp_path, spin=True).session.opts.config == {}


def test_threads_from_the_environment_unless_given(fake_runtime, tmp_path):
    fake_runtime.setenv("SE_ONNX_THREADS", "1")
    assert OnnxEncoder(tmp_path).session.opts.intra_op_num_threads == 1
    assert OnnxEncoder(tmp_path, threads=3).session.opts.intra_op_num_threads == 3


def test_variant_picks_the_file_and_truncation_follows_max_seq_length(fake_runtime, tmp_path):
    e = OnnxEncoder(tmp_path, variant="int8", max_seq_length=64)
    assert e.session.path == str(tmp_path / "model.int8.onnx")
    assert e.tokenizer.truncation == 64
    with pytest.raises(KeyError):
        OnnxEncoder(tmp_path, variant="fp16")


# --- the CoreML path ----------------------------------------------------------


def test_cpu_is_the_default_provider(fake_runtime, tmp_path):
    e = OnnxEncoder(tmp_path)
    assert e.provider == "cpu" and e.coreml is None


def test_coreml_session_on_the_static_copy(fake_runtime, tmp_path):
    e = OnnxEncoder(tmp_path, provider="coreml", coreml_units="CPUAndGPU", static_len=32)
    assert e.session.path == str(tmp_path / "model.onnx")
    assert e.session.providers == ["CPUExecutionProvider"]
    assert e.coreml.path == str(tmp_path / "model.static32.onnx")
    (name, opts), cpu = e.coreml.providers
    assert name == "CoreMLExecutionProvider" and cpu == "CPUExecutionProvider"
    assert opts == {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": "CPUAndGPU",
        "ModelCacheDirectory": str(tmp_path / "coreml-cache" / "CPUAndGPU"),
    }
    assert e.coreml_inputs == ["input_ids", "attention_mask"]


def test_coreml_settings_from_the_environment(fake_runtime, tmp_path):
    fake_runtime.setenv("SE_ONNX_PROVIDER", "coreml")
    fake_runtime.setenv("SE_ONNX_COREML_UNITS", "CPUAndNeuralEngine")
    fake_runtime.setenv("SE_ONNX_STATIC_LEN", "48")
    e = OnnxEncoder(tmp_path)
    assert e.coreml.path == str(tmp_path / "model.static48.onnx")
    assert e.coreml.providers[0][1]["MLComputeUnits"] == "CPUAndNeuralEngine"
    fake_runtime.delenv("SE_ONNX_COREML_UNITS")
    assert OnnxEncoder(tmp_path).coreml.providers[0][1]["MLComputeUnits"] == "ALL"
    assert OnnxEncoder(tmp_path).static_len == 48
    fake_runtime.delenv("SE_ONNX_STATIC_LEN")
    assert OnnxEncoder(tmp_path).static_len == 64


def test_bad_provider_or_units_raise(fake_runtime, tmp_path):
    with pytest.raises(ValueError):
        OnnxEncoder(tmp_path, provider="cuda")
    with pytest.raises(ValueError):
        OnnxEncoder(tmp_path, provider="coreml", coreml_units="GPU")


def test_short_texts_go_to_coreml_one_at_a_time_padded_to_the_static_length():
    e = encoder()
    e.coreml = FakeSession()
    e.coreml_inputs = ["input_ids", "attention_mask", "token_type_ids"]
    e.static_len = 5
    # "abc" is 5 tokens with [CLS] and [SEP]: CoreML; "abcd" is 6: the CPU.
    out = e.encode(["abc", "abcd", "x", "abcdefg"], batch_size=8)
    assert out.shape == (4, 3)
    assert out[:, 0].tolist() == [5, 6, 3, 9]  # real tokens, in input order
    assert out[:, 1].tolist() == [97, 97, 120, 97]
    assert [c["input_ids"].shape for c in e.coreml.calls] == [(1, 5), (1, 5)]
    assert e.coreml.calls[1]["attention_mask"].tolist() == [[1, 1, 1, 0, 0]]
    (cpu,) = e.session.calls
    assert cpu["input_ids"].shape == (2, 9)  # the two long rows, batched


def test_make_static_fixes_every_input(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from search_engine.onnx_encoder import make_static

    inputs = [
        helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", "seq"])
        for n in ("input_ids", "attention_mask", "token_type_ids")
    ]
    out = helper.make_tensor_value_info("embedding", TensorProto.INT64, ["batch", "seq"])
    node = helper.make_node("Add", ["input_ids", "attention_mask"], ["embedding"])
    graph = helper.make_graph([node], "g", inputs, [out])
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
        tmp_path / "model.onnx",
    )
    path = make_static(tmp_path, 16)
    assert path == tmp_path / "model.static16.onnx"
    m = onnx.load(str(path))
    for i in m.graph.input:
        assert [d.dim_value for d in i.type.tensor_type.shape.dim] == [1, 16]


def hybrid_encoder():
    import threading

    e = encoder()
    e.coreml = FakeSession()
    e.coreml_inputs = ["input_ids", "attention_mask", "token_type_ids"]
    e.static_len = 5
    e._coreml_slot = threading.Lock()
    e.counts = {"coreml": 0, "cpu": 0}
    e._counts_lock = threading.Lock()
    return e


def test_hybrid_uses_coreml_when_its_slot_is_free():
    e = hybrid_encoder()
    out = e.encode(["abc", "x"])
    assert out[:, 0].tolist() == [5, 3]
    assert len(e.coreml.calls) == 2 and e.session.calls == []
    assert e.counts == {"coreml": 2, "cpu": 0}
    assert not e._coreml_slot.locked()  # released after each call


def test_hybrid_sends_to_the_cpu_while_coreml_is_busy():
    e = hybrid_encoder()
    e._coreml_slot.acquire()  # another request holds CoreML
    out = e.encode(["abc"])
    assert out[:, 0].tolist() == [5]
    assert e.coreml.calls == [] and e.session.calls[0]["input_ids"].shape == (1, 5)
    assert e.counts == {"coreml": 0, "cpu": 1}
    e._coreml_slot.release()


def test_hybrid_releases_the_slot_when_coreml_fails():
    e = hybrid_encoder()

    class Broken(FakeSession):
        def run(self, outputs, feeds):
            raise RuntimeError("coreml failed")

    e.coreml = Broken()
    with pytest.raises(RuntimeError):
        e.encode(["abc"])
    assert not e._coreml_slot.locked()


def test_hybrid_long_texts_always_take_the_cpu():
    e = hybrid_encoder()
    e.encode(["abcdefg"])
    assert e.coreml.calls == [] and e.counts == {"coreml": 0, "cpu": 1}


def test_hybrid_provider_builds_both_sessions_and_a_slot(fake_runtime, tmp_path):
    e = OnnxEncoder(tmp_path, provider="hybrid", coreml_units="ALL")
    assert e.coreml.path == str(tmp_path / "model.static64.onnx")
    assert e.session.path == str(tmp_path / "model.onnx")
    assert e._coreml_slot is not None and not e._coreml_slot.locked()
    assert OnnxEncoder(tmp_path, provider="coreml")._coreml_slot is None
    assert OnnxEncoder(tmp_path)._coreml_slot is None
