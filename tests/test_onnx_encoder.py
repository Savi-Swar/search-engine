from types import SimpleNamespace

import numpy as np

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
