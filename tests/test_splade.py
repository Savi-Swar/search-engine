import numpy as np
import pytest

from search_engine.splade import SparseBatch, ramp


def test_ramp_is_quadratic_then_flat() -> None:
    assert ramp(0, 100) == 0 and ramp(50, 100) == 0.25 and ramp(100, 100) == 1 and ramp(5, 0) == 1


def test_sparse_index_is_an_exact_dot_product() -> None:
    pytest.importorskip("scipy")
    from search_engine.splade import SparseIndex

    rng = np.random.default_rng(0)
    vocab, n = 50, 40
    dense = rng.random((n, vocab)) * (rng.random((n, vocab)) < 0.2)
    docs = SparseBatch(
        [np.flatnonzero(r).astype(np.int32) for r in dense],
        [r[np.flatnonzero(r)].astype(np.float32) for r in dense],
    )
    ix = SparseIndex([f"d{i}" for i in range(n)], docs, vocab)
    assert ix.postings == int((dense > 0).sum())
    q = rng.random(vocab) * (rng.random(vocab) < 0.3)
    qb = SparseBatch(
        [np.flatnonzero(q).astype(np.int32)], [q[np.flatnonzero(q)].astype(np.float32)]
    )
    got = ix.search(qb, k=5)[0]
    want = np.argsort(-(dense @ q))[:5]
    assert [d for d, _ in got] == [f"d{i}" for i in want if (dense @ q)[i] > 0]
    assert got[0][1] == pytest.approx(float((dense @ q)[want[0]]), rel=1e-5)
    # a query sharing no term with any document finds nothing
    empty = SparseBatch([np.array([vocab - 1], np.int32)], [np.array([1.0], np.float32)])
    no_docs = SparseIndex(
        ["x"], SparseBatch([np.array([0], np.int32)], [np.array([1.0], np.float32)]), vocab
    )
    assert no_docs.search(empty)[0] == []


def test_contrastive_loss_and_flops() -> None:
    torch = pytest.importorskip("torch")
    from search_engine.splade import contrastive_loss, flops

    q = torch.eye(3)
    docs = torch.cat([torch.eye(3) * 10, torch.zeros(3, 3)])  # positives score high
    assert contrastive_loss(q, docs).item() < 1e-3
    assert contrastive_loss(q, torch.cat([torch.zeros(3, 3), torch.eye(3) * 10])).item() > 5
    act = torch.tensor([[1.0, 0.0], [1.0, 2.0]])
    assert flops(act).item() == pytest.approx(1.0**2 + 1.0**2)
