import numpy as np
import pytest

from search_engine import Hnsw
from search_engine.evaluation import recall_at_k_ann


def rows(flat: list[int], k: int) -> list[list[int]]:
    return [flat[i : i + k] for i in range(0, len(flat), k)]


@pytest.fixture(scope="module")
def data() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((3000, 48)).astype(np.float32)


def test_recall_against_numpy_brute_force(data: np.ndarray) -> None:
    idx = Hnsw(data, m=16, ef_construction=100, metric="cosine")
    assert len(idx) == 3000 and idx.dim == 48
    q = data[:200] + 0.05 * np.random.default_rng(1).standard_normal((200, 48)).astype(np.float32)
    xn = data / np.linalg.norm(data, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    truth = np.argsort(-(qn @ xn.T), axis=1)[:, :10].tolist()
    ids, _ = idx.search_batch(q, k=10, ef=64)
    assert recall_at_k_ann(rows(ids, 10), truth) > 0.95
    # the Rust brute force must agree with numpy exactly
    bids, _ = idx.brute_force_batch(q, k=10)
    assert recall_at_k_ann(rows(bids, 10), truth) > 0.999


def test_l2_finds_self(data: np.ndarray) -> None:
    idx = Hnsw(data, m=16, ef_construction=200, metric="l2")
    # Every point, not a sample: the parallel build makes the graph differ from
    # run to run, and on every 10th point (300 queries) self-recall fell below
    # 0.99 in 1 of 40 builds; on all 3,000 it ranged 0.995-0.999 over 40 builds.
    sample = np.arange(len(data))
    ids, dists = idx.search_batch(data[sample], k=1, ef=64)
    found = np.array(ids) == sample
    # HNSW is approximate: a few points per build are not even reachable (not
    # found at ef = 1000), so a handful of misses is normal; a systematic
    # failure is not.
    assert found.mean() >= 0.99
    assert np.all(np.array(dists)[found] < 1e-5)


def test_no_node_is_unreachable_after_parallel_builds(data: np.ndarray) -> None:
    # The parallel build differs run to run; without the repair pass a few
    # nodes per build had no layer-0 path from the entry point.
    repaired = 0
    for _ in range(20):
        idx = Hnsw(data, m=16, ef_construction=200, metric="l2")
        assert idx.unreachable == 0
        repaired += idx.repaired
        assert idx.unreachable_before_repair >= idx.repaired
    assert repaired > 0  # the builds did produce orphans, so the repair ran


def test_bad_inputs(data: np.ndarray) -> None:
    idx = Hnsw(data[:100])
    with pytest.raises(ValueError):
        idx.search(np.zeros(7, dtype=np.float32))
    with pytest.raises(ValueError):
        Hnsw(data[:10], metric="hamming")
    with pytest.raises((ValueError, BufferError)):
        Hnsw(data[:10].astype(np.float64))


def test_memory_accounting(data: np.ndarray) -> None:
    idx = Hnsw(data, m=4, ef_construction=32)
    assert idx.memory_bytes >= data.nbytes
    assert idx.max_level >= 1
