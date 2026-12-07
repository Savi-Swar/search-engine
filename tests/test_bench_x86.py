import importlib.util

import numpy as np
import pytest

from search_engine.bench.util import linux_cpu

CPUINFO = """processor\t: 0
model name\t: AMD EPYC 7763 64-Core Processor
flags\t\t: fpu sse4_2 avx avx2 fma
processor\t: 1
model name\t: AMD EPYC 7763 64-Core Processor
flags\t\t: fpu sse4_2 avx avx2 fma
"""


def test_linux_cpu_reads_model_cores_and_simd_flags():
    info = linux_cpu(CPUINFO)
    assert info == {
        "cpu": "AMD EPYC 7763 64-Core Processor",
        "cores": 2,
        "cpu_simd_flags": ["sse4_2", "avx", "avx2", "fma"],
    }


def test_linux_cpu_is_empty_without_cpuinfo():
    assert linux_cpu("") == {}


@pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason="faiss not installed")
def test_faiss_arm_finds_exact_neighbours_on_a_small_set(tmp_path):
    from search_engine.bench.hnsw import K, bench_faiss, ground_truth

    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 16)).astype(np.float32)
    q = rng.standard_normal((20, 16)).astype(np.float32)
    truth = ground_truth(x, q, K, cache=tmp_path / "truth.npy")
    out = bench_faiss(x, q, truth, m=16, efc=200, efs=[200], repeats=1)
    assert out["points"][0]["recall@10"] > 0.99
