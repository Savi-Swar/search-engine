import importlib.util

import numpy as np
import pytest

from search_engine.bench import util
from search_engine.bench.util import linux_cpu, linux_memory, lscpu_topology, machine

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


LSCPU = """\
Architecture:                            x86_64
CPU(s):                                  4
Model name:                              INTEL(R) XEON(R) PLATINUM 8573C
Thread(s) per core:                      2
Core(s) per socket:                      2
Socket(s):                               1
L2 cache:                                4 MiB (2 instances)
L3 cache:                                260 MiB (1 instance)
Vulnerability Spectre v2:                Mitigation; Enhanced IBRS
"""
LSCPU_E = "CPU NODE SOCKET CORE L1d:L1i:L2:L3 ONLINE\n  0    0      0    0 0:0:0:0          yes\n"


def test_lscpu_topology_keeps_threads_per_core_and_cache_instances():
    t = lscpu_topology(LSCPU, LSCPU_E)
    assert t["lscpu"]["Thread(s) per core"] == "2"
    assert t["lscpu"]["Core(s) per socket"] == "2"
    assert t["lscpu"]["L2 cache"] == "4 MiB (2 instances)"
    assert t["lscpu"]["L3 cache"] == "260 MiB (1 instance)"
    assert "Vulnerability Spectre v2" not in t["lscpu"] and "Architecture" not in t["lscpu"]
    assert t["cpu_topology"][0].startswith("CPU NODE") and len(t["cpu_topology"]) == 2
    assert lscpu_topology(LSCPU, None) == {"lscpu": t["lscpu"]}


def test_lscpu_topology_is_empty_without_lscpu_and_machine_carries_it(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("lscpu")

    real = util.subprocess.run
    monkeypatch.setattr(util.subprocess, "run", missing)
    assert lscpu_topology() == {}
    # an lscpu that fails (exit 1) reports nothing either
    failed = type("P", (), {"returncode": 1, "stdout": LSCPU})()
    monkeypatch.setattr(util.subprocess, "run", lambda *a, **k: failed)
    assert lscpu_topology() == {}
    monkeypatch.setattr(util.subprocess, "run", real)
    monkeypatch.setattr(util, "lscpu_topology", lambda: lscpu_topology(LSCPU, LSCPU_E))
    info = machine()
    assert info["lscpu"]["Thread(s) per core"] == "2" and info["cpu_topology"]


def test_linux_memory_reads_total_memory_in_gib():
    text = "MemTotal:       16373292 kB\nMemFree:        13000000 kB\nSwapTotal: 4194300 kB\n"
    assert linux_memory(text) == {"memory_gb": 16373292 * 1024 / 2**30}
    assert linux_memory("MemFree: 5 kB\n") == {}
    assert linux_memory("MemTotal: 5 pages\n") == {}
    assert linux_memory("") == {}
