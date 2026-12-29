"""The x86 A/B bench's arithmetic and the kernel switch it reads."""

import json
import os
import subprocess
import sys

import pytest

from search_engine import hnsw_kernel
from search_engine.bench.hnsw_x86_ab import block_ratios, paired_summary, summarize


def test_a_block_ratio_is_hnswlib_mean_time_over_ours():
    # ours 1.0 s and 3.0 s (mean 2), hnswlib 1.0 s and 1.0 s (mean 1): ours is half as fast
    assert block_ratios([[1.0, 1.0, 1.0, 3.0]]) == [0.5]
    # ours twice as fast in both halves
    assert block_ratios([[0.5, 1.0, 1.0, 0.5], [1.0, 2.0, 2.0, 1.0]]) == [2.0, 2.0]


def test_summary_is_median_min_max():
    assert summarize([1.0, 3.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0, "blocks": 3}


def test_paired_summary_is_total_time_over_ours():
    # query 1: ours 1 us, hnswlib 2 us; query 2: ours 3 us, hnswlib 3 us
    rows = [[1e-6, 2e-6, 2e-6, 1e-6], [2e-6, 3e-6, 3e-6, 4e-6]]
    got = paired_summary(rows)
    assert got["total_time_ratio"] == pytest.approx(5 / 4)
    assert got["median_query_ratio"] == pytest.approx((2.0 + 1.0) / 2)
    lo, hi = got["total_time_ratio_ci95"]
    assert 1.0 <= lo <= got["total_time_ratio"] <= hi <= 2.0
    assert got["queries"] == 2


def test_the_kernel_in_use_is_one_the_cpu_has():
    kernel, available, prefetch = hnsw_kernel()
    assert available[0] == "portable"
    assert kernel == available[-1] or kernel in available
    assert isinstance(prefetch, int) and prefetch >= 0


def _in_child(env: dict[str, str]) -> list:
    code = "import json; from search_engine import hnsw_kernel; print(json.dumps(hnsw_kernel()))"
    full = {k: v for k, v in os.environ.items() if not k.startswith("SE_HNSW_")} | env
    out = subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.parametrize(
    ("env", "kernel", "prefetch"),
    [
        ({}, None, 2),
        ({"SE_HNSW_KERNEL": "portable"}, "portable", 2),
        ({"SE_HNSW_KERNEL": "no-such"}, None, 2),
        ({"SE_HNSW_PREFETCH": "0"}, None, 0),
        ({"SE_HNSW_PREFETCH": "1"}, None, 1),
        ({"SE_HNSW_PREFETCH": "8"}, None, 8),
        ({"SE_HNSW_PREFETCH": "all"}, None, 2**32 - 2),
    ],
)
def test_the_env_switches(env, kernel, prefetch):
    got_kernel, available, got_pf = _in_child(env)
    assert got_kernel == (kernel or available[-1])
    assert got_pf == prefetch
