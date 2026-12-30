"""The x86 A/B bench's arithmetic and the kernel switch it reads."""

import json
import os
import subprocess
import sys

import pytest

from search_engine import hnsw_kernel
from search_engine.bench.hnsw_x86_ab import (
    block_ratios,
    paired_summary,
    parse_arm,
    recall_matched,
    summarize,
)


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


def test_arm_options_combine():
    assert parse_arm("best") == ("best", None, "none")
    assert parse_arm("best-pf8-hp") == ("best", "8", "huge")
    assert parse_arm("avx2-heap-nopf") == ("avx2", "0", "heap")
    assert parse_arm("best-pfall") == ("best", "all", "none")
    for bad in ("best-pfx", "best-huge", "fast"):
        with pytest.raises(SystemExit):
            parse_arm(bad)


def _point(ef, r_ours, t_ours, r_h, t_h):
    return {
        "ef": ef,
        "recall@10_ours": r_ours,
        "recall@10_hnswlib": r_h,
        "one_thread_paired": {"ours_us_per_query": t_ours, "hnswlib_us_per_query": t_h},
    }


def test_recall_matched_interpolates_hnswlib_at_our_recall():
    import math

    # our recalls outside hnswlib's range (under 0.88, over 0.98) are left out
    pts = [_point(10, 0.85, 10.0, 0.88, 10.0), _point(20, 0.99, 20.0, 0.98, 20.0)]
    assert recall_matched(pts) == []
    pts = [_point(10, 0.90, 10.0, 0.88, 10.0), _point(20, 0.95, 20.0, 0.98, 30.0)]
    (m0, m1) = recall_matched(pts)
    f = lambda r: -math.log(1 - r)  # noqa: E731
    a = (f(0.90) - f(0.88)) / (f(0.98) - f(0.88))
    assert m0["hnswlib_us"] == pytest.approx(math.exp(math.log(10) + a * math.log(3)))
    assert m0["ratio"] == pytest.approx(m0["hnswlib_us"] / 10.0)
    a = (f(0.95) - f(0.88)) / (f(0.98) - f(0.88))
    assert m1["ratio"] == pytest.approx(math.exp(math.log(10) + a * math.log(3)) / 20.0)
    # equal curves give 1 wherever they overlap
    same = [
        _point(e, r, t, r, t) for e, r, t in ((10, 0.9, 10.0), (20, 0.95, 15.0), (40, 0.99, 30.0))
    ]
    assert all(m["ratio"] == pytest.approx(1.0) for m in recall_matched(same))


def test_relocate_keeps_every_answer(tmp_path):
    import numpy as np

    from search_engine import Hnsw

    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 16)).astype(np.float32)
    q = rng.standard_normal((20, 16)).astype(np.float32)
    path = tmp_path / "i.hnsw"
    Hnsw(x, m=8, ef_construction=40, metric="cosine").save(str(path))
    ref = Hnsw.load(str(path))
    want = ref.search_batch(q, k=5, ef=32)
    for huge in (False, True):
        moved = Hnsw.load(str(path))
        assert moved.vectors_mapped
        info = moved.relocate(huge=huge)
        assert info["vector_bytes"] == x.nbytes
        assert (info["links_collapse"] is None) == (not huge)
        assert (info["vectors_huge"] is None) == (not huge)
        if huge and sys.platform != "linux":
            assert info["vectors_huge"] == -1
        assert not moved.vectors_mapped
        assert moved.search_batch(q, k=5, ef=32) == want


_FORCED = """
import json, sys
import numpy as np
from search_engine import Hnsw, hnsw_kernel
rng = np.random.default_rng(3)
x = rng.standard_normal((2000, 100)).astype(np.float32)
q = rng.standard_normal((50, 100)).astype(np.float32)
idx = Hnsw(x, m=12, ef_construction=80, metric="cosine")
bf = idx.brute_force_batch(q, k=10)
sr = idx.search_batch(q, k=10, ef=100)
print(json.dumps({"kernel": hnsw_kernel()[0], "bf_ids": [int(i) for i in bf[0]],
    "bf_d": [float(d).hex() for d in bf[1]], "sr_ids": [int(i) for i in sr[0]]}))
"""


def _forced(kernel: str) -> dict:
    full = {k: v for k, v in os.environ.items() if not k.startswith("SE_HNSW_")}
    full["SE_HNSW_KERNEL"] = kernel
    out = subprocess.run([sys.executable, "-c", _FORCED], env=full, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_every_kernel_end_to_end_and_brute_force_is_the_same_on_all():
    """Each kernel this CPU has, forced through SE_HNSW_KERNEL in its own
    process (the portable kernel stands in for a CPU without AVX2), builds
    and searches the same index: brute force answers identically to the bit
    under every kernel (it always uses the portable one), and each kernel's
    search finds at least 95% of brute force's top 10."""
    _, available, _ = hnsw_kernel()
    runs = {k: _forced(k) for k in available}
    for k, r in runs.items():
        assert r["kernel"] == k
    base = runs["portable"]
    for k, r in runs.items():
        assert r["bf_ids"] == base["bf_ids"], k
        assert r["bf_d"] == base["bf_d"], k
        truth = [set(base["bf_ids"][i : i + 10]) for i in range(0, len(base["bf_ids"]), 10)]
        got = [r["sr_ids"][i : i + 10] for i in range(0, len(r["sr_ids"]), 10)]
        hit = sum(len(t & set(g)) for t, g in zip(truth, got, strict=True))
        assert hit >= 0.95 * 10 * len(truth), (k, hit)
