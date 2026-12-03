from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def machine() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        # 1/5/15-minute load averages when the benchmark started: other work on
        # the box shows up here and in the min-max spread of every number.
        "loadavg_at_start": os.getloadavg(),
        # Rayon worker threads for the Rust core ("all" = one per core).
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "all"),
        # Which cargo profile the imported extension came from: a stale debug
        # build is the easiest way to publish a wrong latency number.
        "extension_build": extension_build(),
    }
    try:
        info["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        info["cores"] = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True))
        mem = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        info["memory_gb"] = int(mem) / 2**30
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return info


def extension_build() -> str:
    """``release`` or ``debug`` when the imported ``_core`` extension is
    byte-identical to that cargo profile's build output, else ``unknown``."""
    try:
        from search_engine import _core

        installed = Path(_core.__file__).read_bytes()
    except (ImportError, OSError):
        return "unknown"
    target = RESULTS_DIR.parent / "target"
    for profile in ("release", "debug"):
        for name in ("lib_core.dylib", "lib_core.so"):
            built = target / profile / name
            if built.exists() and built.read_bytes() == installed:
                return profile
    return "unknown"


def wait_for_quiet(max_load1: float = 6.0, timeout_s: float = 1800, poll_s: float = 15) -> float:
    """Block until the 1-minute load average drops below ``max_load1`` (or the
    timeout passes), so throughput and latency are not measured against other
    work on the machine. Returns the load average when it returned."""
    deadline = time.monotonic() + timeout_s
    load1 = os.getloadavg()[0]
    while load1 >= max_load1 and time.monotonic() < deadline:
        print(f"load1 = {load1:.1f} >= {max_load1}; waiting for a quiet machine", flush=True)
        time.sleep(poll_s)
        load1 = os.getloadavg()[0]
    return load1


def load_flag(info: dict[str, Any]) -> str:
    """A one-line warning when the benchmark started on a loaded machine."""
    load1 = info.get("loadavg_at_start", (0.0,))[0]
    cores = info.get("cores", 0)
    if cores and load1 > cores:
        return f"WARNING: 1-minute load average {load1:.1f} exceeded {cores} cores at start."
    return ""


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def repeat(fn: Callable[[], float], n: int = 5) -> dict[str, float]:
    """Run ``fn`` n times; report median and min-to-max spread (the noise floor)."""
    xs = [fn() for _ in range(n)]
    return {
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "runs": n,
    }


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def p(q: float) -> float:
        return s[min(n - 1, round(q * (n - 1)))]

    return {"p50": p(0.50), "p90": p(0.90), "p99": p(0.99), "max": s[-1], "n": n}


def save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
