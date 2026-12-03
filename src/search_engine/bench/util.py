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
