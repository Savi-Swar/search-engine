from __future__ import annotations

import contextlib
import errno
import json
import os
import platform
import re
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"


def machine() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        # Busy cores over one second when the benchmark started (``cpu_busy``):
        # other work on the box shows up here and in the min-max spread of
        # every number. The quiet gate uses this, not the load average.
        "cpu_busy_at_start": cpu_busy(),
        # 1/5/15-minute load averages, kept for comparison with older results.
        # They count runnable threads, not busy CPU, so they do not gate
        # (BENCH-PROTOCOL, 2026-12-08).
        "loadavg_at_start": os.getloadavg(),
        # Rayon worker threads for the Rust core ("all" = one per core).
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "all"),
        # Which cargo profile the imported extension came from: a stale debug
        # build is the easiest way to publish a wrong latency number.
        "extension_build": extension_build(),
    }
    # The CPU, core count and memory each from the platform's own source:
    # sysctl on macOS, /proc on Linux. Neither is tried on the other platform.
    if sys.platform == "darwin":
        info.update(mac_cpu_memory())
    elif sys.platform.startswith("linux"):
        info.update(linux_cpu())
        info.update(linux_memory())
    # Which logical CPUs share a core and how big the caches are: without it a
    # result cannot say whether "4 CPUs" were 4 cores or 2 hyperthread pairs.
    info.update(lscpu_topology())
    info.update(box())
    # The quiet gate this process last waited on (wait_for_quiet), so every
    # result written after the wait says whether its timing started quiet.
    if LAST_GATE:
        info["quiet_gate"] = dict(LAST_GATE)
    return info


# A timed step waits until at most this many cores are busy, for at most
# QUIET_WAIT_S seconds, then runs anyway and records whether the gate was met.
QUIET_BUSY_CORES = 1.5
QUIET_WAIT_S = 180.0
# The last gate wait_for_quiet returned in this process; machine() records it.
LAST_GATE: dict[str, Any] = {}


def busy_from_top(text: str, cores: int) -> float | None:
    """Busy cores from ``top -l 2 -s 1 -n 0`` output: the last ``CPU usage``
    line (the first covers the time since boot)."""
    idle = None
    for line in text.splitlines():
        if line.startswith("CPU usage:"):
            for part in line.split(":", 1)[1].split(","):
                if part.strip().endswith("idle"):
                    idle = float(part.strip().split("%")[0])
    if idle is None or cores <= 0:
        return None
    return round((100.0 - idle) * cores / 100.0, 1)


def busy_from_proc_stat(before: str, after: str, cores: int) -> float | None:
    """Busy cores between two reads of /proc/stat's aggregate ``cpu`` line
    (idle and iowait count as not busy)."""

    def ticks(text: str) -> tuple[int, int] | None:
        for line in text.splitlines():
            parts = line.split()
            if parts and parts[0] == "cpu":
                # user nice system idle iowait irq softirq steal: guest and
                # guest_nice after them are already counted inside user/nice.
                xs = [int(x) for x in parts[1:9]]
                return sum(xs), xs[3] + (xs[4] if len(xs) > 4 else 0)
        return None

    a, b = ticks(before), ticks(after)
    if a is None or b is None or b[0] <= a[0] or cores <= 0:
        return None
    total, idle = b[0] - a[0], b[1] - a[1]
    return round((total - idle) / total * cores, 1)


def cpu_busy(sample_s: float = 1.0) -> float | None:
    """How many cores were busy over ``sample_s`` seconds (the same number as
    ``~/Projects/bin/cpubusy``): from ``top`` on macOS, ``/proc/stat`` on
    Linux. ``None`` where neither works."""
    cores = os.cpu_count() or 0
    stat = Path("/proc/stat")
    try:
        if stat.exists():
            before = stat.read_text()
            time.sleep(sample_s)
            return busy_from_proc_stat(before, stat.read_text(), cores)
        out = subprocess.run(
            ["top", "-l", "2", "-s", str(max(1, round(sample_s))), "-n", "0"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return busy_from_top(out, cores)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


LSCPU_KEYS = (
    "Model name",
    "CPU(s)",
    "Thread(s) per core",
    "Core(s) per socket",
    "Socket(s)",
    "L1d cache",
    "L1i cache",
    "L2 cache",
    "L3 cache",
    "Hypervisor vendor",
)


def _lscpu(*args: str) -> str | None:
    try:
        out = subprocess.run(["lscpu", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def lscpu_topology(summary: str | None = None, table: str | None = None) -> dict[str, Any]:
    """The CPU layout ``lscpu`` reports on Linux: under ``lscpu`` the lines of
    ``LSCPU_KEYS`` (threads per core, cores, cache sizes with their instance
    counts), and under ``cpu_topology`` the ``lscpu -e`` table, one line per
    logical CPU with its core. Empty where there is no ``lscpu`` (macOS)."""
    if summary is None:
        summary = _lscpu()
        table = _lscpu("-e") if table is None else table
    if not summary:
        return {}
    fields = {}
    for line in summary.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in LSCPU_KEYS:
            fields.setdefault(key.strip(), value.strip())
    out: dict[str, Any] = {"lscpu": fields}
    if table:
        out["cpu_topology"] = table.splitlines()
    return out


def mac_cpu_memory() -> dict[str, Any]:
    """CPU model, logical core count and memory in GiB from ``sysctl`` (macOS
    only; ``machine`` calls it on darwin). A key that cannot be read is left
    out, and the others are still kept."""
    out: dict[str, Any] = {}
    keys = {"cpu": "machdep.cpu.brand_string", "cores": "hw.ncpu", "memory_gb": "hw.memsize"}
    for field, key in keys.items():
        try:
            value = subprocess.check_output(["sysctl", "-n", key], text=True, timeout=10).strip()
            if field == "cpu":
                out[field] = value
            elif field == "cores":
                out[field] = int(value)
            else:
                out[field] = int(value) / 2**30
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return out


def linux_swap_used_gb(meminfo: str | None = None) -> float | None:
    """Swap in use in GiB from ``/proc/meminfo`` (SwapTotal less SwapFree), or
    None where it cannot be read."""
    if meminfo is None:
        try:
            meminfo = Path("/proc/meminfo").read_text()
        except OSError:
            return None
    kb: dict[str, int] = {}
    for line in meminfo.splitlines():
        key, _, value = line.partition(":")
        parts = value.split()
        if key in ("SwapTotal", "SwapFree") and len(parts) == 2 and parts[1] == "kB":
            kb[key] = int(parts[0])
    if len(kb) != 2:
        return None
    return (kb["SwapTotal"] - kb["SwapFree"]) * 1024 / 2**30


def linux_cpu(cpuinfo: str | None = None) -> dict[str, Any]:
    """CPU model, core count and SIMD flags on Linux (CI runners), where
    ``sysctl`` has no ``machdep`` keys. Empty elsewhere."""
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
        except OSError:
            return {}
    out: dict[str, Any] = {}
    flags: set[str] = set()
    cores = 0
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name":
            out.setdefault("cpu", value)
        elif key == "processor":
            cores += 1
        elif key == "flags" and not flags:
            flags = set(value.split())
    if cores:
        out["cores"] = cores
    simd = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl")
    if flags:
        out["cpu_simd_flags"] = [f for f in simd if f in flags]
    return out


def linux_memory(meminfo: str | None = None) -> dict[str, Any]:
    """Total memory in GiB from ``/proc/meminfo`` (Linux runners, where
    ``sysctl hw.memsize`` does not exist). Empty elsewhere."""
    if meminfo is None:
        try:
            meminfo = Path("/proc/meminfo").read_text()
        except OSError:
            return {}
    for line in meminfo.splitlines():
        key, _, value = line.partition(":")
        parts = value.split()
        if key == "MemTotal" and len(parts) == 2 and parts[1] == "kB":
            return {"memory_gb": int(parts[0]) * 1024 / 2**30}
    return {}


def box() -> dict[str, Any]:
    """The shared-machine check from the benchmark protocol: swap in use and
    every other process above 50% CPU or 1 GB resident when the run started."""
    out: dict[str, Any] = {}
    if sys.platform == "darwin":
        try:
            swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=10)
            # "total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)"
            used = swap.split("used = ")[1].split()[0]
            out["swap_used_gb"] = _mb(used) / 1024
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            pass
        try:
            mp = subprocess.check_output(["memory_pressure"], text=True, timeout=30)
            out["memory_free_pct"] = memory_free_pct(mp)
        except (OSError, subprocess.SubprocessError):
            pass
    elif sys.platform.startswith("linux"):
        swap_gb = linux_swap_used_gb()
        if swap_gb is not None:
            out["swap_used_gb"] = swap_gb
    # Bench protocol v2: whether other sessions were allowed to build and test
    # (on the efficiency cores) while this ran. Timing from a bg_work run is
    # never quoted as a headline number.
    bg = os.environ.get("SE_BG_WORK")
    if bg is not None:
        out["bg_work"] = bg.lower() in ("1", "true", "yes")
    # Where a remote run happened (the Kaggle kernel sets this: GPU, image,
    # commit, model digests), so a result says what machine it came from.
    run_env = os.environ.get("SE_RUN_ENV")
    if run_env:
        try:
            out["run_env"] = json.loads(run_env)
        except ValueError:
            out["run_env"] = run_env
    # The slot runner's gate readings for this step (scripts/night-slot.sh).
    gate = os.environ.get("SE_SLOT_GATE")
    if gate:
        try:
            out["slot_gate"] = json.loads(gate)
        except ValueError:
            out["slot_gate"] = gate
    try:
        ps = subprocess.check_output(["ps", "-axo", "pid=,pcpu=,rss=,comm="], text=True)
        out["heavy_processes"] = heavy_processes(ps, own_pid=os.getpid())
    except (OSError, subprocess.CalledProcessError):
        pass
    # On battery a laptop may clock down; a timing number says which it ran on.
    with contextlib.suppress(OSError, subprocess.CalledProcessError):
        out.update(power_source(subprocess.check_output(["pmset", "-g", "batt"], text=True)))
    return out


def power_source(text: str) -> dict[str, Any]:
    """Power source and battery state from macOS ``pmset -g batt``."""
    out: dict[str, Any] = {}
    for line in text.splitlines():
        if "drawing from" in line:
            out["power_source"] = line.split("'")[1] if "'" in line else line.strip()
        elif "InternalBattery" in line:
            fields = [f.strip() for f in line.split("\t", 1)[-1].split(";")]
            if fields and fields[0].endswith("%"):
                out["battery_pct"] = int(fields[0].rstrip("%"))
            if len(fields) > 1:
                out["battery_state"] = fields[1]
    return out


def memory_free_pct(text: str) -> int | None:
    """The "System-wide memory free percentage" line of macOS memory_pressure."""
    for line in text.splitlines():
        if "memory free percentage" in line:
            return int(line.rsplit(":", 1)[1].strip().rstrip("%"))
    return None


def _mb(x: str) -> float:
    unit = x[-1].upper()
    v = float(x[:-1]) if unit in "KMG" else float(x)
    return {"K": v / 1024, "M": v, "G": v * 1024}.get(unit, v)


def heavy_processes(ps: str, own_pid: int, cpu_pct: float = 50.0, rss_gb: float = 1.0) -> list:
    """Rows of ``ps -axo pid=,pcpu=,rss=,comm=`` other than ``own_pid`` above
    either threshold, heaviest first."""
    rows = []
    for line in ps.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid, cpu, rss_kb = int(parts[0]), float(parts[1]), int(parts[2])
        except ValueError:
            continue
        gb = rss_kb / 2**20
        if pid != own_pid and (cpu > cpu_pct or gb > rss_gb):
            rows.append({"command": Path(parts[3]).name, "cpu_pct": cpu, "rss_gb": round(gb, 2)})
    return sorted(rows, key=lambda r: (r["cpu_pct"], r["rss_gb"]), reverse=True)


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


def wait_for_quiet(
    max_busy: float = QUIET_BUSY_CORES,
    timeout_s: float = QUIET_WAIT_S,
    poll_s: float = 5,
    busy: Callable[[], float | None] = cpu_busy,
) -> dict[str, Any]:
    """Wait until at most ``max_busy`` cores are busy (``cpu_busy``), for at
    most ``timeout_s`` seconds, so throughput and latency are not measured
    against other work on the machine. Then return the wait, the busy cores at
    the start of the timed work and whether the gate was met: past the
    timeout the work runs anyway and is flagged, not skipped."""
    t0 = time.monotonic()
    now = busy()
    while now is not None and now > max_busy and time.monotonic() - t0 < timeout_s:
        print(f"{now:.1f} cores busy > {max_busy}; waiting for a quiet machine", flush=True)
        time.sleep(poll_s)
        now = busy()
    gate = {
        "waited_s": round(time.monotonic() - t0, 1),
        "cpu_busy_at_start": now,
        "max_busy": max_busy,
        "quiet_gate_met": now is not None and now <= max_busy,
    }
    LAST_GATE.clear()
    LAST_GATE.update(gate)
    return gate


def load_flag(info: dict[str, Any]) -> str:
    """A one-line warning when the benchmark started on a busy machine: more
    than ``QUIET_BUSY_CORES`` cores busy, or for results recorded before
    ``cpu_busy_at_start`` existed, a load average above the core count."""
    busy = info.get("cpu_busy_at_start")
    cores = info.get("cores", 0)
    if busy is not None:
        if busy > QUIET_BUSY_CORES:
            return f"WARNING: {busy:.1f} of {cores or '?'} cores were busy at start."
        return ""
    load1 = info.get("loadavg_at_start", (0.0,))[0]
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


# A timed step's own interpreter, as `ps -o comm` shows it (benchmarks run from
# the project venv). Only for captures without a pid column (before 2026-12-05).
BENCH_PROCESS_SUFFIX = "/.venv/bin/python"
FOREIGN_CPU_PCT = 50.0


def foreign_busy(
    ps_lines: list[str], cpu_pct: float = FOREIGN_CPU_PCT, own_pid: int | None = None
) -> list[str]:
    """Lines of a top-processes capture above ``cpu_pct`` percent CPU, other
    than the benchmark itself.

    With ``own_pid`` the lines are ``ps -Ao pid,ppid,pcpu,rss,comm`` and the
    benchmark is that pid and its direct children (``ps`` itself, helpers).
    Without it they are the older ``pcpu,rss,comm`` form, and the benchmark is
    recognised by command (``is_bench_process``): in that form a second venv
    Python running at the same time is invisible too.
    """
    out = []
    for line in ps_lines:
        parts = line.split(None, 4 if own_pid is not None else 2)
        if len(parts) < (5 if own_pid is not None else 3):
            continue
        try:
            if own_pid is not None:
                pid, ppid, pct = int(parts[0]), int(parts[1]), float(parts[2])
                mine = own_pid in (pid, ppid)
            else:
                pct, comm = float(parts[0]), parts[2]
                mine = is_bench_process(comm)
        except ValueError:
            continue
        if pct > cpu_pct and not mine:
            out.append(line)
    return out


def is_bench_process(comm: str) -> bool:
    """The benchmark's own interpreter in a capture without pids: ``ps`` shows
    the path it was started with, absolute (``/.../.venv/bin/python``) or
    relative (``.venv/bin/python``)."""
    return comm.endswith(BENCH_PROCESS_SUFFIX) or comm == BENCH_PROCESS_SUFFIX.lstrip("/")


def step_clean(step: dict) -> bool:
    """A timed step is clean when it started under the quiet gate and no other
    process was above ``FOREIGN_CPU_PCT`` in its before or after capture. A
    step that recorded ``bench_pid`` is judged by pid, an older one by command."""
    caps = step.get("top_processes_before", []) + step.get("top_processes_after", [])
    return bool(step["quiet_gate_met"]) and not foreign_busy(caps, own_pid=step.get("bench_pid"))


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def p(q: float) -> float:
        return s[min(n - 1, round(q * (n - 1)))]

    return {"p50": p(0.50), "p90": p(0.90), "p99": p(0.99), "max": s[-1], "n": n}


def write_atomic(path: Path, data: bytes) -> Path:
    """Replace ``path`` with ``data`` so that a crash at any point leaves
    either the old file whole or the new one whole, never a partial file:
    write a temporary file in the same directory, flush and fsync it, rename
    it over ``path`` (atomic within one file system), then fsync the
    directory so the rename itself survives a power loss. On an error the
    temporary file is removed and the old file is untouched. The new file
    keeps the old one's permission bits (0644 for a new file, where mkstemp
    would give 0600), and a symlink is written through: its target is
    replaced and the link stays. A file system that refuses a directory
    fsync (EINVAL, ENOTSUP) is not an error."""
    path = Path(path)
    if path.is_symlink():
        path = path.resolve()
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        mode = 0o644
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(dir_fd)
    return path


def save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    path = RESULTS_DIR / f"{name}.json"
    return write_atomic(path, (json.dumps(payload, indent=2) + "\n").encode())


def git_state(root: Path) -> tuple[str, bool | None]:
    """``(HEAD's SHA, dirty)`` of the checkout at ``root``, or ``("", None)``.
    Dirty means a tracked file differs from the commit, staged or not
    (``git status --porcelain --untracked-files=no``): untracked files, such
    as the downloaded data and the results being written, do not count."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "", None
    if sha.returncode != 0 or st.returncode != 0:
        return "", None
    return sha.stdout.strip(), bool(st.stdout.strip())


def run_commit(state: Callable[[Path], tuple[str, bool | None]] | None = None) -> dict[str, Any]:
    """The search-engine commit this run is: ``git rev-parse HEAD`` in the
    checkout (an offload runner checks the repository out with git), else
    ``GITHUB_SHA`` only when the workflow is this repository's own (in an
    offload run it names the offload repository's commit), else None.
    ``state`` stands in for ``git_state`` (tests). Shared by the harnesses
    whose run files are scored against a cleared head (freshness_explore,
    ltr_served)."""
    sha, dirty = (state or git_state)(REPO_ROOT)
    if re.fullmatch(r"[0-9a-f]{40}", sha) and dirty is not None:
        return {"commit": sha, "commit_source": "git rev-parse HEAD", "commit_dirty": dirty}
    env = os.environ.get("GITHUB_SHA", "")
    if os.environ.get("GITHUB_REPOSITORY") == "Savi-Swar/search-engine" and re.fullmatch(
        r"[0-9a-f]{40}", env
    ):
        return {"commit": env, "commit_source": "GITHUB_SHA", "commit_dirty": None}
    return {"commit": None, "commit_source": None, "commit_dirty": None}
