"""Can a runner hold the merge's anonymous memory while it maps more part files than it has RAM?

The whole MS MARCO v2 merge is estimated at 8.35 GiB of anonymous memory beside
about 16 GB of mapped part files, on a runner with 15.6 GiB. This probe does
the same shape of work without the index: it fills ``--anon-gib`` of anonymous
memory, writes ``--files`` files of ``--parts-gb`` in all, maps them read-only
and reads them round-robin a chunk at a time (as the merge walks every part's
dictionary in term order) while writing ``--out-gb`` to one output file, and
samples the process's resident memory, the machine's available memory, swap
and dirty pages every ``--every`` seconds. The JSON is saved every few
seconds, so a killed runner still leaves the last sample. Linux only.

    uv run python -m search_engine.bench.mmap_probe --out runner_mmap_probe
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import disk
from search_engine.bench.util import machine

CHUNK = 1 << 20
PAGE = 4096


def meminfo() -> dict[str, int]:
    """/proc/meminfo in bytes, the fields the probe reads."""
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            if key in (
                "MemTotal",
                "MemAvailable",
                "Cached",
                "Dirty",
                "Writeback",
                "SwapTotal",
                "SwapFree",
            ):
                out[key] = int(rest.split()[0]) * 1024
    return out


def status() -> dict[str, int]:
    """The process's resident memory (VmRSS, RssAnon, RssFile) and major faults."""
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, rest = line.split(":", 1)
            if key in ("VmRSS", "RssAnon", "RssFile", "VmSwap"):
                out[key] = int(rest.split()[0]) * 1024
    with open("/proc/self/stat") as f:
        out["majflt"] = int(f.read().rsplit(")", 1)[1].split()[9])
    return out


def sample(t0: float) -> dict[str, Any]:
    return {"t": time.perf_counter() - t0, **status(), **meminfo()}


def fill_anon(nbytes: int) -> bytearray:
    """``nbytes`` of anonymous memory with every page written."""
    buf = bytearray(nbytes)
    buf[::PAGE] = b"\x01" * len(range(0, nbytes, PAGE))
    return buf


def write_files(where: Path, files: int, total: int) -> list[Path]:
    """``files`` files of ``total`` bytes in all, from one random block (the page
    cache does not compress, so random bytes need not be fresh)."""
    where.mkdir(parents=True, exist_ok=True)
    block = os.urandom(8 * CHUNK)
    size = total // files // len(block) * len(block)
    paths = []
    for i in range(files):
        p = where / f"part{i:04d}.bin"
        with p.open("wb") as f:
            for _ in range(size // len(block)):
                f.write(block)
        paths.append(p)
    return paths


def run(args: argparse.Namespace) -> dict[str, Any]:
    gib = 2**30
    work = args.dir
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": "mmap_probe",
        "argv": sys.argv[1:],
        "where": os.environ.get("SE_WHERE", "local"),
        "machine": machine(),
        "disk": {"start": disk([Path("/"), Path.cwd()])},
        "meminfo": {"start": meminfo()},
        "phases": {},
        "samples": [],
    }
    keep(args.out, payload)
    t0 = time.perf_counter()
    peak: dict[str, int] = {}
    low: dict[str, int] = {}
    stop = threading.Event()
    last_save = [0.0]

    def watch() -> None:
        while not stop.is_set():
            s = sample(t0)
            payload["samples"].append(s)
            for k in ("VmRSS", "RssAnon", "RssFile", "VmSwap", "Dirty", "Writeback", "Cached"):
                peak[k] = max(peak.get(k, 0), s.get(k, 0))
            for k in ("MemAvailable", "SwapFree"):
                low[k] = min(low.get(k, s[k]), s[k])
            payload["peak"], payload["low"] = dict(peak), dict(low)
            if s["t"] - last_save[0] >= args.save_every:
                last_save[0] = s["t"]
                keep(args.out, payload)
            stop.wait(args.every)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()

    def timed(name: str, fn: Any) -> Any:
        a = time.perf_counter()
        value = fn()
        payload["phases"][name] = {"wall_s": time.perf_counter() - a, **sample(t0)}
        payload["phase"] = name
        keep(args.out, payload)
        return value

    paths = timed(
        "write_parts", lambda: write_files(work / "parts", args.files, int(args.parts_gb * 1e9))
    )
    payload["parts_bytes"] = sum(p.stat().st_size for p in paths)
    payload["disk"]["after_parts"] = disk([Path("/")])
    anon = timed("fill_anon", lambda: fill_anon(int(args.anon_gib * gib)))

    def merge_like() -> dict[str, int]:
        maps = []
        for p in paths:
            with p.open("rb") as f:
                maps.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        out_total = int(args.out_gb * 1e9)
        read = written = 0
        check = 0
        at = [0] * len(maps)
        block = bytes(CHUNK)
        with (work / "merged.bin").open("wb") as out:
            live = list(range(len(maps)))
            while live:
                for i in list(live):
                    m = maps[i]
                    chunk = m[at[i] : at[i] + CHUNK]
                    check ^= chunk[-1] if chunk else 0
                    at[i] += len(chunk)
                    read += len(chunk)
                    if at[i] >= len(m):
                        live.remove(i)
                # write the output in step with the reading
                want = out_total * read // payload["parts_bytes"]
                while written + CHUNK <= want:
                    out.write(block)
                    written += CHUNK
            out.flush()
            os.fsync(out.fileno())
        for m in maps:
            m.close()
        return {"read_bytes": read, "written_bytes": written, "check": check}

    payload["merge_like"] = timed("merge_like", merge_like)
    payload["anon_still_held"] = anon[::PAGE].count(1) * PAGE
    payload["disk"]["after_merge_like"] = disk([Path("/")])
    del anon
    stop.set()
    watcher.join()
    shutil.rmtree(work, ignore_errors=True)
    payload["disk"]["end"] = disk([Path("/")])
    payload["meminfo"]["end"] = meminfo()
    payload["phase"] = "done"
    keep(args.out, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", type=Path, default=Path("data/mmap_probe"))
    ap.add_argument("--anon-gib", type=float, default=10.0)
    ap.add_argument("--parts-gb", type=float, default=17.0)
    ap.add_argument("--files", type=int, default=277)
    ap.add_argument("--out-gb", type=float, default=14.0)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--save-every", type=float, default=10.0)
    out = run(ap.parse_args())
    gib = 2**30
    p, lo, m = out["peak"], out["low"], out["phases"]["merge_like"]
    print(
        f"merge-like {m['wall_s']:.0f} s; peak RSS {p['VmRSS'] / gib:.2f} GiB "
        f"(anon {p['RssAnon'] / gib:.2f}, file {p['RssFile'] / gib:.2f}); "
        f"min available {lo['MemAvailable'] / gib:.2f} GiB; "
        f"swap used at most {(out['meminfo']['start']['SwapTotal'] - lo['SwapFree']) / gib:.2f} GiB"
    )


if __name__ == "__main__":
    main()
