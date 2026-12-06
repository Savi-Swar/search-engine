"""Process memory and page-cache probes for macOS (and a Linux fallback).

``footprint(pid)`` is what Activity Monitor and ``footprint(1)`` call a
process's memory: dirty anonymous pages plus their compressed and swapped
copies. Clean pages of a read-only file mapping are not in it: the kernel can
drop them under pressure and read them again from the file, so they are page
cache rather than memory the process holds. ``resident`` (RSS) counts both.

``cache_resident(path)`` is the share of a file's pages in the page cache, and
``evict(path)`` drops them (``msync(MS_INVALIDATE)``, what ``vmtouch -e`` does
on macOS; ``posix_fadvise(DONTNEED)`` on Linux), so a benchmark can start cold
without root. Both map the file read-only and never write it.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import sys
from pathlib import Path

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_PAGE = mmap.PAGESIZE

# struct rusage_info_v4 (<sys/resource.h>): a 16-byte uuid, then u64 fields.
_RUSAGE_INFO_V4 = 4
_V4_FIELDS = 35
_RESIDENT, _FOOTPRINT, _LIFETIME_MAX_FOOTPRINT = 6, 7, 28


class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * _V4_FIELDS)]


def memory(pid: int) -> dict[str, int]:
    """``footprint``, ``peak_footprint`` and ``resident`` of ``pid`` in bytes."""
    if sys.platform == "darwin":
        info = _RusageV4()
        if _libc.proc_pid_rusage(pid, _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
            raise OSError(ctypes.get_errno(), f"proc_pid_rusage({pid})")
        return {
            "footprint": int(info.v[_FOOTPRINT]),
            "peak_footprint": int(info.v[_LIFETIME_MAX_FOOTPRINT]),
            "resident": int(info.v[_RESIDENT]),
        }
    # Linux: anonymous resident memory stands in for the footprint.
    fields = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "RssAnon", "VmHWM"):
            fields[key] = int(rest.split()[0]) * 1024
    return {
        "footprint": fields.get("RssAnon", 0),
        "peak_footprint": fields.get("VmHWM", 0),
        "resident": fields.get("VmRSS", 0),
    }


def _libc_map(path: Path) -> tuple[int, int]:
    """(address, size) of a fresh read-only shared mapping of ``path`` via libc."""
    size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        mmap_ = _libc.mmap
        mmap_.restype = ctypes.c_void_p
        mmap_.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
        addr = mmap_(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap {path}")
        return addr, size
    finally:
        os.close(fd)


def _unmap(addr: int, size: int) -> None:
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.munmap(addr, size)


def cache_resident(path: str | Path) -> float:
    """Share of ``path``'s pages currently in the page cache (``mincore``)."""
    path = Path(path)
    if path.stat().st_size == 0:
        return 0.0
    addr, size = _libc_map(path)
    try:
        pages = (size + _PAGE - 1) // _PAGE
        vec = (ctypes.c_uint8 * pages)()
        _libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        if _libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore {path}")
        return sum(1 for b in vec if b & 1) / pages
    finally:
        _unmap(addr, size)


def evict(path: str | Path) -> None:
    """Drop ``path``'s pages from the page cache (best effort, no root)."""
    path = Path(path)
    if path.stat().st_size == 0:
        return
    if sys.platform != "darwin":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return
    addr, size = _libc_map(path)
    try:
        _libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        ms_invalidate = 0x2
        if _libc.msync(addr, size, ms_invalidate) != 0:
            raise OSError(ctypes.get_errno(), f"msync {path}")
    finally:
        _unmap(addr, size)
