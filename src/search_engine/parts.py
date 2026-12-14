"""Build one index file from a stream of documents in bounded memory.

An index built in one go holds every posting on the heap until its file is
written, about 21 bytes a posting at the peak (``results/index_scale_*.json``).
Here the stream is cut into parts of a fixed number of documents; each part is
built, saved bit-packed and dropped, so only one part is ever on the heap, and
``InvertedIndex.merge_files`` then merges the part files into one file with the
postings streamed through disk. The merged file is the file one index over the
same documents would save with ``packed=True``, byte for byte.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex


def write_parts(
    docs: Iterable[tuple[str, str]],
    work_dir: Path,
    part_docs: int,
    *,
    limit: int = 0,
    on_part: Callable[[dict[str, Any]], None] | None = None,
) -> list[Path]:
    """Index ``docs`` (id, text) as a run of saved parts of ``part_docs``
    documents each (the last may be shorter) in ``work_dir``; return their
    paths in document order. ``limit`` stops after that many documents.
    ``on_part`` is called after each part is saved and dropped, with its
    number, path, document count, file size and seconds (add, build, save)."""
    if part_docs <= 0:
        raise ValueError("part_docs must be positive")
    work_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    ix, n, t_add = InvertedIndex(), 0, time.perf_counter()

    def flush() -> None:
        nonlocal ix, n, t_add
        t0 = time.perf_counter()
        ix.build()
        t1 = time.perf_counter()
        path = work_dir / f"part{len(paths):05d}.idx"
        ix.save(str(path), packed=True)
        t2 = time.perf_counter()
        info = {
            "part": len(paths),
            "path": str(path),
            "docs": n,
            "file_bytes": path.stat().st_size,
            "add_s": t0 - t_add,
            "build_s": t1 - t0,
            "save_s": t2 - t1,
        }
        paths.append(path)
        ix, n = InvertedIndex(), 0
        if on_part is not None:
            on_part(info)
        t_add = time.perf_counter()

    for total, (doc_id, text) in enumerate(docs, 1):
        ix.add(doc_id, text)
        n += 1
        if n == part_docs:
            flush()
        if limit and total >= limit:
            break
    if n or not paths:  # the remainder, or the one empty part of an empty stream
        flush()
    return paths


def build_in_parts(
    docs: Iterable[tuple[str, str]],
    out: Path | str,
    part_docs: int,
    *,
    work_dir: Path | None = None,
    limit: int = 0,
    keep_parts: bool = False,
    on_part: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """``write_parts`` then ``InvertedIndex.merge_files`` into ``out``. The
    parts go to ``work_dir`` (default: ``<out>.parts`` beside ``out``), which
    is removed afterwards unless ``keep_parts``; a directory that already has
    files in it is refused, so nothing of the caller's is merged or deleted.
    Returns the merge's counts plus ``part_files`` and ``merge_s``."""
    out = Path(out)
    work = work_dir if work_dir is not None else out.with_name(out.name + ".parts")
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"{work} is not empty")
    try:
        paths = write_parts(docs, work, part_docs, limit=limit, on_part=on_part)
        t0 = time.perf_counter()
        stats = InvertedIndex.merge_files([str(p) for p in paths], str(out))
        return {**stats, "part_files": len(paths), "merge_s": time.perf_counter() - t0}
    finally:
        if not keep_parts:
            shutil.rmtree(work, ignore_errors=True)
