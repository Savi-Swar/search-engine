"""Rewrite a version-1 index file as version 2, so it loads memory-mapped.

    uv run python -m search_engine.upgrade_index data/demo/bm25.idx

A file already at version 2 is left alone. The old file is kept as
``<path>.v1`` (a hard link, so no copy) unless ``--no-backup``. The new file is
written beside the old one and renamed over it, so a server that has the old
one open keeps working; it picks up the new one when it restarts. Loading a
version-1 file reads it into memory, so this needs as much free memory as the
index takes on the heap (about 2 GB for the 2M-document demo).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from search_engine import InvertedIndex


def file_version(path: Path) -> int:
    with path.open("rb") as f:
        head = f.read(8)
    if head[:4] != b"SEII":
        raise SystemExit(f"{path}: not an index file")
    return int.from_bytes(head[4:8], "little")


def upgrade(path: Path, backup: bool = True) -> bool:
    """True if the file was rewritten."""
    if file_version(path) >= 2:
        return False
    ix = InvertedIndex.load(str(path))
    if backup:
        old = path.with_name(path.name + ".v1")
        old.unlink(missing_ok=True)
        os.link(path, old)
    ix.save(str(path))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()
    for p in args.paths:
        done = upgrade(p, backup=not args.no_backup)
        print(f"{p}: {'rewritten as version 2' if done else 'already version 2'}")


if __name__ == "__main__":
    main()
