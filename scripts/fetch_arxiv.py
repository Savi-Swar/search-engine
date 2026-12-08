"""Download the pinned arXiv abstract shards into data/arxiv/, checked by sha256.

    uv run --no-sync python scripts/fetch_arxiv.py

The files, their Hugging Face revision and their checksums are
``search_engine.pins.ARXIV_ABSTRACTS``; they land where the benchmarks read
them (``data/arxiv/train-<i>.parquet``). A file that is already there with the
right checksum is not downloaded again. Needs ``curl``.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from search_engine.pins import ARXIV_ABSTRACTS

DEST = Path("data/arxiv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """With curl, as the Kaggle kernel scripts fetch the same files."""
    part = dest.with_name(dest.name + ".part")
    retry = ["--retry", "6", "--retry-delay", "15", "--retry-all-errors"]
    subprocess.run(["curl", "-sSfL", *retry, "-o", str(part), url], check=True)
    part.replace(dest)


def main() -> int:
    pins = ARXIV_ABSTRACTS
    DEST.mkdir(parents=True, exist_ok=True)
    for i, (path, want) in enumerate(sorted(pins["files"].items())):
        dest = DEST / f"train-{i}.parquet"
        if dest.exists() and sha256(dest) == want:
            print(f"{path}: already here, sha256 ok", flush=True)
            continue
        url = f"https://huggingface.co/datasets/{pins['repo']}/resolve/{pins['revision']}/{path}"
        download(url, dest)
        if (got := sha256(dest)) != want:
            print(f"{path}: sha256 {got} != pinned {want}", file=sys.stderr)
            return 1
        print(f"{path}: sha256 ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
