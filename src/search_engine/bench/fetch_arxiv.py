"""Download the pinned arXiv abstract shards into data/arxiv, checking sha256.

    uv run python -m search_engine.bench.fetch_arxiv

The same files, names and checks as the Kaggle kernels; used by the GitHub
Actions question-generation matrix.
"""

from __future__ import annotations

import hashlib
import urllib.request

from search_engine.bench.answer_eval import DATA
from search_engine.pins import ARXIV_ABSTRACTS


def fetch() -> None:
    a = ARXIV_ABSTRACTS
    (DATA / "arxiv").mkdir(parents=True, exist_ok=True)
    for i, (path, sha) in enumerate(sorted(a["files"].items())):
        dest = DATA / "arxiv" / f"train-{i}.parquet"
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{a['repo']}/resolve/{a['revision']}/{path}"
            urllib.request.urlretrieve(url, dest)
        h = hashlib.sha256(dest.read_bytes()).hexdigest()
        if h != sha:
            dest.unlink()
            raise SystemExit(f"{path}: sha256 {h} != pinned {sha}")
        print(f"{path}: sha256 ok", flush=True)


if __name__ == "__main__":
    fetch()
