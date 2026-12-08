"""Kaggle kernel: dense vectors for rows ROWS of the 2M arXiv demo, on CPU.

Pushed by ``scripts/kaggle-demo-embed.sh push``, which fills in the
placeholders: one private CPU + internet kernel per row range (free, outside
the weekly GPU quota). The kernel clones this repository at a pinned commit,
downloads the arXiv shards pinned in ``search_engine.pins.ARXIV_ABSTRACTS``
(each checked against its sha256), and runs ``bench/embed_demo.py --rows
ROWS`` with at most ``MAX_S`` seconds of encoding, so the session's 12-hour
limit holds; an unfinished range says so in its record. The vectors
(float16) and the record land in /kaggle/working/out.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess

SHA = "__SHA__"
ROWS = "__ROWS__"
MAX_S = "__MAX_S__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")
RUSTUP = "https://sh.rustup.rs"


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(
        cmd, shell=True, executable="/bin/bash", cwd=REPO, env=ENV, check=check
    ).returncode


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_arxiv() -> None:
    """The pinned parquet shards into data/arxiv/train-<i>.parquet, as locally."""
    pins = json.loads(
        subprocess.run(
            "uv run --no-sync python -c 'import json; from search_engine.pins import "
            "ARXIV_ABSTRACTS as a; print(json.dumps(a))'",
            shell=True,
            cwd=REPO,
            env=ENV,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    os.makedirs(f"{REPO}/data/arxiv", exist_ok=True)
    for i, (path, want) in enumerate(sorted(pins["files"].items())):
        dest = f"{REPO}/data/arxiv/train-{i}.parquet"
        url = f"https://huggingface.co/datasets/{pins['repo']}/resolve/{pins['revision']}/{path}"
        sh(f"curl -sSfL --retry 6 --retry-delay 15 --retry-all-errors -o {dest} {url}")
        if (got := sha256(dest)) != want:
            raise SystemExit(f"{path}: sha256 {got} != pinned {want}")
        print(f"{path}: sha256 ok", flush=True)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh(f"curl -sSf -o /tmp/rustup.sh {RUSTUP} && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    fetch_arxiv()
    rc = sh(
        f"uv run --no-sync python -m search_engine.bench.embed_demo --rows {ROWS} "
        f"--max-seconds {MAX_S} --out {OUT} 2>&1 | tee -a {OUT}/embed.log; "
        "exit ${PIPESTATUS[0]}",
        check=False,
    )
    with open(f"{OUT}/commit.txt", "w") as f:
        f.write(SHA + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
