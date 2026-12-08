"""Kaggle kernel: the demo's dense index from the embedding kernels' outputs, on CPU.

Pushed by ``scripts/kaggle-demo-dense.sh push``, which fills in the
placeholder and lists the embedding kernels (``search-engine-demo-embed-<i>``)
as this kernel's inputs, so their vectors are mounted under /kaggle/input
without passing through the laptop (ranges encoded on GitHub runners come in
as a private dataset, mounted the same way). The kernel clones this repository at a
pinned commit, downloads the pinned arXiv shards for the document ids (each
checked against its sha256), links every ``demo_emb_*`` file into one folder
and runs ``bench/build_demo_dense.py --corpus``. ``dense.hnsw``,
``dense_ids.npy``, ``dense_ids.json`` and the build record land in
/kaggle/working/out. Free: CPU + internet, outside the weekly GPU quota.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess

SHA = "__SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
SHARDS = "/tmp/shards"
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


def link_shards() -> int:
    """Every demo_emb_* file under /kaggle/input, linked into one folder."""
    os.makedirs(SHARDS, exist_ok=True)
    found = sorted(glob.glob("/kaggle/input/**/demo_emb_*", recursive=True))
    for path in found:
        dest = os.path.join(SHARDS, os.path.basename(path))
        if os.path.lexists(dest):
            raise SystemExit(f"two inputs hold {os.path.basename(path)}")
        os.symlink(path, dest)
        print(f"input: {path}", flush=True)
    return len(found)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    if not link_shards():
        raise SystemExit("no demo_emb_* files under /kaggle/input")
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh(f"curl -sSf -o /tmp/rustup.sh {RUSTUP} && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    fetch_arxiv()
    rc = sh(
        f"uv run --no-sync python -m search_engine.bench.build_demo_dense --corpus "
        f"--shards {SHARDS} --out {OUT} 2>&1 | tee -a {OUT}/build.log; "
        "exit ${PIPESTATUS[0]}",
        check=False,
    )
    if os.path.exists(f"{REPO}/results/demo_dense_build.json"):
        shutil.copy(f"{REPO}/results/demo_dense_build.json", OUT)
    with open(f"{OUT}/commit.txt", "w") as f:
        f.write(SHA + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
