"""Kaggle kernel: a published SPLADE checkpoint through our own BEIR pipeline.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=splade-ref scripts/kaggle-answer-eval.sh push``. It clones this
repository at a pinned commit and runs ``bench/beir_splade.py`` with the pinned
``SPLADE_REFERENCE`` checkpoint (``search_engine.pins``) on the smaller BEIR
datasets, with the same settings as for our own model (256-token documents,
256 terms kept per document, float16 on the T4).

Two uses: if the scores land near the checkpoint's published BEIR numbers, the
encode, index and scoring path is right and a gap of our own model is a
training gap; and they are the ceiling our training is measured against.
Pushed with ``CPU=1`` it runs on a CPU machine instead and evaluates only the
three smallest datasets. Everything lands in /kaggle/working/out
(results/beir_splade_reference.json, eval.log). The free tier costs nothing.
"""

from __future__ import annotations

import os
import shutil
import subprocess

SHA = "__SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
EVAL = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid"]
# Without a GPU (CPU=1 push, while the account's GPU sessions are taken) the
# float32 encoder manages a few documents a second: only the three smallest.
EVAL_CPU = ["scifact", "nfcorpus", "arguana"]
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(
        cmd, shell=True, executable="/bin/bash", cwd=REPO, env=ENV, check=check
    ).returncode


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    gpu = shutil.which("nvidia-smi") is not None
    if gpu:
        sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    model = (
        "$(uv run --no-sync python -c "
        "\"from search_engine.pins import SPLADE_REFERENCE as p; print(p['repo'])\")"
    )
    rc = 0
    # one at a time, so a late failure keeps the earlier rows
    for name in EVAL if gpu else EVAL_CPU:
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
            f"--model {model} --amp --out beir_splade_reference "
            f"2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        src = f"{REPO}/results/beir_splade_reference.json"
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/beir_splade_reference.json")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
