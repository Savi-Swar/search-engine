"""Kaggle kernel: evaluate an already trained SPLADE checkpoint, no training.

Pushed by ``KIND=splade-eval scripts/kaggle-answer-eval.sh push`` (with
``CPU=1`` on a CPU machine, which does not use the weekly GPU quota). The
checkpoint comes in as a private Kaggle dataset attached to the kernel
(``DATASET``, e.g. the v2 model fetched from the training kernel); its
``model.safetensors`` sha256 is recorded with the results. The kernel clones
this repository at a pinned commit and runs ``bench/beir_splade.py`` on
``EVAL`` at every query length in ``Q_LENS`` (documents are encoded once per
dataset), writing ``results/<RESULT>.json``.

First use: the v2 model trained on 32-token queries and was evaluated at 64.
Scoring the same checkpoint at both lengths shows whether that mismatch is
part of its result.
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
OUT = "/kaggle/working/out"
EVAL = ["scifact", "nfcorpus"]
Q_LENS = "32 64"
RESULT = "beir_splade_v2_qlen"
TRAIN_JSON = "splade_train_v2"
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


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    weights = glob.glob("/kaggle/input/**/model.safetensors", recursive=True)
    if len(weights) != 1:
        raise SystemExit(f"expected one attached model.safetensors, found {weights}")
    model = os.path.dirname(weights[0])
    digest = sha256(weights[0])
    print(f"model {model} sha256 {digest}", flush=True)
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh(f"curl -sSf -o /tmp/rustup.sh {RUSTUP} && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    gpu = shutil.which("nvidia-smi") is not None
    rc = 0
    for name in EVAL:  # one at a time, so a late failure keeps the earlier rows
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
            f"--model {model} {'--amp' if gpu else ''} --q-len {Q_LENS} --out {RESULT} "
            f"--train-json {TRAIN_JSON} 2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        src = f"{REPO}/results/{RESULT}.json"
        if os.path.exists(src):
            with open(src) as f:
                payload = json.load(f)
            payload["model_sha256"] = digest
            with open(f"{OUT}/{RESULT}.json", "w") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
