"""Kaggle kernel: evaluate an already trained SPLADE checkpoint, no training.

Pushed by ``KIND=splade-eval scripts/kaggle-answer-eval.sh push`` (with
``CPU=1`` on a CPU machine, which does not use the weekly GPU quota). The
checkpoint comes in as a private Kaggle dataset attached to the kernel
(``DATASET``, e.g. the v2 model fetched from the training kernel); its
``model.safetensors`` sha256 is recorded with the results. The kernel clones
this repository at a pinned commit and runs ``bench/beir_splade.py`` on every
dataset in ``EVAL`` at every query length in ``Q_LENS`` (documents are
encoded once per dataset and document length) and every document length in
``MAX_LENS``, writing ``results/<RESULT>.json``; ``{d}`` in ``RESULT`` becomes
the document length, one file per length. All five come from the push
environment (``kaggle-answer-eval.sh``).

First use: the v2 model trained on 32-token queries and was evaluated at 64
(``EVAL="scifact nfcorpus" Q_LENS="32 64" RESULT=beir_splade_v2_qlen``).
Second: v3 with documents read at 256 and at 512 tokens. Third: the same on
all six datasets, TREC-COVID split into shards (``SHARD``).

With ``SLICES`` set (extra arguments, e.g. ``--slice-docs 400000 --gpus 2
--check quora``) the kernel runs ``bench/splade_slices.py`` on ``EVAL``
instead: large corpora encoded and scored slice by slice on every GPU, one
results file ``RESULT`` saved after each dataset.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

SHA = "__SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
EVAL = "__EVAL__".split()  # noqa: SIM905 (a placeholder the push fills)
Q_LENS = "__Q_LENS__"
MAX_LENS = "__MAX_LENS__".split()  # noqa: SIM905
RESULT = "__RESULT__"
TRAIN_JSON = "__TRAIN_JSON__"
SHARD = "__SHARD__"  # "I/N": encode slice I of N and save vectors, no scoring
SLICES = "__SLICES__"  # "": beir_splade; else splade_slices with these arguments
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")
RUSTUP = "https://sh.rustup.rs"


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    rc = subprocess.run(
        cmd, shell=True, executable="/bin/bash", cwd=REPO, env=ENV, check=check
    ).returncode
    print(f"--- rc={rc}", flush=True)  # 128 + N: killed by signal N (137 SIGKILL)
    return rc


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
    # GitHub answers a clone with a 503 now and then (probe v1, 2026-12-18)
    for attempt in range(5):
        if subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True).returncode == 0:
            break
        print(f"clone failed (attempt {attempt + 1} of 5); retrying in 60 s", flush=True)
        shutil.rmtree(REPO, ignore_errors=True)
        time.sleep(60)
    else:
        raise SystemExit("git clone failed 5 times")
    sh(f"git checkout -q {SHA}")
    sh(f"curl -sSf -o /tmp/rustup.sh {RUSTUP} && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    gpu = shutil.which("nvidia-smi") is not None
    rc = 0
    if SLICES:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", check=False)
        sh("free -g; df -h /tmp /kaggle/working | tail -2", check=False)
        rc = sh(
            f"uv run --no-sync python -m search_engine.bench.splade_slices {' '.join(EVAL)} "
            f"--model {model} {'--amp' if gpu else ''} --q-len {Q_LENS} "
            f"--max-length {MAX_LENS[0]} --out {RESULT} {SLICES} "
            f"2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        sh("free -g; dmesg 2>/dev/null | tail -5", check=False)
        src = f"{REPO}/results/{RESULT}.json"
        if os.path.exists(src):
            shutil.copy(src, OUT)
        return rc
    # dataset by dataset, both document lengths together, so a late failure
    # still leaves complete pairs
    for name in EVAL:
        for max_len in MAX_LENS:
            result = RESULT.replace("{d}", max_len)
            rc |= sh(
                f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
                f"--model {model} {'--amp' if gpu else ''} --q-len {Q_LENS} "
                f"--max-length {max_len} --out {result} --train-json {TRAIN_JSON} "
                f"{'--shard ' + SHARD if SHARD else ''} "
                f"2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
                check=False,
            )
            for npz in glob.glob(f"{REPO}/results/{result}.shard*.npz"):
                shutil.copy(npz, OUT)
            src = f"{REPO}/results/{result}.json"
            if os.path.exists(src):
                with open(src) as f:
                    payload = json.load(f)
                payload["model_sha256"] = digest
                with open(f"{OUT}/{result}.json", "w") as f:
                    json.dump(payload, f, indent=2)
                    f.write("\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
