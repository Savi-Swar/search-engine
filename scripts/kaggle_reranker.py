"""Kaggle kernel: fine-tune the cross-encoder reranker on BEIR train splits.

Pushed by ``KIND=rerank-ft scripts/kaggle-answer-eval.sh push`` (``CPU=1``
runs it on a CPU machine, outside the weekly GPU quota). The kernel clones
this repository at a pinned commit and runs ``bench/finetune_reranker.py`` on
every dataset in ``EVAL`` (each needs a BEIR train split), one after another,
each with at most ``MAX_TRAIN_S`` seconds of training so the session's 12-hour
limit holds; ``POS_IN_POOL=1`` passes ``--positives-in-pool``. Rows go to
``results/reranker_finetune.json``; each fine-tuned model goes to
``out/reranker-<dataset>/`` with the sha256 of its weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess

SHA = "__SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
EVAL = "__EVAL__".split()  # noqa: SIM905 (a placeholder the push fills)
EPOCHS = "__EPOCHS__"
MAX_TRAIN_S = "__MAX_TRAIN_S__"
POS_IN_POOL = "__POS_IN_POOL__" == "1"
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
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh(f"curl -sSf -o /tmp/rustup.sh {RUSTUP} && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    rc = 0
    for name in EVAL:
        model_dir = f"{OUT}/reranker-{name}"
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.finetune_reranker {name} "
            f"--epochs {EPOCHS} --max-train-seconds {MAX_TRAIN_S} --out-model {model_dir} "
            f"{'--positives-in-pool ' if POS_IN_POOL else ''}"
            f"2>&1 | tee -a {OUT}/rerank.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        src = f"{REPO}/results/reranker_finetune.json"
        if os.path.exists(src):
            with open(src) as f:
                payload = json.load(f)
            payload["commit"] = SHA
            for row in payload["results"]:
                w = f"{OUT}/reranker-{row['dataset']}/model.safetensors"
                if os.path.exists(w):
                    row["model_sha256"] = sha256(w)
            with open(f"{OUT}/reranker_finetune.json", "w") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
        shutil.rmtree(f"{REPO}/data/embeddings", ignore_errors=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
