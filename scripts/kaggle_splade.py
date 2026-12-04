"""Kaggle kernel: train SPLADE on a free T4, then evaluate it on BEIR.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=splade scripts/kaggle-answer-eval.sh push``, which fills in the
placeholders. It clones this repository at a pinned commit, installs the bench
dependencies, downloads the pinned MS MARCO triples, and:

1. times a short probe run to measure training steps per second on this GPU;
2. sizes the real run to ``TRAIN_HOURS`` from that rate, so the learning-rate
   schedule decays to zero at the last step instead of being cut off;
3. trains (float16 autocast, checkpoints every 2,000 steps into the output
   directory, so a killed session still leaves a model);
4. evaluates on the BEIR datasets in ``EVAL``, which are the smaller ones; the
   large corpora need sessions of their own.

Everything lands in /kaggle/working/out: the model, results/splade_train.json,
results/beir_splade.json and the logs. The free tier costs nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time

SHA = "__SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
MODEL = f"{OUT}/splade-distilbert"
TRAIN_HOURS = 7.0  # Kaggle stops a GPU session at 12 h; the rest is setup and eval
PROBE_STEPS = 150
BATCH = 32
EVAL = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid"]
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(
        cmd, shell=True, executable="/bin/bash", cwd=REPO, env=ENV, check=check
    ).returncode


def collect() -> None:
    for name in ("splade_train.json", "beir_splade.json"):
        src = f"{REPO}/results/{name}"
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/{name}")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    subprocess.run(f"git clone -q {REPO_URL} {REPO}", shell=True, check=True)
    sh(f"git checkout -q {SHA}")
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    sh(
        'uv run --no-sync python -c "from huggingface_hub import hf_hub_download; '
        "from search_engine.pins import MSMARCO_TRIPLETS as t; "
        "hf_hub_download(t['repo'], t['file'], revision=t['revision'], repo_type='dataset', "
        "local_dir='data/msmarco')\""
    )
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")

    train = "uv run --no-sync python -m search_engine.bench.train_splade --amp"
    t0 = time.time()
    sh(f"{train} --steps {PROBE_STEPS} --warmup 10 --log-every 50 --out /tmp/probe")
    with open(f"{REPO}/results/splade_train.json") as f:
        probe = json.load(f)
    rate = probe["steps"] / probe["seconds"]
    steps = int(rate * TRAIN_HOURS * 3600 * 0.95) // 1000 * 1000
    plan = {"probe_steps_per_s": rate, "probe_wall_s": time.time() - t0, "steps": steps}
    print(json.dumps(plan), flush=True)
    with open(f"{OUT}/plan.json", "w") as f:
        json.dump(plan, f)

    rc = sh(
        f"{train} --steps {steps} --batch {BATCH} --out {MODEL} "
        f"--max-hours {TRAIN_HOURS + 0.5} 2>&1 | tee {OUT}/train.log; exit ${{PIPESTATUS[0]}}",
        check=False,
    )
    collect()
    if rc:
        return rc
    for name in EVAL:  # one at a time, so a late failure keeps the earlier rows
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
            f"--model {MODEL} --amp 2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        collect()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
