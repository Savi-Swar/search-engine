"""Kaggle kernel: train SPLADE on a free T4, then evaluate it on BEIR.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=splade scripts/kaggle-answer-eval.sh push``, which fills in the
placeholders. It clones this repository at a pinned commit, installs the bench
dependencies, downloads the pinned MarginMSE data (``MSMARCO_MARGIN_MSE``: MS
MARCO query and passage ids with a cross-encoder ensemble's score margins,
every file checked against its pinned sha256), and trains by distillation
(``train_splade --distil``):

1. times a short probe run to measure training steps per second on this GPU,
   with 256-token documents, or 128 if those do not fit in the T4's memory;
2. sizes the real run to ``TRAIN_HOURS`` from that rate, so the learning-rate
   schedule decays to zero at the last step instead of being cut off;
3. trains (float16 autocast, checkpoints every 2,000 steps into the output
   directory, so a killed session still leaves a model);
4. evaluates on the BEIR datasets in ``EVAL``, which are the smaller ones (the
   large corpora need sessions of their own), keeping 256 terms per document,
   and again with no cap on the four smallest (``NOCAP``).

The base checkpoint (``BASE``, a pinned repo id) and the FLOPS weights
(``LAMBDA_Q``, ``LAMBDA_D``) come from the push: ``BASE``, ``LAMBDA_Q`` and
``LAMBDA_D`` in its environment, with ``train_splade``'s defaults otherwise.

Everything lands in /kaggle/working/out: the model, results/splade_train.json,
results/beir_splade.json, results/beir_splade_nocap.json and the logs. The free tier costs nothing.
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
BASE = "__BASE__"  # a pinned repo id from search_engine.pins
LAMBDA_Q = "__LAMBDA_Q__"
LAMBDA_D = "__LAMBDA_D__"
MODEL = f"{OUT}/splade-{BASE.split('/')[-1]}"
DISTIL = "data/msmarco-margin"
TRAIN_HOURS = 7.0  # Kaggle stops a GPU session at 12 h; the rest is setup and eval
PROBE_STEPS = 150
BATCH = 32
EVAL = ["scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid"]
# also scored with no cap on terms per document, to see what the 256 cap costs
NOCAP = ["scifact", "nfcorpus", "arguana", "scidocs"]
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(
        cmd, shell=True, executable="/bin/bash", cwd=REPO, env=ENV, check=check
    ).returncode


def collect() -> None:
    for name in ("splade_train.json", "beir_splade.json", "beir_splade_nocap.json"):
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
    train = (
        f"uv run --no-sync python -m search_engine.bench.train_splade --amp --distil {DISTIL} "
        f"--base {BASE} --lambda-q {LAMBDA_Q} --lambda-d {LAMBDA_D}"
    )
    sh(f"{train} --fetch-distil")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")

    t0 = time.time()
    for d_len in (256, 128):  # the longer documents unless they run out of GPU memory
        probe_rc = sh(
            f"{train} --d-len {d_len} --steps {PROBE_STEPS} --warmup 10 --log-every 50 "
            f"--out /tmp/probe",
            check=False,
        )
        if probe_rc == 0:
            break
    if probe_rc:
        return probe_rc
    with open(f"{REPO}/results/splade_train.json") as f:
        probe = json.load(f)
    # the probe's wall time includes loading the data; the rate counts training only
    rate = probe["steps"] / probe["seconds"]
    steps = int(rate * TRAIN_HOURS * 3600 * 0.95) // 1000 * 1000
    plan = {
        "probe_steps_per_s": rate,
        "probe_wall_s": time.time() - t0,
        "steps": steps,
        "d_len": d_len,
    }
    print(json.dumps(plan), flush=True)
    with open(f"{OUT}/plan.json", "w") as f:
        json.dump(plan, f)

    rc = sh(
        f"{train} --d-len {d_len} --steps {steps} --batch {BATCH} --out {MODEL} "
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
    for name in NOCAP:
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
            f"--model {MODEL} --amp --doc-top-k 0 --out beir_splade_nocap "
            f"2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        collect()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
