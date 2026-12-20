"""Kaggle kernel: train SPLADE on a free T4, then evaluate it on BEIR.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=splade scripts/kaggle-answer-eval.sh push``, which fills in the
placeholders. It clones this repository at a pinned commit, installs the bench
dependencies, downloads the pinned MarginMSE data (``MSMARCO_MARGIN_MSE``: MS
MARCO query and passage ids with a cross-encoder ensemble's score margins,
every file checked against its pinned sha256), and trains by distillation
(``train_splade --distil``):

1. times a short probe run to measure training steps per second on this GPU,
   with 256-token documents, or 128 if the 256 probe fails (``plan.json``
   records why: ``cuda_oom`` or the exit code); ``D_LEN`` fixes the length
   instead, with no fallback;
2. sizes the real run to ``TRAIN_HOURS`` from that rate, so the learning-rate
   schedule decays to zero at the last step instead of being cut off, unless
   ``STEPS`` fixes it (then with a fixed ``D_LEN`` there is no probe); both
   warmups scale with the step count, as in the 43,000-step v3 run (1,000 and
   5,000 steps there);
3. trains (float16 autocast, checkpoints every 2,000 steps into the output
   directory with the optimiser and schedule state, so a killed or timed-out
   session leaves a checkpoint the next session resumes from: ``RESUME`` names
   a private Kaggle dataset holding it, attached as ``DATASET``, and needs
   ``STEPS`` and ``D_LEN`` fixed; a session that stops short of ``STEPS``
   evaluates nothing);
4. evaluates on the BEIR datasets in ``EVAL``, which are the smaller ones (the
   large corpora need sessions of their own), keeping 256 terms per document,
   and again with no cap on the four smallest (``NOCAP``).

The base checkpoint (``BASE``, a pinned repo id), the FLOPS weights
(``LAMBDA_Q``, ``LAMBDA_D``), ``STEPS``, ``D_LEN``, ``GRAD_CKPT`` (1 turns on
gradient checkpointing: same maths, less GPU memory), ``TRAIN_HOURS`` and
``NOCAP`` (0 skips the no-cap evaluation) come from the push environment, with
the defaults of ``kaggle-answer-eval.sh`` otherwise.

Everything lands in /kaggle/working/out: the model, results/splade_train.json,
results/beir_splade.json, results/beir_splade_nocap.json and the logs. The free tier costs nothing.
"""

from __future__ import annotations

import glob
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
# Kaggle stops a GPU session at 12 h; the rest is setup and eval
TRAIN_HOURS = float("__TRAIN_HOURS__")
STEPS = int("__STEPS__")  # 0: size the run to TRAIN_HOURS from the probe
D_LEN = int("__D_LEN__")  # 0: 256-token documents, or 128 if 256 does not fit
GRAD_CKPT = "__GRAD_CKPT__" == "1"
RESUME = "__RESUME__"  # "": a fresh run; else "1": resume from the attached dataset
RUN_NOCAP = "__NOCAP__" == "1"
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
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12 --group bench")
    train = (
        f"uv run --no-sync python -m search_engine.bench.train_splade --amp --distil {DISTIL} "
        f"--base {BASE} --lambda-q {LAMBDA_Q} --lambda-d {LAMBDA_D}"
        + (" --grad-checkpoint" if GRAD_CKPT else "")
    )
    sh(f"{train} --fetch-distil")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")

    resume_dir = None
    if RESUME:
        if not (STEPS and D_LEN):
            raise SystemExit("RESUME needs STEPS and D_LEN fixed")
        found = sorted(glob.glob("/kaggle/input/**/train_state.pt", recursive=True))
        if len(found) != 1:
            raise SystemExit(f"RESUME: need one train_state.pt under /kaggle/input, found {found}")
        resume_dir = os.path.dirname(found[0])
        print(f"resuming from {resume_dir}", flush=True)

    t0 = time.time()
    plan: dict = {"d_len": D_LEN or None, "probe_failures": {}, "resume": resume_dir}
    rate = None
    if not (STEPS and D_LEN):
        for d_len in (D_LEN,) if D_LEN else (256, 128):  # 128 only if 256 fails
            probe_rc = sh(
                f"{train} --d-len {d_len} --steps {PROBE_STEPS} --warmup 10 --log-every 50 "
                f"--out /tmp/probe 2>&1 | tee {OUT}/probe_{d_len}.log; exit ${{PIPESTATUS[0]}}",
                check=False,
            )
            if probe_rc == 0:
                plan["d_len"] = d_len
                break
            with open(f"{OUT}/probe_{d_len}.log", errors="replace") as f:
                oom = "CUDA out of memory" in f.read()
            plan["probe_failures"][str(d_len)] = "cuda_oom" if oom else f"exit {probe_rc}"
        if probe_rc:
            with open(f"{OUT}/plan.json", "w") as f:
                json.dump(plan, f)
            return probe_rc
        with open(f"{REPO}/results/splade_train.json") as f:
            probe = json.load(f)
        # the probe's wall time includes loading the data; the rate counts training only
        rate = probe["steps"] / probe["seconds"]
    d_len = plan["d_len"]
    steps = STEPS or int(rate * TRAIN_HOURS * 3600 * 0.95) // 100 * 100
    # the 43,000-step v3 run warmed up the learning rate over 1,000 steps and
    # the FLOPS weights over 5,000; shorter runs keep those fractions
    warmup, reg_warmup = max(10, steps // 43), max(50, 5 * steps // 43)
    plan.update(
        probe_steps_per_s=rate,
        probe_wall_s=time.time() - t0,
        steps=steps,
        warmup=warmup,
        reg_warmup=reg_warmup,
        grad_checkpoint=GRAD_CKPT,
    )
    print(json.dumps(plan), flush=True)
    with open(f"{OUT}/plan.json", "w") as f:
        json.dump(plan, f)

    rc = sh(
        f"{train} --d-len {d_len} --steps {steps} --batch {BATCH} --out {MODEL} "
        f"--warmup {warmup} --reg-warmup {reg_warmup} "
        + (f"--resume {resume_dir} " if resume_dir else "")
        + f"--max-hours {TRAIN_HOURS + 0.5} 2>&1 | tee {OUT}/train.log; exit ${{PIPESTATUS[0]}}",
        check=False,
    )
    collect()
    if rc:
        return rc
    with open(f"{REPO}/results/splade_train.json") as f:
        done = json.load(f)["steps"]
    if done < steps:
        # stopped by --max-hours: the checkpoint is the next session's RESUME
        print(f"trained {done} of {steps} steps; resume in a new session", flush=True)
        return 3
    for name in EVAL:  # one at a time, so a late failure keeps the earlier rows
        rc |= sh(
            f"uv run --no-sync python -m search_engine.bench.beir_splade {name} "
            f"--model {MODEL} --amp 2>&1 | tee -a {OUT}/eval.log; exit ${{PIPESTATUS[0]}}",
            check=False,
        )
        collect()
    for name in NOCAP if RUN_NOCAP else []:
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
