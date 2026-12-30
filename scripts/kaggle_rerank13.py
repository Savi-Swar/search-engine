"""Kaggle kernel: our cross-encoder reranker over our SPLADE's top 100, on BEIR.

Pushed as a private 2xT4 + internet script kernel by
``KIND=rerank13 PHASE=... scripts/kaggle-answer-eval.sh push SHA``, which fills
the placeholders. It clones this repository at a pinned commit and installs
the bench dependencies. The SPLADE model is the v4 checkpoint attached as a
private Kaggle dataset (``search-engine-splade-v4``; its sha256 is recorded);
in phase ``big`` our reranker comes in the same way (a dataset whose slug
contains ``reranker``).

Phases (``PHASE``):

``rehearse`` (unscored): fetch the pinned MarginMSE data (``MSMARCO_MARGIN_MSE``,
each file checked against its sha256), train the reranker for ``STEPS`` steps
on GPU 0 to measure steps per second, encode the ``EVAL`` datasets with
SPLADE on both GPUs keeping each query's top 100 (``splade_slices
--hits-out``), and rerank them on both GPUs with the short-trained model, to
measure pairs per second.

``train``: on GPU 0, train the reranker for ``STEPS`` steps (MarginMSE from
MiniLM-L12, ``bench/train_reranker.py``); at the same time on GPU 1, encode
the ``EVAL`` datasets with SPLADE keeping their top 100; then rerank them on
both GPUs with the trained model. The model is saved to the output for the
next phase.

``xlprobe`` (unscored): for the row's fallback, a larger cross-encoder
(``BASE``, a pinned base-size model): fetch the MarginMSE data, time ``STEPS``
training steps of ``BASE`` on GPU 0 with the experiment's recipe (batch 32,
256 tokens, fp16; peak GPU memory recorded, no weights saved), then time its
scoring of MS MARCO training pairs on one and two GPUs
(``bench/rerank_timing.py``). No BEIR set, SPLADE model or test query is read.

``big``: encode the ``EVAL`` datasets (``a+b`` shares one corpus) with SPLADE
on both GPUs keeping their top 100, then rerank them on both GPUs.

Results files are copied to /kaggle/working/out every 60 s and at the end, so
a session that is stopped keeps every dataset it finished. ``CAP_S`` (seconds
from the script's start; 0 is none) stops the session itself: at the cap every
running command's process group is killed (rc 137), no further command starts,
and the results so far are copied out, so a session never runs past its
ledger cap even when nobody is watching. MS MARCO text
never leaves the run: the outputs hold settings, losses, times, ids and
scores, and the reranker's weights stay in private Kaggle storage.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import shutil
import signal
import subprocess
import threading
import time

SHA = "__SHA__"
PHASE = "__V2_PHASE__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
EVAL = "__EVAL__".split()  # noqa: SIM905 (a placeholder the push fills)
STEPS = int("__STEPS__")
RESULT = "__RESULT__"  # file name stem: <RESULT>_splade, <RESULT>_rerank, <RESULT>_train
CAP_S = int("__CAP_S__")  # stop everything this many seconds after the start; 0: no cap
SLICES = "__SLICES__"  # extra splade_slices arguments, e.g. --slice-docs 200000
BASE = "__BASE__"  # phase xlprobe only: the pinned base model
DISTIL = "data/msmarco-margin"
HITS = "data/hits"
RERANKER_OUT = f"{OUT}/reranker-minilm-l12"
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")
RUSTUP = "https://sh.rustup.rs"
# the settings of the splade13 run (results/splade13_outcome.json)
SPLADE_ARGS = "--amp --q-len 64 --max-length 256 --doc-top-k 256 --batch-tokens 16384"


RUNNING: list[subprocess.Popen] = []
LOCK = threading.Lock()
CAPPED = threading.Event()


def start(cmd: str, env: dict | None = None) -> subprocess.Popen:
    """Start ``cmd`` in its own process group, so the cap can kill all of it."""
    with LOCK:
        if CAPPED.is_set():
            raise RuntimeError("session cap reached; nothing more starts")
        p = subprocess.Popen(
            cmd,
            shell=True,
            executable="/bin/bash",
            cwd=REPO,
            env=env or ENV,
            start_new_session=True,
        )
        RUNNING.append(p)
    return p


def finish(p: subprocess.Popen) -> int:
    rc = p.wait()
    with LOCK:
        RUNNING.remove(p)
    return 137 if CAPPED.is_set() and rc < 0 else rc


def sh(cmd: str, check: bool = True, env: dict | None = None) -> int:
    print(f"\n$ {cmd}", flush=True)
    try:
        rc = finish(start(cmd, env))
    except RuntimeError as e:
        print(f"--- not started: {e}", flush=True)
        rc = 124
    print(f"--- rc={rc}", flush=True)  # 128 + N: killed by signal N (137 SIGKILL)
    if check and rc != 0:
        raise SystemExit(f"command failed with rc {rc}")
    return rc


def cap_watch(deadline: float) -> None:
    """At ``deadline`` (time.time()), kill every running command's group."""
    time.sleep(max(0.0, deadline - time.time()))
    with LOCK:
        CAPPED.set()
        procs = list(RUNNING)
    print(f"[cap] CAP_S {CAP_S} reached; killing {len(procs)} running command(s)", flush=True)
    for p in procs:
        # PermissionError: macOS refuses a group left with only its unreaped leader
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def attached(word: str) -> str:
    """The directory of the one attached model whose path contains ``word``."""
    found = [
        os.path.dirname(p)
        for p in glob.glob("/kaggle/input/**/model.safetensors", recursive=True)
        if word in p
    ]
    if len(found) != 1:
        raise SystemExit(f"expected one attached model with {word!r} in its path, found {found}")
    return found[0]


def copy_out() -> None:
    for f in glob.glob(f"{REPO}/results/{RESULT}_*.json") + glob.glob(
        f"{REPO}/results/{RESULT}_*.json.gz"
    ):
        shutil.copy(f, OUT)
    if os.path.isdir(f"{REPO}/{HITS}"):
        os.makedirs(f"{OUT}/hits", exist_ok=True)
        for f in glob.glob(f"{REPO}/{HITS}/*.hits.json.gz"):
            shutil.copy(f, f"{OUT}/hits/")


def copier(stop: threading.Event) -> None:
    while not stop.wait(60):
        try:
            copy_out()
        except OSError as e:
            print(f"copy_out: {e}", flush=True)


def on_gpu(gpu: int) -> dict:
    return dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu))


def main() -> int:
    if PHASE not in ("rehearse", "train", "big", "xlprobe"):
        raise SystemExit(f"PHASE must be rehearse, train, big or xlprobe, not {PHASE!r}")
    os.makedirs(OUT, exist_ok=True)
    if CAP_S > 0:
        deadline = time.time() + CAP_S
        threading.Thread(target=cap_watch, args=(deadline,), daemon=True).start()
    if PHASE != "xlprobe":
        splade = attached("splade")
        print(f"splade {splade} sha256 {sha256(f'{splade}/model.safetensors')}", flush=True)
    reranker = attached("reranker") if PHASE == "big" else RERANKER_OUT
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
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", False)
    sh("free -g; df -h /tmp /kaggle/working | tail -2", check=False)
    stop = threading.Event()
    threading.Thread(target=copier, args=(stop,), daemon=True).start()
    py = "uv run --no-sync python -m search_engine.bench"
    train = (
        f"{py}.train_reranker --distil {DISTIL} --amp --steps {STEPS} "
        f"--out {RERANKER_OUT} --name {RESULT}_train 2>&1 | tee -a {OUT}/train.log; "
        "exit ${PIPESTATUS[0]}"
    )

    def encode(gpus: int) -> str:
        return (
            f"{py}.splade_slices {' '.join(EVAL)} --model {splade} {SPLADE_ARGS} "
            f"--gpus {gpus} --hits-out {HITS} --out {RESULT}_splade {SLICES} "
            f"2>&1 | tee -a {OUT}/splade.log; exit ${{PIPESTATUS[0]}}"
        )

    names = [n for g in EVAL for n in g.split("+")]
    rerank = (
        f"{py}.rerank13 {' '.join(names)} --hits {HITS} --model {reranker} --amp --gpus 2 "
        f"--out {RESULT}_rerank 2>&1 | tee -a {OUT}/rerank.log; exit ${{PIPESTATUS[0]}}"
    )
    probe = (
        f"{py}.train_reranker --distil {DISTIL} --base {BASE} --amp --probe {STEPS} "
        f"--name {RESULT}_train 2>&1 | tee -a {OUT}/train.log; exit ${{PIPESTATUS[0]}}"
    )
    timing = (
        f"{py}.rerank_timing --base {BASE} --distil {DISTIL} --gpus 1 2 "
        f"--name {RESULT}_timing 2>&1 | tee -a {OUT}/timing.log; exit ${{PIPESTATUS[0]}}"
    )
    rc = 0
    try:
        if PHASE == "xlprobe":
            sh(f"{py}.train_reranker --distil {DISTIL} --fetch-distil")
            rc |= sh(probe, check=False, env=on_gpu(0))
            rc |= sh(timing, check=False)
            return rc
        if PHASE in ("rehearse", "train"):
            t0 = time.time()
            sh(f"{py}.train_reranker --distil {DISTIL} --fetch-distil")
            print(f"margin data fetched in {time.time() - t0:.0f} s", flush=True)
        if PHASE == "rehearse":
            rc |= sh(train, check=False, env=on_gpu(0))
            rc |= sh(encode(2), check=False)
        elif PHASE == "train":
            # training on GPU 0 while GPU 1 encodes; both must finish
            procs = [start(c, e) for c, e in ((train, on_gpu(0)), (encode(1), on_gpu(1)))]
            codes = [finish(p) for p in procs]
            print(f"--- train rc={codes[0]} encode rc={codes[1]}", flush=True)
            rc |= codes[0] | codes[1]
        else:
            rc |= sh(encode(2), check=False)
        if CAPPED.is_set():
            print("session cap reached; nothing reranked", flush=True)
            rc |= 1
        elif os.path.exists(f"{reranker}/config.json"):
            rc |= sh(rerank, check=False)
        else:
            print(f"no reranker at {reranker}; nothing reranked", flush=True)
            rc |= 1
    finally:
        stop.set()
        copy_out()
        if not CAPPED.is_set():
            sh("free -g; dmesg 2>/dev/null | tail -5", check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
