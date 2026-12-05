"""Kaggle kernel: both answer judges against public human attribution labels.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=judge scripts/kaggle-answer-eval.sh push``, which fills in the
placeholders. It clones this repository at a pinned commit, builds the package,
installs Ollama, and judges the committed ``eval/judge_validation/items.json.gz``
(ALCE and AttributionBench items with human labels; none of the labels are
ours) with each pinned judge in turn: Qwen2.5-7B-Instruct (the answer eval's
judge), then Llama 3.1 8B. Each refuses to run if the pulled model's digest
differs from the pin. Results go to /kaggle/working/out.

With JUDGE_SET = "closer" (``KIND=judge2``) it instead builds the SciFact and
full ExpertQA items from their pinned downloads (SciFact is CC BY-NC, so its
text is never committed) and judges them with the 7B judge only: that is the
judge whose error rates the citation-precision correction needs.

With JUDGE_SET = "negatives" (``KIND=judge3``) both judges judge the committed
constructed negatives ``eval/judge_negatives/items.json.gz``
(bench/judge_negatives.py): each of our cited pairs again, and three abstracts
of other papers that cannot support its sentence.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request

SHA = "__SHA__"
QWEN = "__QWEN__"
QWEN_DIGEST = "__QWEN_DIGEST__"
LLAMA = "__LLAMA__"
LLAMA_DIGEST = "__LLAMA_DIGEST__"
JUDGE_SET = "__JUDGE_SET__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
ITEMS = "eval/judge_validation/items.json.gz"
CLOSER = "data/judge_validation/items_closer.json.gz"
NEGATIVES = "eval/judge_negatives/items.json.gz"
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")


def sh(cmd: str, cwd: str | None = None, env: dict | None = None, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd, env=env or ENV, check=check).returncode


def tags() -> dict[str, str]:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as r:
        return {m["name"]: m["digest"] for m in json.load(r)["models"]}


def ollama_serve() -> subprocess.Popen:
    log = open(f"{OUT}/ollama.log", "w")  # noqa: SIM115 (kept open for the server's lifetime)
    env = dict(ENV, OLLAMA_MAX_LOADED_MODELS="1")
    proc = subprocess.Popen(["ollama", "serve"], stdout=log, stderr=log, env=env)
    for _ in range(120):
        try:
            tags()
            return proc
        except OSError:
            time.sleep(1)
    raise SystemExit("ollama did not start; see ollama.log")


def run_env(digests: dict[str, str]) -> str:
    gpu = subprocess.run(
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    version = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    return json.dumps(
        {
            "where": "Kaggle script kernel, free GPU tier",
            "gpu": gpu,
            "commit": SHA,
            "ollama": version,
            "model_digests": digests,
        }
    )


def collect() -> None:
    for name in os.listdir(f"{REPO}/results"):
        if name.startswith(("judge_validation_", "judge_negatives_")):
            shutil.copy(f"{REPO}/results/{name}", f"{OUT}/{name}")


def judge(
    model: str,
    pinned: str,
    out: str,
    digests: dict[str, str],
    items: str = ITEMS,
    module: str = "judge_validation",
) -> int:
    sh(f"ollama pull {model}")
    digests[model] = tags()[model]
    if digests[model] != pinned:
        raise SystemExit(f"{model} digest {digests[model]} != pinned {pinned}; not running")
    env = dict(ENV, SE_LLM_BACKEND="ollama", SE_RUN_ENV=run_env({model: digests[model]}))
    rc = sh(
        f"uv run --no-sync python -m search_engine.bench.{module} "
        f"--items {items} --judge-model {model} --out {out}",
        cwd=REPO,
        env=env,
        check=False,
    )
    sh(f"ollama stop {model}", check=False)
    collect()
    return rc


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    sh(f"git clone -q {REPO_URL} {REPO}")
    sh(f"git checkout -q {SHA}", cwd=REPO)
    rustup, ollama = "https://sh.rustup.rs", "https://ollama.com/install.sh"
    sh(f"curl -sSf {rustup} -o /tmp/rustup.sh && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    # The Ollama installer unpacks a zstd archive; the Kaggle image has no zstd.
    sh("apt-get update -qq && apt-get install -y -qq zstd")
    sh(f"curl -fsSL {ollama} -o /tmp/ollama.sh && sh /tmp/ollama.sh")
    server = ollama_serve()
    digests: dict[str, str] = {}
    rc = 0
    if JUDGE_SET == "negatives":
        # constructed in-domain negatives: frozen and committed before this run
        for model, pinned, out in (
            (QWEN, QWEN_DIGEST, "judge_negatives_qwen7b"),
            (LLAMA, LLAMA_DIGEST, "judge_negatives_llama8b"),
        ):
            rc |= judge(model, pinned, out, digests, NEGATIVES, "judge_negatives")
    elif JUDGE_SET == "closer":
        export = "uv run --no-sync python -m search_engine.bench.judge_validation"
        sh(f"{export} --export-closer {CLOSER}", cwd=REPO)
        rc = judge(QWEN, QWEN_DIGEST, "judge_validation_closer_qwen7b", digests, CLOSER)
    else:
        rc = judge(QWEN, QWEN_DIGEST, "judge_validation_qwen7b", digests)
        rc |= judge(LLAMA, LLAMA_DIGEST, "judge_validation_llama8b", digests)
    server.terminate()
    with open(f"{OUT}/run_env.json", "w") as f:
        f.write(run_env(digests) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
