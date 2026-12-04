"""Kaggle kernel: the 200-question answer eval on a free T4, one model at a time.

Pushed as a private GPU (T4) + internet script kernel by
``scripts/kaggle-answer-eval.sh push``, which fills in the placeholders below.
A 7B model next to five other sessions swaps on the 16 GB Mac; Kaggle's T4 has
16 GB of its own and does not touch the local benchmark lock.

The kernel clones this repository at a pinned commit, builds the package
(Rust extension included) and installs Ollama. It downloads the arXiv shards
from the Hugging Face commit pinned in ``search_engine.pins.ARXIV_ABSTRACTS``,
checks each file's sha256 against the pin, and freezes the eval's inputs
(``answer_eval --export-inputs``: the questions, each question's BM25 top-5
passages and the judge-calibration items) with the same code a local run uses;
the frozen file is part of the output, so the local copy can be checked against
it. Phases:

1. ``draft``: Qwen2.5-7B-Instruct answers and judges (the same setup as the
   3B runs), with judge calibration. It refuses to run if the pulled model's
   digest differs from the pinned one. Then ``ollama stop``.
2. ``judge``: Llama 3.1 8B (a different model family) re-judges every
   (sentence, cited passage) pair of phase 1, again only at the pinned digest.
   Still a model judge, not a human.

Everything lands in /kaggle/working/out for ``kaggle kernels output``; every
result records the GPU, the commit and the model digests (``machine.run_env``).
"""

from __future__ import annotations

import hashlib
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
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"  # outside /kaggle/working: the output is only results
OUT = "/kaggle/working/out"
INPUTS = "eval/answers/inputs_answer_eval.json.gz"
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
    for d in ("results", "eval/answers"):
        for name in os.listdir(f"{REPO}/{d}"):
            if "answer_eval_7b" in name or name.startswith("inputs_answer_eval"):
                shutil.copy(f"{REPO}/{d}/{name}", f"{OUT}/{name}")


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
    for i, (path, sha) in enumerate(sorted(pins["files"].items())):
        dest = f"{REPO}/data/arxiv/train-{i}.parquet"
        url = f"https://huggingface.co/datasets/{pins['repo']}/resolve/{pins['revision']}/{path}"
        sh(f"curl -sSfL --retry 6 --retry-delay 15 --retry-all-errors -o {dest} {url}")
        h = hashlib.sha256()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            raise SystemExit(f"{path}: sha256 {h.hexdigest()} != pinned {sha}")
        print(f"{path}: sha256 ok", flush=True)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    sh(f"git clone -q {REPO_URL} {REPO}")
    sh(f"git checkout -q {SHA}", cwd=REPO)
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    sh("uv pip install -q --python .venv/bin/python 'pyarrow>=18'", cwd=REPO)  # parquet only
    fetch_arxiv()
    py = "uv run --no-sync python -m search_engine.bench.answer_eval"
    sh(f"{py} --export-inputs {INPUTS}", cwd=REPO)
    collect()  # the frozen inputs are kept even if a later phase fails
    # The Ollama installer unpacks a zstd archive; the Kaggle image has no zstd.
    sh("apt-get update -qq && apt-get install -y -qq zstd")
    sh("curl -fsSL https://ollama.com/install.sh | sh")
    server = ollama_serve()

    sh(f"ollama pull {QWEN}")
    digests = {QWEN: tags()[QWEN]}
    if digests[QWEN] != QWEN_DIGEST:
        raise SystemExit(f"{QWEN} digest {digests[QWEN]} != pinned {QWEN_DIGEST}; not running")
    env = dict(ENV, SE_LLM_BACKEND="ollama", SE_RUN_ENV=run_env(digests))
    rc = sh(
        f"{py} --inputs {INPUTS} --n 200 --model {QWEN} --out answer_eval_7b",
        cwd=REPO,
        env=env,
        check=False,
    )
    sh(f"ollama stop {QWEN}", check=False)
    collect()
    if rc != 0:
        raise SystemExit(f"draft phase failed ({rc})")

    sh(f"ollama pull {LLAMA}")
    digests[LLAMA] = tags()[LLAMA]
    if digests[LLAMA] != LLAMA_DIGEST:
        raise SystemExit(f"{LLAMA} digest {digests[LLAMA]} != pinned {LLAMA_DIGEST}; not running")
    env = dict(ENV, SE_LLM_BACKEND="ollama", SE_RUN_ENV=run_env(digests))
    rc = sh(
        f"{py} --rejudge eval/answers/judgements_answer_eval_7b.jsonl "
        f"--judge-model {LLAMA} --out answer_eval_7b_judge_llama8b",
        cwd=REPO,
        env=env,
        check=False,
    )
    sh(f"ollama stop {LLAMA}", check=False)
    collect()
    server.terminate()
    with open(f"{OUT}/run_env.json", "w") as f:
        f.write(run_env(digests) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
