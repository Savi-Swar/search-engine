"""Kaggle kernel: answer layer v1 vs v2 on 1,200 questions, on a free T4.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=answer2 scripts/kaggle-answer-eval.sh push``. It clones this repository
at a pinned commit, builds the package, downloads the pinned arXiv shards
(sha256-checked), installs Ollama and pulls Qwen2.5-7B-Instruct at the pinned
digest. Phases (``bench/answer_eval_v2.py``):

1. ``generate``: unless the commit already has them (normally written by the
   GitHub Actions matrix, ``.github/workflows/questions.yml``), the model
   writes the question sets: 1,000 single-hop questions
   (``questions_1k.jsonl``), 100 multi-hop and 100 out-of-corpus. The
   questions are model-written, by the same model that answers them.
2. ``draft``: layer v1 and layer v2 (planning, sentence verification,
   refusal) answer every question, unjudged.
3. ``judge``: the same 7B judge whose error against public human labels is
   measured by ``bench/judge_validation.py`` judges every (sentence, cited
   passage) pair, so the citation precision can be corrected for that error.

Everything lands in /kaggle/working/out; the free tier costs nothing.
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
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"
OUT = "/kaggle/working/out"
SETS = "single_1k multihop out_of_corpus"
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
            if name.startswith(("answer_v2_eval", "questions_")):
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


def install() -> None:
    sh(f"git clone -q {REPO_URL} {REPO}")
    sh(f"git checkout -q {SHA}", cwd=REPO)
    # Same installers as the other kernels (scripts/kaggle_answer_eval.py).
    rustup, ollama = "https://sh.rustup.rs", "https://ollama.com/install.sh"
    sh(f"curl -sSf {rustup} -o /tmp/rustup.sh && sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    sh("uv pip install -q --python .venv/bin/python 'pyarrow>=18'", cwd=REPO)  # parquet only
    # The Ollama installer unpacks a zstd archive; the Kaggle image has no zstd.
    sh("apt-get update -qq && apt-get install -y -qq zstd")
    sh(f"curl -fsSL {ollama} -o /tmp/ollama.sh && sh /tmp/ollama.sh")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    install()
    fetch_arxiv()
    server = ollama_serve()
    sh(f"ollama pull {QWEN}")
    digests = {QWEN: tags()[QWEN]}
    if digests[QWEN] != QWEN_DIGEST:
        raise SystemExit(f"{QWEN} digest {digests[QWEN]} != pinned {QWEN_DIGEST}; not running")
    env = dict(ENV, SE_LLM_BACKEND="ollama", SE_RUN_ENV=run_env(digests))
    py = f"uv run --no-sync python -m search_engine.bench.answer_eval_v2 --model {QWEN}"
    sets = [f"{REPO}/eval/answers/questions_{n}.jsonl" for n in ("1k", "multihop", "out_of_corpus")]
    if not all(os.path.exists(f) for f in sets):  # normally committed from the Actions run
        sh(f"{py} --generate --n-single 1000 --n-multihop 100 --n-ooc 100", cwd=REPO, env=env)
    collect()
    rc = 0
    for layer in ("v1", "v2"):
        out = f"answer_v2_eval_{layer}"
        rc |= sh(f"{py} --layer {layer} --sets {SETS} --out {out}", cwd=REPO, env=env, check=False)
        collect()
    for layer in ("v1", "v2"):
        rc |= sh(
            f"{py} --rejudge answer_v2_eval_{layer} --judge {QWEN}", cwd=REPO, env=env, check=False
        )
        collect()
    sh(f"ollama stop {QWEN}", check=False)
    server.terminate()
    with open(f"{OUT}/run_env.json", "w") as f:
        f.write(run_env(digests) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
