"""Kaggle kernel: answer layer v2's 1,000-question evaluation, one session per phase.

Pushed as a private GPU (T4) + internet script kernel by
``KIND=answer-v2 PHASE=<phase> scripts/kaggle-answer-eval.sh push [SHA]``,
which fills in the placeholders below. DESIGN.md 2.6 and its "Running it" note
fix the plan: three sessions, each ending in a commit that freezes what the
next one reads. The kernel clones this repository at a pinned commit, builds
the package, downloads the arXiv shards pinned in ``search_engine.pins`` and
checks their sha256, then runs one phase with Qwen2.5-7B-Instruct at its
pinned digest (it refuses any other):

- ``questions`` (session 1): ``answer_eval_v2 --generate`` writes the 400
  new single-hop, 250 multi-hop and 150 out-of-corpus questions and the
  generation record; ``--export-inputs`` freezes all four sets with their
  BM25 top-5. Refuses to run if the commit already has the new question
  files: they are generated once.
- ``answers`` (session 2): needs the questions and the frozen inputs
  committed at this commit. It exports the inputs again and stops unless the
  bytes equal the committed file (same index, same top-5). Then v2 on the
  existing 200 (the pilot; the session stops if it is broken, by the rule in
  DESIGN.md's 2026-12-12 addendum), v2 on the other three sets and v1 on all
  four, every answer unjudged. After each run, every stored search whose query
  is the question itself must have returned the frozen top-5, or the session
  stops. The answers are committed; the negatives are then built from them on
  a GitHub runner (``answer_v2_negatives``), not here.
- ``judges`` (session 3) is not written yet: it is written against the
  committed answers and negatives.

Everything lands in /kaggle/working/out for ``kaggle kernels output``; each
result records the GPU, the commit and the model digest (``machine.run_env``).
"""

from __future__ import annotations

import filecmp
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request

SHA = "__SHA__"
PHASE = "__V2_PHASE__"
QWEN = "__QWEN__"
QWEN_DIGEST = "__QWEN_DIGEST__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"  # outside /kaggle/working: the output is only results
OUT = "/kaggle/working/out"
HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")
PY = "uv run --no-sync python -m search_engine.bench."
NEW_SETS = [
    "eval/answers/questions_single_new.jsonl",
    "eval/answers/questions_multihop.jsonl",
    "eval/answers/questions_out_of_corpus.jsonl",
]
INPUTS = "eval/answers/inputs_answer_v2.json.gz"
GENERATION = "eval/answers/generation_answer_v2.json"
PILOT = "answer_v2_1000_v2_single"
REST = "answer_v2_1000_v2_rest"
V1 = "answer_v2_1000_v1"


def sh(cmd: str, cwd: str | None = REPO, env: dict | None = None, check: bool = True) -> int:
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
            "phase": PHASE,
            "ollama": version,
            "model_digests": digests,
        }
    )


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


def collect() -> None:
    """Copy whatever this phase has produced so far; kept even if a later step fails."""
    paths = [
        *NEW_SETS,
        INPUTS,
        GENERATION,
        *(f"results/{name}.json" for name in (PILOT, REST, V1)),  # never the frozen prediction
    ]
    for p in paths:
        src = p if p.startswith("/") else f"{REPO}/{p}"
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/{os.path.basename(src)}")


def setup() -> dict[str, str]:
    sh(f"git clone -q {REPO_URL} {REPO}", cwd=None)
    sh(f"git checkout -q {SHA}")
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal", cwd=None)
    sh("pip install -q uv", cwd=None)
    sh("uv sync -q --python 3.12")
    sh("uv pip install -q --python .venv/bin/python 'pyarrow>=18'")  # parquet only
    fetch_arxiv()
    # The Ollama installer unpacks a zstd archive; the Kaggle image has no zstd.
    sh("apt-get update -qq && apt-get install -y -qq zstd", cwd=None)
    sh("curl -fsSL https://ollama.com/install.sh | sh", cwd=None)
    ollama_serve()
    sh(f"ollama pull {QWEN}", cwd=None)
    digests = {QWEN: tags()[QWEN]}
    check_digest(digests[QWEN])
    return digests


def check_digest(found: str) -> None:
    if found != QWEN_DIGEST:
        raise SystemExit(f"{QWEN} digest {found} != pinned {QWEN_DIGEST}; not running")


def pilot_ok(name: str) -> str | None:
    """None if v2's run on the existing 200 looks like a working pipeline, else why not."""
    with open(f"{REPO}/results/{name}.json") as f:
        records = json.load(f)["answers"]["single"]
    answered = [r for r in records if not r["abstained"]]
    sentences = sum(len(r["sentences"]) for r in answered)
    print(f"pilot: {len(records)} questions, {len(answered)} answered, {sentences} sentences")
    if len(records) != 200:
        return f"{len(records)} records, not 200"
    if len(answered) < 100:
        return f"only {len(answered)} of 200 answered"
    if sentences == 0:
        return "no final sentence"
    return None


def retrieval_mismatches(name: str) -> list[str]:
    """Every stored search of results/<name>.json whose query is the question
    itself against the frozen top-k: v1's, and v2's when the planner issued no
    sub-query, must have one, and its ids must equal the frozen ids in order."""
    with gzip.open(f"{REPO}/{INPUTS}") as f:
        frozen = json.load(f)
    want = {
        (kind, row["id"]): [p["doc_id"] for p in row["passages"]]
        for kind, rows in frozen["sets"].items()
        for row in rows
    }
    with open(f"{REPO}/results/{name}.json") as f:
        payload = json.load(f)
    bad = []
    for kind, records in payload["answers"].items():
        for r in records:
            q = r["question"]
            own = [h for h in r["query_hits"] if h["query"] == q]
            if not own and (payload["layer"] == "v1" or r["queries"] == [q]):
                bad.append(f"{kind}/{r['id']}: no stored search for the question")
            for h in own:
                if h["k"] != frozen["k"] or h["ids"] != want[(kind, r["id"])]:
                    bad.append(f"{kind}/{r['id']}: {h['ids']} != frozen {want[(kind, r['id'])]}")
    return bad


def drafted(name: str) -> None:
    collect()
    bad = retrieval_mismatches(name)
    if bad:
        raise SystemExit(f"{name}: {len(bad)} searches differ from the frozen inputs: {bad[:3]}")
    print(f"{name}: every search for the question returned the frozen top-k", flush=True)


def phase_questions(env: dict) -> None:
    done = [p for p in NEW_SETS if os.path.exists(f"{REPO}/{p}")]
    if done:
        raise SystemExit(f"{SHA} already has {done}; the questions are generated once")
    sh(f"{PY}answer_eval_v2 --generate --model {QWEN}", env=env)
    collect()
    sh(f"{PY}answer_eval_v2 --export-inputs", env=env)
    collect()


def phase_answers(env: dict) -> None:
    missing = [p for p in [*NEW_SETS, INPUTS] if not os.path.exists(f"{REPO}/{p}")]
    if missing:
        raise SystemExit(f"{SHA} lacks {missing}: run and commit PHASE=questions first")
    sh(f"{PY}answer_eval_v2 --export-inputs /tmp/inputs_check.json.gz", env=env)
    if not filecmp.cmp("/tmp/inputs_check.json.gz", f"{REPO}/{INPUTS}", shallow=False):
        raise SystemExit("re-exported inputs differ from the committed ones; not drafting")
    print("re-exported inputs equal the committed file", flush=True)
    model = f"--model {QWEN} --judge none"
    sh(f"{PY}answer_eval_v2 --layer v2 {model} --sets single --out {PILOT}", env=env)
    drafted(PILOT)
    why = pilot_ok(PILOT)
    if why:
        raise SystemExit(f"pilot failed: {why}; stopping before the other 800 questions")
    sets = "--sets single_new multihop out_of_corpus"
    sh(f"{PY}answer_eval_v2 --layer v2 {model} {sets} --out {REST}", env=env)
    drafted(REST)
    sh(f"{PY}answer_eval_v2 --layer v1 {model} --out {V1}", env=env)
    drafted(V1)


def main() -> int:
    if PHASE not in ("questions", "answers"):
        raise SystemExit(f"PHASE {PHASE!r}: only questions and answers are written")
    os.makedirs(OUT, exist_ok=True)
    digests = setup()
    env = dict(ENV, SE_LLM_BACKEND="ollama", SE_RUN_ENV=run_env(digests))
    try:
        phase_questions(env) if PHASE == "questions" else phase_answers(env)
    finally:
        collect()
        sh(f"ollama stop {QWEN}", cwd=None, check=False)
        with open(f"{OUT}/run_env.json", "w") as f:
            f.write(run_env(digests) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
