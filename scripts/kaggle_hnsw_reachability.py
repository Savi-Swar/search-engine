"""Kaggle CPU kernel: 1M HNSW recall and QPS before and after the reachability repair.

Filled in and pushed by ``scripts/kaggle-hnsw-reachability.sh``. Builds the
extension twice, at OLD_SHA (before the repair) and NEW_SHA, then on the 1M
arXiv vectors (private dataset, sha256-checked):

1. old code builds the graph exactly as the 1M headline did and saves it;
2. the saved graph is searched with the old code (unrepaired) and with the new
   code (repaired while loading), twice each, interleaved, for QPS;
3. the new code builds a fresh graph.

Every phase writes a JSON into /kaggle/working/out.
"""

import glob
import hashlib
import os
import shutil
import subprocess

OLD_SHA = "__OLD_SHA__"
NEW_SHA = "__NEW_SHA__"
REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
FILES = {  # sha256 of data/vectors/arxiv_cs_1000000{,.queries,.truth10}.npy
    "arxiv_cs_1000000.npy": "19530689df199b849e5683aa6b29309e9854a3b8ad22b17c4c4327fb2cdd5c48",
    "arxiv_cs_1000000.queries.npy": (
        "46ad701eb25cc4a278ec0c078208b97b2b26a7ef2aa249ed458ec9b2d16b008a"
    ),
    "arxiv_cs_1000000.truth10.npy": (
        "a5f43cf587c4ef5632da7557f9ead01298dde805355d7c493ffbd70aa4e28158"
    ),
}
# Checkouts, builds and the graph live outside /kaggle/working, which is the
# kernel output; only the phase JSONs go there.
WORK = "/tmp/se"
OUT = "/kaggle/working/out"
ENV = dict(os.environ, PATH=f"{os.path.expanduser('~/.cargo/bin')}:{os.environ['PATH']}")


def sh(cmd: str, cwd: str | None = None) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, check=True)


def data_dir() -> str:
    hits = glob.glob("/kaggle/input/**/arxiv_cs_1000000.npy", recursive=True)
    if not hits:
        raise SystemExit("dataset not mounted")
    d = os.path.dirname(hits[0])
    for name, want in FILES.items():
        h = hashlib.sha256()
        with open(os.path.join(d, name), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise SystemExit(f"{name}: sha256 {h.hexdigest()} != {want}")
    print("dataset sha256 ok", flush=True)
    return d


def checkout(sha: str, name: str) -> str:
    repo = f"{WORK}/{name}"
    sh(f"git clone -q {REPO_URL} {repo}")
    sh(f"git checkout -q {sha}", cwd=repo)
    sh("uv sync -q --python 3.12", cwd=repo)  # release build of the extension
    return repo


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    data = data_dir()
    vectors = f"{data}/arxiv_cs_1000000.npy"
    sh("curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh")
    sh("sh /tmp/rustup.sh -y -q --profile minimal")
    sh("pip install -q uv")
    old, new = checkout(OLD_SHA, "old"), checkout(NEW_SHA, "new")
    # One copy of the driver, outside both checkouts, so each venv imports its own
    # extension and nothing else from the other tree.
    script = f"{WORK}/hnsw_reachability.py"
    shutil.copy(f"{new}/src/search_engine/bench/hnsw_reachability.py", script)
    graph = f"{WORK}/old.hnsw"

    def run(repo: str, args: str) -> None:
        sh(f"{repo}/.venv/bin/python -I {script} {args} --vectors {vectors}")

    run(old, f"build --save {graph} --label old --out {OUT}/build_old.json")
    for rnd in (1, 2):
        run(old, f"load --load {graph} --label before --out {OUT}/load_before_{rnd}.json")
        run(new, f"load --load {graph} --label after --out {OUT}/load_after_{rnd}.json")
    os.remove(graph)
    run(new, f"build --label new --out {OUT}/build_new.json")
    run(new, f"build --label new2 --out {OUT}/build_new_2.json")
    sh(f"git rev-parse HEAD > {OUT}/old_sha", cwd=old)
    sh(f"git rev-parse HEAD > {OUT}/new_sha", cwd=new)


if __name__ == "__main__":
    main()
