"""Kaggle CPU kernel: how often a parallel HNSW build has low self-recall,
before and after the self-link fix (results/hnsw_lowrecall.json).

Pushed as a private CPU + internet script kernel by
``scripts/kaggle-hnsw-lowrecall.sh push PRE_SHA FIXED_SHA``, which fills in the
placeholders. For each commit it checks out a worktree, applies the ignored
diagnostic test ``scripts/hnsw-lowrecall/<name>.patch`` (taken from this
repository at ``PATCH_SHA``) and runs it with 16 Rayon threads on the
kernel's cores, so the parallel insert interleaves more than one thread per
core would. Logs land in /kaggle/working/out/<name>/diag.log, with the
saved graphs and summary.txt. The free tier costs nothing.

The 2026-12-05 run embedded the same two patches in the kernel instead of
reading them from a commit; ``search_engine.bench.hnsw_lowrecall`` pins
their sha256.
"""

from __future__ import annotations

import os
import subprocess
import time

PATCH_SHA = "__PATCH_SHA__"
RUNS = (("pre", "__PRE_SHA__"), ("fixed", "__FIXED_SHA__"))
REPO = "https://github.com/Savi-Swar/search-engine.git"
OUT = "/kaggle/working/out"
ENV = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"])


def sh(cmd: str, cwd: str | None = None, env: dict | None = None, log: str | None = None) -> int:
    print("$", cmd, flush=True)
    if log:
        with open(log, "w") as f:
            rc = subprocess.run(
                cmd, shell=True, cwd=cwd, env=env or ENV, stdout=f, stderr=subprocess.STDOUT
            ).returncode
    else:
        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env or ENV).returncode
    print("exit", rc, flush=True)
    return rc


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    sh("curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh")
    sh("sh /tmp/rustup.sh -y -q --profile minimal")
    sh(f"git clone -q {REPO} /tmp/se && git -C /tmp/se checkout -q {PATCH_SHA}")
    summary: dict = {"cores": os.cpu_count(), "rayon_threads": 16}
    rc = 0
    for name, sha in RUNS:
        wt = f"/tmp/wt_{name}"
        sh(f"git worktree add -q --detach {wt} {sha}", cwd="/tmp/se")
        apply_rc = sh(f"git apply /tmp/se/scripts/hnsw-lowrecall/{name}.patch", cwd=wt)
        d = f"{OUT}/{name}"
        os.makedirs(d, exist_ok=True)
        env = dict(ENV, DIAG_DIR=d, DIAG_BUILDS="1500", RAYON_NUM_THREADS="16")
        t0 = time.time()
        test_rc = sh(
            "cargo test -p searchcore --lib diag_low_recall_parallel_build"
            " -- --ignored --nocapture",
            cwd=wt,
            env=env,
            log=f"{d}/diag.log",
        )
        summary[name] = {
            "sha": sha,
            "apply_exit": apply_rc,
            "test_exit": test_rc,
            "seconds": time.time() - t0,
        }
        with open(f"{OUT}/summary.txt", "w") as f:
            f.write(repr(summary))
        rc |= apply_rc | test_rc
    print(summary)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
