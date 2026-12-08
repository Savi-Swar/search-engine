"""Kaggle kernel: the DEEP 10M study (DESIGN.md section 8) on a free CPU session.

Pushed as a private CPU + internet script kernel by
``scripts/kaggle-deep10m.sh push``, which fills in ``__SHA__`` and ``__PART__``.
The 16 GB Mac cannot hold three 10M-vector indexes next to the other projects,
and Kaggle's CPU sessions (4 vCPU, about 30 GB, 12 h) do not touch the local
benchmark lock.

Parts, one kernel each, so every kernel fits in 12 h with margin:

* ``ours``, ``hnswlib``, ``faiss``: one library over the first 10M DEEP vectors.
* ``scaling``: all three libraries at 1M, 2M and 5M, smallest first.

Each kernel clones the repository at the pinned commit, builds the extension in
release mode with ``-C target-cpu=native`` (hnswlib's own build uses
``-march=native``; the faiss-cpu wheel picks its SIMD level at run time), and
installs the pinned hnswlib / faiss-cpu. It downloads the base prefix with one
HTTP range request (``base.1B.fbin`` is 384 GB; only ``8 + n * 96 * 4`` bytes
are fetched), checks every file's size, the query file's MD5 against its ETag,
and records each file's sha256. Exact ground truth for every prefix size is
computed in the kernel (``search_engine.bench.deep truth``, numpy brute force)
and saved with its sha256; at 10M it is also checked against the
big-ann-benchmarks ``deep-10M`` ground truth. Every library then runs in its own
process (``deep run``), so peak RSS is per library.

A time budget stops starting new steps after 11 h so whatever finished is
still collected. Everything lands in /kaggle/working/out for
``kaggle kernels output``; ``status.json`` lists every step with its exit code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time

SHA = "__SHA__"
PART = "__PART__"
HNSWLIB_VERSION = "0.8.0"
FAISS_VERSION = "1.16.0"
M, EF_CONSTRUCTION = 16, 200
EFS = [10, 20, 40, 80, 160, 320, 640]
REPEATS = 5

REPO_URL = "https://github.com/Savi-Swar/search-engine.git"
REPO = "/tmp/search-engine"  # outside /kaggle/working: the output is only results
DATA = "/tmp/deep"
OUT = "/kaggle/working/out"
DEEP = "https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP"
BASE_URL = f"{DEEP}/base.1B.fbin"
QUERIES_URL = f"{DEEP}/query.public.10K.fbin"
QUERIES_BYTES = 8 + 10_000 * 96 * 4
QUERIES_MD5 = "369d06140c8db325bdb62d621dfa2a67"  # the object's ETag (single-part upload)
GT10M_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_10M/deep-10M"
GT10M_BYTES = 8 + 10_000 * 100 * 8
MIL = 1_000_000
LIBS = ("ours", "hnswlib", "faiss")
PARTS = {
    lib: {"n": 10 * MIL, "truth": [1 * MIL, 2 * MIL, 5 * MIL, 10 * MIL], "runs": [(10 * MIL, lib)]}
    for lib in LIBS
}
PARTS["scaling"] = {
    "n": 5 * MIL,
    "truth": [1 * MIL, 2 * MIL, 5 * MIL],
    "runs": [(n, lib) for n in (1 * MIL, 2 * MIL, 5 * MIL) for lib in LIBS],
}
RUSTFLAGS = "-C target-cpu=native"
BUILDS = {
    "ours": f"maturin release build, RUSTFLAGS='{RUSTFLAGS}'",
    "hnswlib": f"hnswlib {HNSWLIB_VERSION} sdist built in the kernel (-O3 -march=native)",
    "faiss": f"faiss-cpu {FAISS_VERSION} manylinux wheel (SIMD level chosen at run time)",
}

VERSIONS_PY = """
import json
from importlib import metadata
out = {}
for p in ("numpy", "search-engine", "hnswlib", "faiss-cpu"):
    try:
        out[p] = metadata.version(p)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps(out))
"""

HOME = os.path.expanduser("~")
ENV = dict(os.environ, PATH=f"{HOME}/.cargo/bin:{HOME}/.local/bin:{os.environ['PATH']}")
START = time.monotonic()
BUDGET_S = 11 * 3600
STEPS: list[dict] = []


def remaining() -> float:
    return BUDGET_S - (time.monotonic() - START)


def sh(cmd: str, name: str, cwd: str | None = None, env: dict | None = None) -> int:
    """Run one step under the time budget; record it in STEPS. Never raises."""
    left = remaining()
    print(f"\n[{(time.monotonic() - START) / 60:.1f} min] {name}: $ {cmd}", flush=True)
    step = {"step": name, "cmd": cmd}
    if left < 60:
        step.update(rc=None, skipped="time budget spent")
        STEPS.append(step)
        return 1
    t0 = time.monotonic()
    try:
        rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env or ENV, timeout=left).returncode
    except subprocess.TimeoutExpired:
        rc, step["timed_out"] = 124, True
    step.update(rc=rc, seconds=round(time.monotonic() - t0, 1))
    STEPS.append(step)
    write_status()
    return rc


def write_status() -> None:
    with open(f"{OUT}/status.json", "w") as f:
        json.dump({"part": PART, "commit": SHA, "steps": STEPS}, f, indent=2)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: str, nbytes: int, ranged: bool) -> bool:
    """Download (a prefix of) ``url``; true when the file has exactly ``nbytes``."""
    rng = f"-r 0-{nbytes - 1} " if ranged else ""
    # --max-filesize: a server that ignored the range would start sending 384 GB
    rc = sh(
        f"curl -sSfL --retry 6 --retry-delay 15 --retry-all-errors {rng}"
        f"--max-filesize {nbytes} -o {dest} {url}",
        f"download {os.path.basename(dest)}",
    )
    size = os.path.getsize(dest) if os.path.exists(dest) else -1
    if rc != 0 or size != nbytes:
        print(f"{dest}: rc {rc}, {size} bytes, expected {nbytes}", flush=True)
        return False
    return True


def collect() -> None:
    os.makedirs(f"{OUT}/truth", exist_ok=True)
    for name in os.listdir(f"{REPO}/results"):
        if name.startswith("deep") and name.endswith(".json"):
            shutil.copy(f"{REPO}/results/{name}", f"{OUT}/{name}")
    if os.path.isdir(DATA):
        for name in os.listdir(DATA):
            if name.startswith("truth_") and name.endswith(".npy"):
                shutil.copy(f"{DATA}/{name}", f"{OUT}/truth/{name}")
    write_status()


def run_env(versions: dict) -> str:
    cpu = subprocess.run(
        "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|Socket|L3'",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return json.dumps(
        {
            "where": "Kaggle CPU",
            "kernel_part": PART,
            "commit": SHA,
            "lscpu": cpu,
            "versions": versions,
            "rustflags": RUSTFLAGS,
        }
    )


def main() -> int:
    if PART not in PARTS:
        raise SystemExit(f"unknown part {PART!r}")
    plan = PARTS[PART]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    sh("nproc; free -g; df -h /tmp /kaggle/working; lscpu | head -20", "machine")
    if sh(f"git clone -q {REPO_URL} {REPO} && git -C {REPO} checkout -q {SHA}", "clone"):
        raise SystemExit("clone failed")
    # The installer is downloaded to a file first, then run.
    sh("curl -sSf --retry 4 -o /tmp/rustup-init.sh https://sh.rustup.rs", "rustup download")
    sh("sh /tmp/rustup-init.sh -y -q --profile minimal", "rustup install")
    sh("pip install -q uv", "uv")
    if sh("uv sync -q --python 3.12", "build", cwd=REPO, env=dict(ENV, RUSTFLAGS=RUSTFLAGS)):
        raise SystemExit("uv sync failed")
    libs = {lib for _, lib in plan["runs"]}
    pins = []
    if "hnswlib" in libs:
        pins.append(f"hnswlib=={HNSWLIB_VERSION}")
    if "faiss" in libs:
        pins.append(f"faiss-cpu=={FAISS_VERSION}")
    if pins and sh(
        f"uv pip install -q --python .venv/bin/python {' '.join(pins)}", "pins", cwd=REPO
    ):
        raise SystemExit("installing the pinned libraries failed")
    got = subprocess.run(
        [".venv/bin/python", "-c", VERSIONS_PY], cwd=REPO, capture_output=True, text=True
    )
    versions = json.loads(got.stdout or "{}")
    print("versions", versions, flush=True)

    n = plan["n"]
    base, queries, gt = f"{DATA}/base.fbin", f"{DATA}/query.public.10K.fbin", f"{DATA}/deep-10M"
    data: dict = {"base_url": BASE_URL, "rows": n, "queries_url": QUERIES_URL}
    if not fetch(BASE_URL, base, 8 + n * 96 * 4, ranged=True):
        collect()
        raise SystemExit("base download failed")
    if not fetch(QUERIES_URL, queries, QUERIES_BYTES, ranged=False):
        collect()
        raise SystemExit("queries download failed")
    data["queries_md5"] = md5(queries)
    if data["queries_md5"] != QUERIES_MD5:
        collect()
        raise SystemExit(f"queries md5 {data['queries_md5']} != ETag {QUERIES_MD5}")
    data["base_prefix_sha256"] = sha256(base)
    data["queries_sha256"] = sha256(queries)
    official = ""
    if 10 * MIL in plan["truth"] and fetch(GT10M_URL, gt, GT10M_BYTES, ranged=False):
        data["official_gt_10m_url"] = GT10M_URL
        data["official_gt_10m_sha256"] = sha256(gt)
        official = f"--official-10m {gt}"
    with open(f"{OUT}/data.json", "w") as f:
        json.dump(data, f, indent=2)
    print(json.dumps(data, indent=2), flush=True)

    threads = len(os.sched_getaffinity(0))
    env = dict(
        ENV,
        SE_WHERE="Kaggle CPU",
        SE_RUN_ENV=run_env(versions),
        SE_DEEP_BUILDS=json.dumps(BUILDS),
        RAYON_NUM_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
    )
    py = "uv run --no-sync python -m search_engine.bench.deep"
    common = f"--base {base} --queries {queries}"
    sizes = " ".join(str(s) for s in plan["truth"])
    rc = sh(
        f"{py} truth {common} --sizes {sizes} --out-dir {DATA} --name deep_truth_{PART} {official}",
        "truth",
        cwd=REPO,
        env=env,
    )
    collect()
    if rc != 0:
        raise SystemExit("ground truth failed")
    failed = []
    for size, lib in plan["runs"]:
        name = f"deep{size // MIL}m_{lib}"
        rc = sh(
            f"{py} run {common} --lib {lib} --n {size} --truth {DATA}/truth_{size}.npy "
            f"--m {M} --ef-construction {EF_CONSTRUCTION} --efs {' '.join(map(str, EFS))} "
            f"--threads {threads} --repeats {REPEATS} --name {name} "
            f"--session {'shared' if PART == 'scaling' else 'own'}",
            name,
            cwd=REPO,
            env=env,
        )
        collect()
        if rc != 0:
            failed.append(name)
    print(f"\nfailed: {failed}" if failed else "\nall runs finished", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
