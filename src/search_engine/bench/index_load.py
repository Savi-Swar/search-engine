"""Time to load an index file, cold and warm, for one or more builds.

    uv run python src/search_engine/bench/index_load.py data/demo/bm25.idx \\
        --arm check=src --arm no-check=../other-checkout/src --out index_load

Each load runs in a fresh process with ``PYTHONPATH`` set to the arm's
``src/`` directory, so builds from different checkouts can be compared on the
same file; only the ``InvertedIndex.load`` call is timed, not the import. The
file is copied first (the copy is what gets evicted and loaded, so an index a
running server maps is never touched). Each round runs every arm, in an order
that alternates from round to round: one cold load right after the copy is
dropped from the page cache (``memprobe.evict``), then ``--warm`` loads with it
cached. Run it as a file, as above: it imports ``memprobe`` and ``util`` from
its own directory, not from the package under test.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_here = Path(__file__).resolve().parent

CHILD = """
import json, sys, time
import search_engine._core as core
from search_engine import InvertedIndex
t = time.perf_counter()
ix = InvertedIndex.load(sys.argv[1])
s = time.perf_counter() - t
print(json.dumps({"s": s, "mapped": ix.is_mapped, "docs": ix.num_docs, "ext": core.__file__}))
"""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_once(src: Path, path: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src)}
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(path)], env=env, capture_output=True, text=True
    )
    if out.returncode != 0:
        raise SystemExit(f"load failed under {src}: {out.stderr[-2000:]}")
    return json.loads(out.stdout)


def git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(tree), *args], capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    memprobe = _load("memprobe")
    util = _load("util")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("index", type=Path)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=SRC_DIR")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    arms = {}
    for a in args.arm:
        label, src = a.split("=", 1)
        arms[label] = Path(src).resolve()

    tmp = Path(tempfile.mkdtemp(prefix="index-load-", dir=args.index.resolve().parent))
    copy = tmp / args.index.name
    shutil.copyfile(args.index, copy)
    box_before = util.machine()
    runs: dict[str, dict] = {label: {"cold_s": [], "warm_s": []} for label in arms}
    try:
        for r in range(args.rounds):
            order = list(arms) if r % 2 == 0 else list(reversed(arms))
            for label in order:
                memprobe.evict(copy)
                cached = memprobe.cache_resident(copy)
                cold = load_once(arms[label], copy)
                runs[label]["cold_s"].append(cold["s"])
                runs[label].setdefault("cached_share_before_cold", []).append(round(cached, 4))
                for _ in range(args.warm):
                    runs[label]["warm_s"].append(load_once(arms[label], copy)["s"])
                runs[label]["mapped"] = cold["mapped"]
                runs[label]["docs"] = cold["docs"]
                runs[label]["extension"] = cold["ext"]
                print(f"round {r + 1} {label}: cold {cold['s']:.3f} s", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for label, src in arms.items():
        tree = src.parent
        ext = runs[label]["extension"]
        runs[label].update(
            commit=git(tree, "rev-parse", "HEAD"),
            uncommitted_changes=bool(git(tree, "status", "--porcelain", "--untracked-files=no")),
            extension_sha256=hashlib.sha256(Path(ext).read_bytes()).hexdigest(),
            extension=util_tilde(ext),
            cold_median_s=sorted(runs[label]["cold_s"])[len(runs[label]["cold_s"]) // 2],
            warm_median_s=sorted(runs[label]["warm_s"])[len(runs[label]["warm_s"]) // 2],
        )
        print(
            f"{label}: cold median {runs[label]['cold_median_s']:.3f} s, "
            f"warm median {runs[label]['warm_median_s']:.3f} s"
        )
    payload = {
        "index_file": {"name": args.index.name, "bytes": args.index.stat().st_size},
        "rounds": args.rounds,
        "warm_loads_per_round": args.warm,
        "arms": runs,
        "box_before": box_before,
        "machine": util.machine(),
    }
    print(f"wrote {util.save(args.out, payload)}")


def util_tilde(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home) :] if path.startswith(home) else path


if __name__ == "__main__":
    main()
