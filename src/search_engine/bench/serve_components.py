"""Footprint added by each piece the demo server loads, in one process.

    uv run python src/search_engine/bench/serve_components.py data/demo \\
        --label mapped --out serve_components_mapped
    PYTHONPATH=../other-checkout/src uv run python src/search_engine/bench/serve_components.py \\
        data/demo --label heap --out serve_components_heap

Loads, in the order ``serve.Engine.from_env`` does for the demo, the live index
over ``bm25.idx`` (``--index`` picks another base file), the snippet store, the
speller and the autocomplete table, and records the process footprint
(``memprobe.memory``) after each. Run it as a file, as above, so it can measure
another checkout's package through ``PYTHONPATH``: it imports ``memprobe`` from
its own directory, not from the package under test.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

_here = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    memprobe = _load("memprobe")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--index", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pid = os.getpid()
    rows: list[dict] = []
    last = [0]

    def mark(step: str, t0: float) -> None:
        m = {k: round(v / 2**20, 1) for k, v in memprobe.memory(pid).items()}
        rows.append(
            {
                "step": step,
                "seconds": round(time.perf_counter() - t0, 2),
                "added_footprint_mb": round(m["footprint"] - last[0], 1),
                **{f"{k}_mb": v for k, v in m.items()},
            }
        )
        last[0] = m["footprint"]
        print(rows[-1], flush=True)

    t = time.perf_counter()
    import search_engine
    import search_engine.serve

    mark("import serve", t)
    from search_engine import Autocomplete, Speller
    from search_engine.docstore import DocStore
    from search_engine.live import LiveIndex

    live = Path(tempfile.mkdtemp(prefix="serve-components-"))
    shutil.copytree(args.dir / "live", live, dirs_exist_ok=True)
    index = args.index or args.dir / "bm25.idx"
    try:
        t = time.perf_counter()
        lexical = LiveIndex.open(live, base=str(index))
        mark("lexical index (live over the base file)", t)
        t = time.perf_counter()
        docs = DocStore(args.dir / "docs.jsonl")
        mark("snippet store", t)
        t = time.perf_counter()
        speller = Speller.load(str(args.dir / "speller.bin"))
        mark("speller", t)
        t = time.perf_counter()
        ac = Autocomplete.load(str(args.dir / "autocomplete.bin"))
        mark("autocomplete", t)
        del lexical, docs, speller, ac
    finally:
        shutil.rmtree(live, ignore_errors=True)
    tree = Path(search_engine.__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    util = _load("util")
    payload = {
        "label": args.label,
        "package": "~/" + str(Path(search_engine.__file__).parent.relative_to(Path.home()))
        if Path(search_engine.__file__).is_relative_to(Path.home())
        else str(Path(search_engine.__file__).parent),
        "commit": commit,
        "index_file": index.name,
        "steps": rows,
        "machine": util.machine(),
    }
    print(f"wrote {util.save(args.out, payload)}")


if __name__ == "__main__":
    main()
