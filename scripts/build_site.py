"""Assemble the GitHub Pages site for the demo into ``_site/``.

    python3 scripts/build_site.py [--out _site]

Copies ``docs/`` and every committed ``results/*.json`` the page reads.
Per-question answer records (``answers``) are dropped from the answer-eval
files because the page shows only their summary numbers; every other field is
copied unchanged, so each number on the page is the committed value.
Standard library only, so the Pages workflow needs no Rust or uv setup.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DROP = {"answers"}


def build(out: Path, root: Path = ROOT) -> list[Path]:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(root / "docs", out)
    (out / "results").mkdir()
    written = []
    for src in sorted((root / "results").glob("*.json")):
        data = json.loads(src.read_text())
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if k not in DROP}
        dst = out / "results" / src.name
        dst.write_text(json.dumps(data, separators=(",", ":")))
        written.append(dst)
    return written


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "_site")
    args = p.parse_args()
    files = build(args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"wrote {args.out}: {len(files)} results files, {size:,} bytes")


if __name__ == "__main__":
    main()
