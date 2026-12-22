"""Per-slot table of every shard-hosts run attempt whose tunnel records were kept.

A rerun replaces a run's artifacts with the new attempt's, so an attempt's
election can only be checked from copies taken before the next rerun. This
reads those copies (one folder ``<run>-a<attempt>`` per attempt, holding the
``result-slot*`` artifacts with ``tunnel_slot<k>.json``) and the attempt's
head, start and conclusion from the GitHub API, and writes
``results/shard_hosts_runs.json``. Runner addresses are left out.

    uv run python scripts/shard_hosts_runs.py ARCHIVE_DIR [--out FILE]

``tests/test_shard_hosts.py`` replays every recorded election through
``tunnel.assign``.
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
from pathlib import Path

REPO = "Savi-Swar/search-engine"


def attempt_meta(run: int, attempt: int) -> dict:
    out = subprocess.run(
        ["gh", "api", f"repos/{REPO}/actions/runs/{run}/attempts/{attempt}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    d = json.loads(out)
    return {
        "branch": d["head_branch"],
        "head_sha": d["head_sha"],
        "run_started_at": d["run_started_at"],
        "conclusion": d["conclusion"],
        "updated_at": d["updated_at"],
    }


def table(records: list[dict]) -> dict:
    """One attempt's election from its slots' tunnel records."""
    full = sorted((r for r in records if r.get("slots")), key=lambda r: r["slot"])
    ref = full[0]
    roles = {int(k): v for k, v in (ref.get("roles") or {}).items()}
    slots = []
    for k, c in sorted(ref["slots"].items(), key=lambda kv: int(kv[0])):
        f = c.get("facts") or {}
        slots.append(
            {
                "slot": int(k),
                "cloud": f.get("cloud"),
                "region": f.get("region"),
                "cpu_model": f.get("cpu_model"),
                "cpus": f.get("cpus"),
                "single_mapping": bool(c.get("public_ip") and c.get("mapped_port")),
                "role": roles.get(int(k), "spare") if roles else "spare",
            }
        )
    usable = collections.Counter(
        (s["region"] or "").lower() for s in slots if s["single_mapping"] and s["region"]
    )
    return {
        "records_kept": len(records),
        "in_time": ref.get("in_time"),
        "elected_region": ref.get("region"),
        "aborted": ref.get("aborted"),
        "errors": sorted({str(r["error"]) for r in records if r.get("error")}),
        "usable_by_region": dict(sorted(usable.items(), key=lambda kv: (-kv[1], kv[0]))),
        "slots": slots,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/shard_hosts_runs.json"))
    a = p.parse_args()
    attempts = []
    for d in sorted(a.archive.iterdir()):
        if not d.is_dir() or "-a" not in d.name:
            continue
        run, attempt = (int(x) for x in d.name.split("-a"))
        recs = [json.loads(f.read_text()) for f in sorted(d.rglob("tunnel_slot*.json"))]
        if not recs:
            continue
        attempts.append(
            {"run": run, "attempt": attempt, **attempt_meta(run, attempt), **table(recs)}
        )
    attempts.sort(key=lambda x: x["run_started_at"])
    a.out.write_text(
        json.dumps(
            {
                "about": (
                    "Every shard-hosts attempt whose slots' tunnel records were kept, "
                    "slot by slot, from copies taken before the next rerun replaced the "
                    "run's artifacts. single_mapping: one public mapping from both STUN "
                    "servers, the condition a hole punch needs. Region null: the record "
                    "predates runner_facts."
                ),
                "attempts": attempts,
            },
            indent=1,
        )
        + "\n"
    )
    print(a.out, len(attempts), "attempts")


if __name__ == "__main__":
    main()
