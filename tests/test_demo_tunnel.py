"""scripts/demo-tunnel.sh refuses a probe interval its loop could not sleep on."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo-tunnel.sh"


@pytest.mark.parametrize("value", ["abc", "0", "1.5", "-3", "60s"])
def test_a_probe_interval_that_is_not_a_whole_number_stops_before_anything_starts(
    tmp_path: Path, value: str
):
    # An empty --dir: were the check missing, the script would stop at the
    # missing index (exit 1) or at a missing cloudflared, never start a server.
    env = {**os.environ, "PROBE_S": value}
    run = subprocess.run(
        ["bash", str(SCRIPT), "--dir", str(tmp_path)], env=env, capture_output=True, text=True
    )
    assert run.returncode == 2, run.stderr
    assert f"got '{value}'" in run.stderr and "PROBE_S" in run.stderr
    assert run.stdout == ""
