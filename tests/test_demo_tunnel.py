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


# -- scripts/tunnel-lib.sh: which URL counts as the tunnel, and what may be published --

LIB = SCRIPT.parent / "tunnel-lib.sh"

# What cloudflared logs when a quick tunnel cannot be created (2026-12-12): the
# only trycloudflare.com URL in it is the API endpoint, not a tunnel.
FAILED_LOG = (
    "2026-12-12T17:12:31Z INF Requesting new quick Tunnel on trycloudflare.com...\n"
    "2026-12-12T17:12:31Z ERR failed to request quick Tunnel: "
    'Post "https://api.trycloudflare.com/tunnel": '
    "dial tcp: lookup api.trycloudflare.com: no such host\n"
)
GOOD_LOG = (
    "2026-12-12T17:47:50Z INF Requesting new quick Tunnel on trycloudflare.com...\n"
    "2026-12-12T17:47:51Z INF |  https://iso-plc-yard-lesson.trycloudflare.com  |\n"
    "2026-12-12T17:47:52Z INF Registered tunnel connection connIndex=0 location=iad09\n"
)


def lib(command: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{LIB}"; {command}'],
        env={**os.environ, "HEALTH_WAIT_S": "0", **(env or {})},
        capture_output=True,
        text=True,
    )


def test_the_api_host_in_a_failed_request_is_not_taken_for_the_tunnel(tmp_path: Path):
    log = tmp_path / "tunnel.log"
    log.write_text(FAILED_LOG)
    run = lib(f'tunnel_url_from_log "{log}"')
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""


def test_the_tunnel_url_is_found_even_after_a_line_naming_the_api_host(tmp_path: Path):
    log = tmp_path / "tunnel.log"
    log.write_text(FAILED_LOG + GOOD_LOG)
    run = lib(f'tunnel_url_from_log "{log}"')
    assert run.stdout.strip() == "https://iso-plc-yard-lesson.trycloudflare.com"


@pytest.fixture
def server():
    """A local server whose /health answers like the API, like an HTML error page, or not at all."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/ok/health":
                body, kind = b'{"status":"ok","modes":["bm25"]}', "application/json"
            elif self.path == "/html/health":
                body, kind = b"<!DOCTYPE html><title>error</title>", "text/html"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_health_counts_only_the_apis_own_answer(server: str):
    assert lib(f'url_answers_health "{server}/ok"').returncode == 0
    assert lib(f'url_answers_health "{server}/html" 2').returncode == 1
    assert lib(f'url_answers_health "{server}/missing" 2').returncode == 1
    assert lib('url_answers_health "http://127.0.0.1:9" 2').returncode == 1


@pytest.mark.parametrize(
    ("api", "allowed", "why"),
    [
        ("", True, ""),
        ("http://127.0.0.1:9", False, "not https"),
        ("https://api.trycloudflare.com", False, "API host"),
        ("https://no-such-tunnel.invalid", False, "does not answer /health"),
    ],
)
def test_only_the_offline_notice_or_a_tunnel_that_answers_may_be_published(
    tmp_path: Path, api: str, allowed: bool, why: str
):
    f = tmp_path / "api.json"
    f.write_text(f'{{"api": "{api}"}}\n')
    run = lib(f'api_json_publishable "{f}"', {"PUBLISH_HEALTH_TRIES": "1"})
    assert (run.returncode == 0) == allowed, run.stderr
    assert why in run.stderr


def test_the_script_uses_the_helpers_rather_than_its_own_url_grep():
    text = SCRIPT.read_text()
    assert "source scripts/tunnel-lib.sh" in text
    assert "tunnel_url_from_log" in text and "url_answers_health" in text
    assert "api_json_publishable docs/api.json" in text
    assert 'elif url_answers_health "$URL"; then' in text  # the keep-alive probe too
    assert "grep -Eo 'https://[a-z0-9-]+" not in text
