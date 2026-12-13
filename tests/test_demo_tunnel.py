"""scripts/demo-tunnel.sh refuses a probe interval its loop could not sleep on."""

import json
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


# -- the script's own functions, run against a fake cloudflared, curl and git --
#
# The library tests above cannot see a change to how demo-tunnel.sh uses the
# library (accepting a URL without the health check, ignoring the publish gate,
# keeping a rejected URL). These run the script's start_tunnel, publish and
# republish_if_needed, cut out of the file, with fakes first on PATH.

FAKES = {
    # Prints the log the test chose; stays up like a live tunnel unless told to exit.
    "cloudflared": 'cat "$FAKE_LOG"; [[ "${FAKE_STAY:-0}" == 1 ]] && exec sleep 30; exit 1\n',
    # /health through the "tunnel": the API's JSON, an HTML page, or no answer.
    "curl": (
        'case "${FAKE_HEALTH:-fail}" in\n'
        '  ok) echo \'{"status": "ok"}\' ;;\n'
        "  html) echo '<!DOCTYPE html>' ;;\n"
        "  *) exit 6 ;;\n"
        "esac\n"
    ),
    # Records every call. By default prints one fixed id, so publish sees "already
    # published"; FAKE_GIT=fail-fetch fails the fetch, and FAKE_GIT=fail-push makes
    # the new tree differ from origin/main's and then fails the push.
    "git": (
        'echo "$*" >> "$FAKE_GIT_LOG"\n'
        'case "${FAKE_GIT:-same}:$1" in\n'
        "  fail-fetch:fetch) exit 1 ;;\n"
        "  fail-push:write-tree) echo newtree ;;\n"
        "  fail-push:push) exit 1 ;;\n"
        "  *) echo deadbeef ;;\n"
        "esac\n"
    ),
}


FUNNEL = "https://demo.example.ts.net:8443"


def script_functions(tmp_path: Path, body: str, env: dict) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, text in FAKES.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + text)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    cut = "\n".join(
        f'eval "$(sed -n \'/^{f}() {{/,/^}}/p\' "{SCRIPT}")"'
        for f in (
            "publish",
            "start_tunnel",
            "republish_if_needed",
            "event",
            "mark_down",
            "use_funnel",
        )
    )
    harness = f"""set -euo pipefail
source "{LIB}"
{cut}
sleep() {{ command sleep 0.02; }}
PORT=8000 LOGS="{tmp_path}/logs" PUBLISH="${{PUBLISH:-0}}" EVENTS="{tmp_path}/events.log"
SE_FRONT_FILE="{tmp_path}/front" FUNNEL_URL="${{FUNNEL_URL-{FUNNEL}}}"
{body}
"""
    return subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_GIT_LOG": str(tmp_path / "git.log"),
            **env,
        },
        capture_output=True,
        text=True,
        timeout=120,
    )


# start_tunnel with publish replaced by a recorder; reports rc, URL and api.json.
START = """publish() {{ echo "$1" >> published.txt; }}
rc=0; start_tunnel || rc=$?
kill "${{TUNNEL_PID:-}}" 2>/dev/null || true
echo "rc=$rc url=${{URL:-}}"
"""


def test_start_tunnel_gives_up_on_the_api_host_and_writes_nothing(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(FAILED_LOG)
    run = script_functions(tmp_path, START.format(), {"FAKE_LOG": str(log)})
    assert "rc=1 url=" in run.stdout, run.stderr
    assert not (tmp_path / "docs" / "api.json").exists()
    assert not (tmp_path / "published.txt").exists()


def test_start_tunnel_rejects_a_url_that_never_answers_health(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(GOOD_LOG)
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "html"}
    run = script_functions(tmp_path, START.format(), env)
    assert "rc=1 url=" in run.stdout and "rc=1 url=https" not in run.stdout, run.stderr
    assert run.stderr.count("never answered /health") == 12  # TUNNEL_TRIES default
    assert not (tmp_path / "docs" / "api.json").exists()
    assert not (tmp_path / "published.txt").exists()


def test_start_tunnel_writes_and_publishes_a_url_that_answers(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(FAILED_LOG + GOOD_LOG)
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "ok"}
    run = script_functions(tmp_path, START.format(), env)
    url = "https://iso-plc-yard-lesson.trycloudflare.com"
    assert f"rc=0 url={url}" in run.stdout, run.stderr
    assert json.loads((tmp_path / "docs" / "api.json").read_text()) == {"api": url}
    assert (tmp_path / "published.txt").read_text().count("\n") == 1


@pytest.mark.parametrize(
    ("api", "health", "pushed"),
    [
        ("https://iso-plc-yard-lesson.trycloudflare.com", "fail", False),
        ("https://iso-plc-yard-lesson.trycloudflare.com", "html", False),
        ("https://api.trycloudflare.com", "ok", False),
        ("https://iso-plc-yard-lesson.trycloudflare.com", "ok", True),
        ("", "fail", True),
    ],
)
def test_publish_reaches_git_only_through_the_gate(
    tmp_path: Path, api: str, health: str, pushed: bool
):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "api.json").write_text(json.dumps({"api": api}) + "\n")
    env = {"PUBLISH": "1", "FAKE_HEALTH": health, "PUBLISH_HEALTH_TRIES": "1"}
    run = script_functions(tmp_path, 'rc=0; publish test || rc=$?; echo "rc=$rc"', env)
    git_log = tmp_path / "git.log"
    assert ("rc=0" in run.stdout) == pushed, run.stderr
    assert git_log.exists() == pushed
    if pushed:
        assert git_log.read_text().startswith("fetch -q origin main")


def test_a_failed_publish_is_retried_on_the_next_healthy_probe(tmp_path: Path):
    body = """n=0
publish() { n=$((n + 1)); echo "publish $n" >> published.txt; [[ $n -ge 2 ]]; }
URL=https://iso-plc-yard-lesson.trycloudflare.com PUBLISHED_URL=""
republish_if_needed; echo "after 1: ${PUBLISHED_URL:-none}"
republish_if_needed; echo "after 2: ${PUBLISHED_URL:-none}"
republish_if_needed; echo "after 3: ${PUBLISHED_URL:-none}"
"""
    run = script_functions(tmp_path, body, {})
    url = "https://iso-plc-yard-lesson.trycloudflare.com"
    assert "after 1: none" in run.stdout, run.stderr
    assert f"after 2: {url}" in run.stdout and f"after 3: {url}" in run.stdout
    assert (tmp_path / "published.txt").read_text() == "publish 1\npublish 2\n"


def test_the_keep_alive_probe_republishes_and_start_tunnel_resets_what_was_published():
    loop = SCRIPT.read_text().split("# Keep the demo reachable", 1)[1]
    assert 'elif url_answers_health "$URL"; then\n    misses=0\n    republish_if_needed\n' in loop
    start = SCRIPT.read_text().split("start_tunnel() {", 1)[1].split("\n}\n", 1)[0]
    assert start.rstrip().endswith('PUBLISHED_URL=""\n  republish_if_needed')


@pytest.mark.parametrize(
    ("mode", "last_git_call"), [("fail-fetch", "fetch"), ("fail-push", "push")]
)
def test_a_publish_that_git_refuses_fails_and_is_not_recorded_as_published(
    tmp_path: Path, mode: str, last_git_call: str
):
    # The retry in republish_if_needed depends on publish failing here.
    url = "https://iso-plc-yard-lesson.trycloudflare.com"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "api.json").write_text(json.dumps({"api": url}) + "\n")
    body = f"""rc=0; publish test || rc=$?; echo "rc=$rc"
URL={url} PUBLISHED_URL=""
republish_if_needed; echo "published=${{PUBLISHED_URL:-none}}"
"""
    env = {"PUBLISH": "1", "FAKE_HEALTH": "ok", "PUBLISH_HEALTH_TRIES": "1", "FAKE_GIT": mode}
    run = script_functions(tmp_path, body, env)
    assert "rc=0" not in run.stdout and "rc=" in run.stdout, run.stderr
    assert "published=none" in run.stdout
    calls = (tmp_path / "git.log").read_text().splitlines()
    assert calls[-1].startswith(last_git_call)


# A rate-limited request, as far as this script reads it: the line carries
# "status 429" (synthetic; the script only greps for 'status [0-9]+').
RATE_LIMITED_LOG = (
    "2026-12-13T01:49:10Z INF Requesting new quick Tunnel on trycloudflare.com...\n"
    "2026-12-13T01:49:11Z ERR failed to request quick Tunnel: status 429\n"
)


def events(tmp_path: Path) -> list[str]:
    return [x.split(" ", 1)[1] for x in (tmp_path / "events.log").read_text().splitlines()]


def test_backoff_doubles_to_a_ten_minute_cap_and_every_429_is_logged(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(RATE_LIMITED_LOG)
    run = script_functions(tmp_path, START.format(), {"FAKE_LOG": str(log), "TUNNEL_TRIES": "9"})
    assert "rc=1 url=" in run.stdout, run.stderr
    waits = [30, 60, 120, 240, 480, 600, 600, 600]
    assert events(tmp_path) == [
        f"attempt {i}/9 failed (status 429); retrying in {w}s" for i, w in enumerate(waits, 1)
    ] + ["attempt 9/9 failed (status 429); giving up"]
    assert not (tmp_path / "docs" / "api.json").exists()


def test_the_cap_and_the_tries_can_be_set(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(FAILED_LOG)
    env = {"FAKE_LOG": str(log), "TUNNEL_TRIES": "4", "TUNNEL_BACKOFF_CAP_S": "45"}
    script_functions(tmp_path, START.format(), env)
    assert [e.rsplit(" ", 1)[-1] for e in events(tmp_path)] == ["30s", "45s", "45s", "up"]


def test_a_tunnel_that_comes_up_is_logged_with_its_url(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(GOOD_LOG)
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "ok"}
    run = script_functions(tmp_path, START.format(), env)
    assert "rc=0" in run.stdout, run.stderr
    assert events(tmp_path) == ["up: https://iso-plc-yard-lesson.trycloudflare.com"]


def test_mark_down_publishes_a_down_status_and_forgets_the_published_url(tmp_path: Path):
    body = """publish() { echo "$1" >> published.txt; }
PUBLISHED_URL=https://old.trycloudflare.com
mark_down "probes failed"; echo "published=${PUBLISHED_URL:-none}"
"""
    run = script_functions(tmp_path, body, {})
    assert "published=none" in run.stdout, run.stderr
    api = json.loads((tmp_path / "docs" / "api.json").read_text())
    assert api["api"] == "" and api["status"] == "down" and api["since"].endswith("Z")
    assert (tmp_path / "published.txt").read_text() == "demo temporarily down; reconnecting\n"
    assert events(tmp_path) == ["down: probes failed"]


def test_the_down_status_passes_the_publish_gate(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "api.json").write_text(
        json.dumps({"api": "", "status": "down", "since": "2026-12-13T01:48:39Z"}) + "\n"
    )
    run = script_functions(tmp_path, 'rc=0; publish test || rc=$?; echo "rc=$rc"', {"PUBLISH": "1"})
    assert "rc=0" in run.stdout, run.stderr
    assert (tmp_path / "git.log").read_text().startswith("fetch -q origin main")


def test_the_keep_alive_loop_marks_the_demo_down_before_each_new_tunnel():
    loop = SCRIPT.read_text().split("# Keep the demo reachable", 1)[1]
    exited, failed = loop.split("elif url_answers_health", 1)
    assert 'mark_down "cloudflared exited"' in exited
    assert failed.index("mark_down") < failed.index("start_tunnel || exit 1")
    assert 'mark_down "$URL failed $misses health probes"' in failed


def test_the_page_shows_the_down_status_as_its_offline_reason():
    page = (SCRIPT.parent.parent / "docs" / "index.html").read_text()
    assert 'j.status === "down"' in page
    assert "temporarily down and reconnecting" in page


# -- the fixed Tailscale Funnel URL first, the quick tunnel only as the fallback --

# use_funnel with publish replaced by a recorder, after a quick tunnel is up.
FUNNEL_AFTER_TUNNEL = """publish() {{ echo "$1" >> published.txt; }}
cloudflared & TUNNEL_PID=$!
old=$TUNNEL_PID; MODE=cloudflare
rc=0; use_funnel || rc=$?
alive=no; kill -0 "$old" 2>/dev/null && alive=yes
kill "$old" 2>/dev/null || true
echo "rc=$rc mode=$MODE url=${{URL:-}} tunnel_alive=$alive pid=${{TUNNEL_PID:-}}"
"""


def test_a_funnel_that_answers_replaces_the_quick_tunnel(tmp_path: Path):
    env = {"FAKE_LOG": "/dev/null", "FAKE_STAY": "1", "FAKE_HEALTH": "ok"}
    run = script_functions(tmp_path, FUNNEL_AFTER_TUNNEL.format(), env)
    # the whole line: the quick tunnel's pid is cleared, so stop() cannot signal a reused one
    line = f"rc=0 mode=funnel url={FUNNEL} tunnel_alive=no pid="
    assert line in run.stdout.splitlines(), (run.stdout, run.stderr)
    assert (tmp_path / "front").read_text() == "funnel\n"
    assert json.loads((tmp_path / "docs" / "api.json").read_text()) == {"api": FUNNEL}
    assert (tmp_path / "published.txt").read_text().startswith("point the Pages frontend")
    assert events(tmp_path) == [f"up: funnel {FUNNEL}"]


def test_a_funnel_that_does_not_answer_changes_nothing(tmp_path: Path):
    env = {"FAKE_LOG": "/dev/null", "FAKE_STAY": "1", "FAKE_HEALTH": "fail"}
    run = script_functions(tmp_path, FUNNEL_AFTER_TUNNEL.format(), env)
    assert "rc=1 mode=cloudflare url= tunnel_alive=yes" in run.stdout, run.stderr
    assert not (tmp_path / "front").exists()
    assert not (tmp_path / "docs" / "api.json").exists()
    assert not (tmp_path / "published.txt").exists()
    assert not (tmp_path / "events.log").exists()


def test_an_empty_funnel_url_means_quick_tunnels_only(tmp_path: Path):
    env = {"FAKE_LOG": "/dev/null", "FAKE_STAY": "1", "FAKE_HEALTH": "ok", "FUNNEL_URL": ""}
    run = script_functions(tmp_path, FUNNEL_AFTER_TUNNEL.format(), env)
    assert "rc=1 mode=cloudflare url= tunnel_alive=yes" in run.stdout, run.stderr
    assert not (tmp_path / "docs" / "api.json").exists()


def test_a_quick_tunnel_tells_the_api_cloudflare_is_the_live_front(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(GOOD_LOG)
    (tmp_path / "front").write_text("funnel\n")
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "ok"}
    run = script_functions(tmp_path, START.format() + 'echo "mode=$MODE"', env)
    assert "rc=0" in run.stdout and "mode=cloudflare" in run.stdout, run.stderr
    assert (tmp_path / "front").read_text() == "cloudflare\n"


def test_the_demo_starts_on_the_funnel_and_falls_back_to_a_quick_tunnel():
    text = SCRIPT.read_text()
    head, loop = text.split("# Keep the demo reachable", 1)
    assert "\nuse_funnel || start_tunnel || exit 1\n" in head
    assert "FUNNEL_URL=${DEMO_FUNNEL_URL-https://nanoserve.tail0904da.ts.net:8443}" in head
    assert 'export SE_FRONT_FILE="$LOGS/front"' in head
    assert head.index("export SE_FRONT_FILE") < head.index("uvicorn search_engine.serve:app")
    # on the fallback, the Funnel is tried first on every probe
    back = loop.index("[[ $MODE == cloudflare ]] && use_funnel")
    assert back < loop.index('mark_down "cloudflared exited"')
    # only a quick tunnel's process is checked or killed
    assert '[[ $MODE == cloudflare ]] && ! kill -0 "$TUNNEL_PID"' in loop
    failed = loop.split("elif url_answers_health", 1)[1]
    assert failed.index("if [[ $MODE == cloudflare ]]; then") < failed.index('kill "$TUNNEL_PID"')
    assert loop.rstrip().endswith("use_funnel || start_tunnel || exit 1\ndone")
