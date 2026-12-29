"""scripts/demo-tunnel.sh refuses a probe interval its loop could not sleep on."""

import json
import os
import signal
import socket
import subprocess
import time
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
    # FAKE_GOOD_AFTER=n: the first n calls fail that way, later ones print
    # FAKE_GOOD_LOG and stay up.
    "cloudflared": (
        'echo $$ >> "$FAKE_CF_PIDS"\n'
        'if [[ -n "${FAKE_GOOD_AFTER:-}" ]]; then\n'
        '  echo x >> "$FAKE_CF_CALLS"\n'
        '  if (($(wc -l < "$FAKE_CF_CALLS") > FAKE_GOOD_AFTER)); then\n'
        '    cat "$FAKE_GOOD_LOG"; exec sleep 30\n'
        "  fi\n"
        "fi\n"
        'cat "$FAKE_LOG"; [[ "${FAKE_STAY:-0}" == 1 ]] && exec sleep 30; exit 1\n'
    ),
    # /health through the "tunnel": the API's JSON, an HTML page, or no answer.
    # FAKE_FUNNEL_OK_AFTER=n: the Funnel's first n probes fail, later ones answer.
    "curl": (
        "h=${FAKE_HEALTH:-fail}\n"
        'if [[ "$*" == *demo.example.ts.net* && -n "${FAKE_FUNNEL_OK_AFTER:-}" ]]; then\n'
        '  echo x >> "$FAKE_FUNNEL_CALLS"\n'
        '  if (($(wc -l < "$FAKE_FUNNEL_CALLS") > FAKE_FUNNEL_OK_AFTER)); then\n'
        "    h=ok\n"
        "  else\n"
        "    h=fail\n"
        "  fi\n"
        "fi\n"
        'case "$h" in\n'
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
            "api_alive_or_stop",
            "funnel_back_within",
            "connect",
        )
    )
    harness = f"""set -euo pipefail
source "{LIB}"
{cut}
sleep() {{ command sleep 0.02; [[ "${{FAKE_SLEEP_FAILS:-0}}" != 1 ]]; }}
PORT=8000 LOGS="{tmp_path}/logs" PUBLISH="${{PUBLISH:-0}}" EVENTS="{tmp_path}/events.log"
SE_FRONT_FILE="{tmp_path}/front" FUNNEL_URL="${{FUNNEL_URL-{FUNNEL}}}" PROBE_S="${{PROBE_S:-60}}"
{body}
"""
    return subprocess.run(
        ["bash", "-c", harness],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_GIT_LOG": str(tmp_path / "git.log"),
            "FAKE_CF_CALLS": str(tmp_path / "cf_calls"),
            "FAKE_CF_PIDS": str(tmp_path / "cf_pids"),
            "FAKE_FUNNEL_CALLS": str(tmp_path / "funnel_calls"),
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
    run = script_functions(tmp_path, START.format(), {"FAKE_LOG": str(log), "TUNNEL_TRIES": "12"})
    assert "rc=1 url=" in run.stdout, run.stderr
    assert not (tmp_path / "docs" / "api.json").exists()
    assert not (tmp_path / "published.txt").exists()


def test_start_tunnel_rejects_a_url_that_never_answers_health(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(GOOD_LOG)
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "html", "TUNNEL_TRIES": "12"}
    run = script_functions(tmp_path, START.format(), env)
    assert "rc=1 url=" in run.stdout and "rc=1 url=https" not in run.stdout, run.stderr
    assert run.stderr.count("never answered /health\n") == 12  # one per attempt
    # logged as a URL that did not answer, not as "no URL" (12-29: the log said
    # "no URL" while cloudflared had printed one)
    assert (
        events(tmp_path)[0] == "attempt 1/12 failed (URL never answered /health); retrying in 30s"
    )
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
    assert failed.index("mark_down") < failed.index("\n  connect\n")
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
    assert "\nconnect\n" in head
    assert "connect() {\n  until use_funnel || start_tunnel; do\n" in head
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
    assert loop.rstrip().endswith("  connect\ndone")
    # no tunnel failure ends the script; only the API exiting does
    assert "start_tunnel || exit" not in text and "|| exit 1\ndone" not in text


# -- a tunnel that will not come up never stops the API (2026-12-29: twelve
# failed quick tunnels ended the script, and the API with it, for 1 h 52 min) --


def test_quick_tunnel_attempts_have_no_cap_by_default(tmp_path: Path):
    bad, good = tmp_path / "cf.log", tmp_path / "good.log"
    bad.write_text(RATE_LIMITED_LOG)
    good.write_text(GOOD_LOG)
    env = {
        "FAKE_LOG": str(bad),
        "FAKE_GOOD_LOG": str(good),
        "FAKE_GOOD_AFTER": "14",
        "FAKE_HEALTH": "ok",
        "FUNNEL_URL": "",
    }
    run = script_functions(tmp_path, START.format(), env)
    url = "https://iso-plc-yard-lesson.trycloudflare.com"
    assert f"rc=0 url={url}" in run.stdout, run.stderr
    waits = [30, 60, 120, 240, 480] + [600] * 9
    assert events(tmp_path) == [
        f"attempt {i} failed (status 429); retrying in {w}s" for i, w in enumerate(waits, 1)
    ] + [f"up: {url}"]


def test_a_funnel_that_comes_back_during_a_retry_wait_is_taken(tmp_path: Path):
    log = tmp_path / "cf.log"
    log.write_text(RATE_LIMITED_LOG)
    # probes: one in the 30 s wait, one in the 60 s wait, the first of two in
    # the 120 s wait answers (then use_funnel's own probe)
    env = {"FAKE_LOG": str(log), "FAKE_FUNNEL_OK_AFTER": "2"}
    run = script_functions(tmp_path, START.format() + 'echo "mode=$MODE"', env)
    assert f"rc=0 url={FUNNEL}" in run.stdout and "mode=funnel" in run.stdout, run.stderr
    assert events(tmp_path) == [
        "attempt 1 failed (status 429); retrying in 30s",
        "attempt 2 failed (status 429); retrying in 60s",
        "attempt 3 failed (status 429); retrying in 120s",
        f"up: funnel {FUNNEL}",
    ]
    assert json.loads((tmp_path / "docs" / "api.json").read_text()) == {"api": FUNNEL}
    assert (tmp_path / "front").read_text() == "funnel\n"


def test_a_wait_between_attempts_stops_the_demo_once_the_api_has_exited(tmp_path: Path):
    body = """sleep 0 & API_PID=$!; wait "$API_PID"
rc=0; funnel_back_within 120 || rc=$?
echo "not reached rc=$rc"
"""
    run = script_functions(tmp_path, body, {})
    assert run.returncode == 1 and "not reached" not in run.stdout, (run.stdout, run.stderr)
    assert "API exited; stopping" in run.stderr


def test_connect_stops_the_demo_once_the_api_has_exited(tmp_path: Path):
    # With TUNNEL_TRIES=1 a round has no wait between attempts, so connect's
    # own check is the only one that sees a dead API.
    log = tmp_path / "cf.log"
    log.write_text(FAILED_LOG)
    body = """sleep 0 & API_PID=$!; wait "$API_PID"
connect
echo "not reached"
"""
    run = script_functions(tmp_path, body, {"FAKE_LOG": str(log), "TUNNEL_TRIES": "1"})
    assert run.returncode == 1 and "not reached" not in run.stdout, (run.stdout, run.stderr)
    assert "API exited; stopping" in run.stderr
    assert events(tmp_path)[-1] == "no public URL; the API stays up; trying again in 60s"


def test_a_retry_wait_probes_the_funnel_every_probe_interval(tmp_path: Path):
    body = 'rc=0; funnel_back_within 600 || rc=$?; echo "rc=$rc"'
    run = script_functions(tmp_path, body, {"FAKE_FUNNEL_OK_AFTER": "1000", "PROBE_S": "60"})
    assert "rc=1" in run.stdout, run.stderr
    assert len((tmp_path / "funnel_calls").read_text().splitlines()) == 10


def test_a_failing_sleep_does_not_end_a_retry_wait(tmp_path: Path):
    # Called where `set -e` applies, so an unguarded sleep that fails would end it.
    body = 'funnel_back_within 120\necho "back"'
    env = {"FAKE_SLEEP_FAILS": "1", "FAKE_FUNNEL_OK_AFTER": "0"}
    run = script_functions(tmp_path, body, env)
    assert "back" in run.stdout, (run.returncode, run.stderr)


def test_a_failing_sleep_does_not_end_connect(tmp_path: Path):
    # use_funnel's three probes fail, the one capped attempt fails, connect
    # sleeps (and the sleep fails), then the Funnel's fourth probe answers.
    log = tmp_path / "cf.log"
    log.write_text(FAILED_LOG)
    env = {
        "FAKE_LOG": str(log),
        "TUNNEL_TRIES": "1",
        "FAKE_SLEEP_FAILS": "1",
        "FAKE_FUNNEL_OK_AFTER": "3",
    }
    run = script_functions(tmp_path, 'connect\necho "mode=$MODE"', env)
    assert "mode=funnel" in run.stdout, (run.returncode, run.stderr)
    assert events(tmp_path)[-1] == f"up: funnel {FUNNEL}"


def test_each_failed_attempt_stops_its_cloudflared(tmp_path: Path):
    # A cloudflared that prints a URL (which never answers) and stays up: with no
    # cap on attempts, one left running per attempt would pile up.
    log = tmp_path / "cf.log"
    log.write_text(GOOD_LOG)
    env = {"FAKE_LOG": str(log), "FAKE_STAY": "1", "FAKE_HEALTH": "html", "TUNNEL_TRIES": "3"}
    run = script_functions(tmp_path, START.format(), env)
    pids = [int(x) for x in (tmp_path / "cf_pids").read_text().split()]
    assert "rc=1" in run.stdout and len(pids) == 3, (run.stdout, run.stderr)
    time.sleep(0.5)
    alive = []
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        alive.append(pid)
        os.kill(pid, signal.SIGKILL)  # this test's own fake; don't leave it running
    assert alive == []


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# A stand-in for the API (and, on a second port, for the Funnel): /health answers.
FAKE_API = """import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status": "ok"}'
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def health(port: int) -> bool:
    try:
        out = subprocess.run(
            ["curl", "-fsS", "-m", "2", f"http://127.0.0.1:{port}/health"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return False
    return out.returncode == 0 and '"ok"' in out.stdout


def wait_for(cond, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.2)
    return cond()


@pytest.mark.parametrize("tries", ["", "2"])
def test_the_whole_script_keeps_the_api_up_while_no_tunnel_comes_up(tmp_path: Path, tries: str):
    # The real script, from a copy (it writes docs/api.json next to itself), with
    # a fake `uv` whose uvicorn is a tiny /health server, a cloudflared that is
    # always rate-limited, and a "Funnel" on a local port that answers only once
    # the test starts a server there. Real curl and sleep.
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "docs").mkdir()
    for f in (SCRIPT, LIB):
        (repo / "scripts" / f.name).write_text(f.read_text())
    data = tmp_path / "demo"
    data.mkdir()
    (data / "bm25.idx").write_text("")
    fake_api = tmp_path / "fake_api.py"
    fake_api.write_text(FAKE_API)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fakes = {
        # `uv run --no-sync python -m ...` does nothing; `... uvicorn ... --port P` serves.
        "uv": f'[[ "$3" == uvicorn ]] || exit 0\nexec python3 "{fake_api}" "${{@: -1}}"\n',
        "cloudflared": 'echo "ERR failed to request quick Tunnel: status 429"; exit 1\n',
    }
    for name, text in fakes.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + text)
        (bin_dir / name).chmod(0o755)
    api_port, funnel_port = free_port(), free_port()
    events_log = tmp_path / "events.log"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "DEMO_FUNNEL_URL": f"http://127.0.0.1:{funnel_port}",
        "TUNNEL_EVENT_LOG": str(events_log),
        "TUNNEL_TRIES": tries,
        "TUNNEL_BACKOFF_CAP_S": "1",
        "PROBE_S": "1",
        "HEALTH_WAIT_S": "0",
        "SE_CRAWL_INTERVAL": "0",
    }
    out = (tmp_path / "script.out").open("w")
    proc = subprocess.Popen(
        [
            "bash",
            str(repo / "scripts" / "demo-tunnel.sh"),
            "--dir",
            str(data),
            "--port",
            str(api_port),
        ],
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    funnel = None

    def failed() -> int:
        text = events_log.read_text() if events_log.exists() else ""
        return text.count(" failed (status 429)")

    try:
        assert wait_for(lambda: failed() >= 5, 60), (tmp_path / "script.out").read_text()
        log = events_log.read_text()
        assert ("giving up" in log) == bool(tries)
        if tries:
            assert "no public URL; the API stays up; trying again in 1s" in log
        assert proc.poll() is None, (tmp_path / "script.out").read_text()
        assert health(api_port)
        # the Funnel comes back: the script takes it
        funnel = subprocess.Popen(["python3", str(tmp_path / "fake_api.py"), str(funnel_port)])
        funnel_url = f"http://127.0.0.1:{funnel_port}"
        assert wait_for(lambda: f"up: funnel {funnel_url}" in events_log.read_text(), 30), (
            events_log.read_text()
        )
        assert json.loads((repo / "docs" / "api.json").read_text()) == {"api": funnel_url}
        assert proc.poll() is None and health(api_port)
        # Ctrl-C (TERM here) still ends it, and takes the API with it
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        assert wait_for(lambda: not health(api_port), 10)
        assert json.loads((repo / "docs" / "api.json").read_text()) == {"api": ""}
    finally:
        # Reap whatever is left: the fake Funnel, then the script's process group
        # (the script and its API): TERM, 1 s, KILL. Reap the script between the
        # two, since macOS refuses killpg (EPERM) on a group of zombies.
        if funnel is not None:
            funnel.terminate()
            funnel.wait(timeout=10)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(1)
            proc.poll()
        proc.wait(timeout=10)
        out.close()
