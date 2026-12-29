#!/usr/bin/env bash
# Serve the demo from this Mac at a fixed Tailscale Funnel URL, with a free
# Cloudflare quick tunnel as the fallback.
#
#   scripts/demo-tunnel.sh [--dir data/demo] [--port 8000] [--publish]
#
# The Funnel (https://nanoserve.tail0904da.ts.net:8443, DEMO_FUNNEL_URL; empty
# for quick tunnels only) is set up once outside this script and survives
# restarts: `tailscale funnel --bg --https=8443 http://127.0.0.1:8000`; off
# with `tailscale funnel --https=8443 off`. This script only uses it: when its
# /health answers, its URL is published; when it stops answering, the demo is
# marked down and a quick tunnel is opened instead, and the Funnel URL is
# taken back as soon as it answers again.
#
# Starts the API on localhost over the artefacts from
# `python -m search_engine.bench.build_demo` (plus the dense index if
# dense.hnsw and dense_ids.npy or dense_ids.json exist in the same directory),
# opens a quick tunnel (no Cloudflare account; the hostname is random and changes on every
# start), and writes the tunnel URL into docs/api.json so the GitHub Pages
# frontend finds it. With --publish it pushes a commit that changes only
# docs/api.json, made on top of origin/main without touching the checkout.
# If cloudflared exits or its URL stops answering, docs/api.json is first
# published as {"api": "", "status": "down", "since": ...}, so the page says the
# demo is temporarily down instead of waiting on a dead URL; then a new tunnel
# is opened and its URL published. On Ctrl-C docs/api.json is reset to empty
# (and published), so the page says the live demo is offline. Every tunnel
# event (down, each failed attempt with cloudflared's HTTP status, up) is
# appended to $DIR/tunnel-events.log (TUNNEL_EVENT_LOG), so it is visible how
# often the quick-tunnel rate limit (429) bites. A tunnel that will not come
# up never stops the API: quick-tunnel attempts go on every 10 minutes with no
# cap (TUNNEL_TRIES sets one), and the Funnel is probed during every wait, so
# whichever front answers first puts the demo back. Only the API exiting ends
# the script. Nothing here costs money.
set -euo pipefail

DIR=data/demo
PORT=8000
PUBLISH=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) DIR="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --publish) PUBLISH=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Seconds between health probes of the public URL. Checked here, before
# anything starts: the loop below goes on when its sleep fails (so a killed
# sleep does not end the demo), and a sleep that refuses its argument would
# turn that loop into a busy one.
PROBE_S=${PROBE_S:-60}
[[ "$PROBE_S" =~ ^[1-9][0-9]*$ ]] || { echo "PROBE_S must be a whole number of seconds, 1 or more; got '$PROBE_S'" >&2; exit 2; }

cd "$(dirname "$0")/.."
# tunnel_url_from_log, url_answers_health, api_json_publishable
source scripts/tunnel-lib.sh
command -v cloudflared >/dev/null || { echo "install cloudflared: brew install cloudflared" >&2; exit 1; }
[[ -f "$DIR/bm25.idx" ]] || { echo "no $DIR/bm25.idx; run: uv run python -m search_engine.bench.build_demo --out $DIR" >&2; exit 1; }

# Version-2 index files are memory-mapped instead of read into the heap;
# rewrite an older build's file once (keeps bm25.idx.v1; a no-op afterwards).
uv run --no-sync python -m search_engine.upgrade_index "$DIR/bm25.idx"

# The prebuilt index is the read-only base of a live index; the crawler adds
# new arXiv CS papers on top every SE_CRAWL_INTERVAL seconds (0 turns it off).
export SE_LIVE_INDEX="$DIR/live" SE_LIVE_BASE="$DIR/bm25.idx"
CRAWL="${SE_CRAWL_INTERVAL:-300}"
if [[ "$CRAWL" != 0 ]]; then export SE_CRAWL_INTERVAL="$CRAWL"; else unset SE_CRAWL_INTERVAL; fi
export SE_DOCS="$DIR/docs.jsonl"
[[ -f "$DIR/speller.bin" ]] && export SE_SPELLER="$DIR/speller.bin"
[[ -f "$DIR/autocomplete.bin" ]] && export SE_AUTOCOMPLETE="$DIR/autocomplete.bin"
IDS="$DIR/dense_ids.npy" # memory-mapped; the JSON list is the older form
[[ -f "$IDS" ]] || IDS="$DIR/dense_ids.json"
if [[ -f "$DIR/dense.hnsw" && -f "$IDS" ]]; then
  export SE_DENSE_INDEX="$DIR/dense.hnsw" SE_DENSE_IDS="$IDS"
  # One short query at a time: the CPU is enough, and the GPU is shared with
  # other work on this machine.
  export SE_DENSE_DEVICE="${SE_DENSE_DEVICE:-cpu}"
  export SE_INTERLEAVE="${SE_INTERLEAVE:-bm25,hybrid}"
fi
export SE_CLICK_LOG="${SE_CLICK_LOG:-$DIR/clicks.jsonl}"
# Internet-facing: read-only search endpoints, limits, no /answer (see serve.py).
export SE_PUBLIC=1

FUNNEL_URL=${DEMO_FUNNEL_URL-https://nanoserve.tail0904da.ts.net:8443}
# An explicit template: BSD mktemp -t takes a prefix, GNU mktemp -t wants X's.
LOGS=$(mktemp -d "${TMPDIR:-/tmp}/demo-tunnel.XXXXXX")
EVENTS="${TUNNEL_EVENT_LOG:-$DIR/tunnel-events.log}"
# Which front is live, for the API's rate limit: each front passes on whatever
# headers a client sends, so the API trusts only the live front's own client
# address header (serve.PublicLimits.client).
export SE_FRONT_FILE="$LOGS/front"

stop() {
  kill "${API_PID:-}" "${TUNNEL_PID:-}" 2>/dev/null || true
  printf '{"api": ""}\n' >docs/api.json
  publish "demo tunnel stopped; the page shows the offline notice" || true
}
trap stop EXIT
trap 'exit 130' INT TERM

uv run --no-sync uvicorn search_engine.serve:app --host 127.0.0.1 --port "$PORT" >"$LOGS/api.log" 2>&1 &
API_PID=$!
# The server builds its engine before it binds the port (a live index is
# checked and locked at start), so a cold start can take minutes; wait while
# the process is alive, up to 15 minutes, and stop if it never answers.
for _ in $(seq 1 900); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$API_PID" 2>/dev/null || { cat "$LOGS/api.log" >&2; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "API did not answer /health in 15 minutes" >&2; tail -20 "$LOGS/api.log" >&2; exit 1; }
echo "API up: $(curl -s "http://127.0.0.1:$PORT/health")"

# Push a commit that changes only docs/api.json, on top of origin/main, without
# touching the checkout or its branch (whatever else is committed locally stays
# local until it has been through CI). Data only, so no pre-push check set.
publish() {
  [[ $PUBLISH == 1 ]] || return 0
  # Empty (the offline notice), or an https tunnel URL that answers /health now.
  api_json_publishable docs/api.json || { echo "not publishing docs/api.json" >&2; return 1; }
  timeout 60 git fetch -q origin main || { echo "fetch failed; not published" >&2; return 1; }
  local idx blob tree commit
  idx=$(mktemp "${TMPDIR:-/tmp}/api-index.XXXXXX")
  blob=$(git hash-object -w docs/api.json)
  GIT_INDEX_FILE=$idx git read-tree origin/main
  GIT_INDEX_FILE=$idx git update-index --cacheinfo "100644,$blob,docs/api.json"
  tree=$(GIT_INDEX_FILE=$idx git write-tree)
  rm -f "$idx"
  if [[ $tree == "$(git rev-parse 'origin/main^{tree}')" ]]; then echo "docs/api.json already published"; return 0; fi
  commit=$(git commit-tree "$tree" -p origin/main -m "chore(demo): $1")
  timeout 120 git push --no-verify -q origin "$commit:refs/heads/main" && echo "published docs/api.json ($commit)"
}

# One line per tunnel event, with a UTC time, in a log that outlives this run.
event() {
  echo "$(date -u +%FT%TZ) $*" >>"$EVENTS"
}

# Tell the page the demo is down until a new tunnel answers: an empty api with
# status "down" (the page shows its offline notice with that reason).
mark_down() {
  printf '{"api": "", "status": "down", "since": "%s"}\n' "$(date -u +%FT%TZ)" >docs/api.json
  event "down: $1"
  PUBLISHED_URL=""
  publish "demo temporarily down; reconnecting" || true
}

# Stop the demo if the API process has exited; the one reason this script ends
# on its own. (No API_PID yet: nothing to check.)
api_alive_or_stop() {
  [[ -z "${API_PID:-}" ]] || kill -0 "$API_PID" 2>/dev/null || { echo "API exited; stopping" >&2; exit 1; }
}

# Wait $1 seconds, probing the Funnel every PROBE_S seconds; succeed as soon as
# its /health answers, so a wait between quick-tunnel attempts never keeps the
# demo off a Funnel that is back.
funnel_back_within() {
  local left=$1 step
  while ((left > 0)); do
    step=$((left < PROBE_S ? left : PROBE_S))
    sleep "$step" || true
    left=$((left - step))
    api_alive_or_stop
    [[ -n "$FUNNEL_URL" ]] && url_answers_health "$FUNNEL_URL" && return 0
  done
  return 1
}

# Quick tunnels are rate-limited (HTTP 429 from trycloudflare.com when many
# are requested). Retry with a doubling wait from 30 s, capped at
# TUNNEL_BACKOFF_CAP_S (10 minutes), with no cap on attempts unless
# TUNNEL_TRIES sets one; during each wait the Funnel is probed, and taken as
# soon as it answers (use_funnel). Fails only when TUNNEL_TRIES runs out.
start_tunnel() {
  URL=""
  MODE=cloudflare
  echo cloudflare >"$SE_FRONT_FILE"
  local try status of=""
  local tries=${TUNNEL_TRIES:-0} cap=${TUNNEL_BACKOFF_CAP_S:-600}
  local wait_s=$((cap < 30 ? cap : 30))
  ((tries > 0)) && of="/$tries"
  for ((try = 1; tries == 0 || try <= tries; try++)); do
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$LOGS/tunnel.log" 2>&1 &
    TUNNEL_PID=$!
    for _ in $(seq 1 60); do
      URL=$(tunnel_url_from_log "$LOGS/tunnel.log")
      [[ -n "$URL" ]] && break
      kill -0 "$TUNNEL_PID" 2>/dev/null || break
      sleep 1
    done
    # A URL counts only once /health answers through it (up to about 90 s while
    # the new hostname starts to resolve).
    if [[ -n "$URL" ]] && url_answers_health "$URL" 30; then break; fi
    status=$(grep -Eo 'status [0-9]+' "$LOGS/tunnel.log" | tail -1 || true)
    # A URL that never answered is not "no URL": say which it was.
    [[ -n "$URL" ]] && { echo "tunnel $URL never answered /health" >&2; status="URL never answered /health"; }
    status=${status:-no URL}
    URL=""
    kill "$TUNNEL_PID" 2>/dev/null || true
    if ((try == tries)); then
      event "attempt $try$of failed ($status); giving up"
      break
    fi
    event "attempt $try$of failed ($status); retrying in ${wait_s}s"
    echo "tunnel not up ($status); retrying in ${wait_s}s" >&2
    if funnel_back_within "$wait_s" && use_funnel; then return 0; fi
    wait_s=$((wait_s * 2 > cap ? cap : wait_s * 2))
  done
  [[ -n "$URL" ]] || { echo "tunnel did not come up:" >&2; cat "$LOGS/tunnel.log" >&2; return 1; }
  event "up: $URL"
  printf '{"api": "%s"}\n' "$URL" >docs/api.json
  echo "tunnel: $URL ($(date -u +%FT%TZ))"
  echo "page:   https://saviturswarup.com/search-engine/?api=$URL"
  PUBLISHED_URL=""
  republish_if_needed
}

# Use the fixed Funnel URL if its /health answers: stop any quick tunnel, tell
# the API the Funnel is the live front, write and publish the URL. Fails, and
# changes nothing, when the Funnel is off or does not answer.
use_funnel() {
  [[ -n "$FUNNEL_URL" ]] || return 1
  url_answers_health "$FUNNEL_URL" 3 || return 1
  echo funnel >"$SE_FRONT_FILE"
  if [[ -n "${TUNNEL_PID:-}" ]]; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
  fi
  MODE=funnel
  URL=$FUNNEL_URL
  event "up: funnel $URL"
  printf '{"api": "%s"}\n' "$URL" >docs/api.json
  echo "funnel: $URL ($(date -u +%FT%TZ))"
  PUBLISHED_URL=""
  republish_if_needed
}

# Publish $URL unless it is already what was last published. Called after a new
# tunnel and on every healthy probe: a publish that failed (git unreachable, or
# /health briefly missing at that moment) is retried while the tunnel stays up,
# so the page does not keep pointing at a dead tunnel until this one dies too.
republish_if_needed() {
  [[ "${PUBLISHED_URL:-}" == "$URL" ]] && return 0
  if publish "point the Pages frontend at the current tunnel"; then PUBLISHED_URL=$URL; fi
  return 0
}

# Put the demo on a public URL: the Funnel if it answers, else a quick tunnel.
# Never gives up while the API runs: if TUNNEL_TRIES caps the quick-tunnel
# attempts and they all fail, wait one probe interval and start over.
connect() {
  until use_funnel || start_tunnel; do
    event "no public URL; the API stays up; trying again in ${PROBE_S}s"
    sleep "$PROBE_S" || true
    api_alive_or_stop
  done
}

connect
echo "logs in $LOGS; Ctrl-C to stop"
# Keep the demo reachable: a new tunnel (new URL, republished) whenever
# cloudflared exits, or its public hostname stops answering, while the API is
# still up. A quick tunnel can lose its hostname with cloudflared still
# running, so the public /health is probed, not just the process.
MAX_MISSES=${MAX_MISSES:-3}
misses=0
while true; do
  # A sleep that is killed from outside (a stray pkill once matched it) must
  # not end the demo: under `set -e` its exit status would. Probe early instead.
  sleep "$PROBE_S" || true
  api_alive_or_stop
  # On the fallback, go back to the Funnel as soon as it answers.
  if [[ $MODE == cloudflare ]] && use_funnel; then
    misses=0
    continue
  fi
  if [[ $MODE == cloudflare ]] && ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "tunnel exited ($(date -u +%FT%TZ)); opening a new one" >&2
    mark_down "cloudflared exited"
  elif url_answers_health "$URL"; then
    misses=0
    republish_if_needed
    continue
  else
    misses=$((misses + 1))
    ((misses < MAX_MISSES)) && continue
    echo "$URL failed $misses health probes ($(date -u +%FT%TZ)); opening a new tunnel" >&2
    if [[ $MODE == cloudflare ]]; then
      kill "$TUNNEL_PID" 2>/dev/null || true
      wait "$TUNNEL_PID" 2>/dev/null || true
    fi
    mark_down "$URL failed $misses health probes"
  fi
  misses=0
  connect
done
