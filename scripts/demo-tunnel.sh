#!/usr/bin/env bash
# Serve the demo from this Mac through a free Cloudflare quick tunnel.
#
#   scripts/demo-tunnel.sh [--dir data/demo] [--port 8000] [--publish]
#
# Starts the API on localhost over the artefacts from
# `python -m search_engine.bench.build_demo` (plus the dense index if
# dense.hnsw / dense_ids.json exist in the same directory), opens a quick
# tunnel (no Cloudflare account; the hostname is random and changes on every
# start), and writes the tunnel URL into docs/api.json so the GitHub Pages
# frontend finds it. With --publish it commits and pushes docs/api.json alone.
# Ctrl-C stops the tunnel and the API. Nothing here costs money.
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

cd "$(dirname "$0")/.."
command -v cloudflared >/dev/null || { echo "install cloudflared: brew install cloudflared" >&2; exit 1; }
[[ -f "$DIR/bm25.idx" ]] || { echo "no $DIR/bm25.idx; run: uv run python -m search_engine.bench.build_demo --out $DIR" >&2; exit 1; }

# The prebuilt index is the read-only base of a live index; the crawler adds
# new arXiv CS papers on top every SE_CRAWL_INTERVAL seconds (0 turns it off).
export SE_LIVE_INDEX="$DIR/live" SE_LIVE_BASE="$DIR/bm25.idx"
CRAWL="${SE_CRAWL_INTERVAL:-300}"
if [[ "$CRAWL" != 0 ]]; then export SE_CRAWL_INTERVAL="$CRAWL"; else unset SE_CRAWL_INTERVAL; fi
export SE_DOCS="$DIR/docs.jsonl"
[[ -f "$DIR/speller.bin" ]] && export SE_SPELLER="$DIR/speller.bin"
[[ -f "$DIR/autocomplete.bin" ]] && export SE_AUTOCOMPLETE="$DIR/autocomplete.bin"
if [[ -f "$DIR/dense.hnsw" && -f "$DIR/dense_ids.json" ]]; then
  export SE_DENSE_INDEX="$DIR/dense.hnsw" SE_DENSE_IDS="$DIR/dense_ids.json"
  export SE_INTERLEAVE="${SE_INTERLEAVE:-bm25,hybrid}"
fi
export SE_CLICK_LOG="${SE_CLICK_LOG:-$DIR/clicks.jsonl}"
# Internet-facing: read-only search endpoints, limits, no /answer (see serve.py).
export SE_PUBLIC=1

LOGS=$(mktemp -d -t demo-tunnel)
cleanup() { kill "${API_PID:-}" "${TUNNEL_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

uv run --no-sync uvicorn search_engine.serve:app --host 127.0.0.1 --port "$PORT" >"$LOGS/api.log" 2>&1 &
API_PID=$!
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$API_PID" 2>/dev/null || { cat "$LOGS/api.log" >&2; exit 1; }
  sleep 1
done
echo "API up: $(curl -s "http://127.0.0.1:$PORT/health")"

# Quick tunnels are rate-limited (HTTP 429 from trycloudflare.com when many
# are requested); retry with backoff: 30 s, 1, 2, 4 and 8 minutes.
URL=""
for wait_s in 30 60 120 240 480 0; do
  cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$LOGS/tunnel.log" 2>&1 &
  TUNNEL_PID=$!
  for _ in $(seq 1 60); do
    URL=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOGS/tunnel.log" | head -1 || true)
    [[ -n "$URL" ]] && break 2
    kill -0 "$TUNNEL_PID" 2>/dev/null || break
    sleep 1
  done
  kill "$TUNNEL_PID" 2>/dev/null || true
  echo "tunnel not up ($(grep -Eo 'status [0-9]+' "$LOGS/tunnel.log" | tail -1 || echo no URL)); retrying in ${wait_s}s" >&2
  ((wait_s > 0)) && sleep "$wait_s"
done
[[ -n "$URL" ]] || { echo "tunnel did not come up:" >&2; cat "$LOGS/tunnel.log" >&2; exit 1; }

printf '{"api": "%s"}\n' "$URL" >docs/api.json
echo "tunnel: $URL"
echo "page:   https://saviturswarup.com/search-engine/?api=$URL"
if [[ $PUBLISH == 1 ]]; then
  git add docs/api.json
  git commit -m "chore(demo): point the Pages frontend at the current tunnel" -- docs/api.json
  timeout 120 git push
fi
echo "logs in $LOGS; Ctrl-C to stop"
wait "$TUNNEL_PID"
