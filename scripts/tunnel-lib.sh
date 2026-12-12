# shellcheck shell=bash
# Helpers for scripts/demo-tunnel.sh, kept apart so tests can source them.
#
# On 2026-12-12 a network blip made quick-tunnel creation fail, and cloudflared's
# error line named https://api.trycloudflare.com (the endpoint it asks for a
# tunnel). The old URL grep took that for the tunnel's hostname, so the demo
# watched a tunnel that did not exist for 35 minutes, and only a failing git
# fetch kept that URL out of docs/api.json. Two rules since then: the API host
# is never a tunnel URL, and no URL is accepted or published until /health
# answers through it.

# The API endpoint cloudflared talks to, never a tunnel's own hostname.
TUNNEL_API_HOST=api.trycloudflare.com

# Print the tunnel URL cloudflared logged in file $1, or nothing.
tunnel_url_from_log() {
  grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$1" 2>/dev/null |
    grep -vxF "https://$TUNNEL_API_HOST" | head -1 || true
}

# Succeed if $1/health answers with the API's JSON ("status": "ok") within
# $2 tries (default 1), $HEALTH_WAIT_S seconds apart (default 3). A fresh quick
# tunnel's hostname can take some seconds to resolve, hence the retries.
url_answers_health() {
  local url=$1 tries=${2:-1} i body
  for ((i = 1; i <= tries; i++)); do
    body=$(curl -fsS -m 10 "$url/health" 2>/dev/null) &&
      python3 -c 'import json, sys; sys.exit(0 if json.loads(sys.argv[1]).get("status") == "ok" else 1)' "$body" 2>/dev/null &&
      return 0
    ((i < tries)) && sleep "${HEALTH_WAIT_S:-3}"
  done
  return 1
}

# Succeed if docs/api.json-style file $1 may be published: empty (the offline
# notice), or an https URL that is not the API host and answers /health.
api_json_publishable() {
  local url
  url=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["api"])' "$1") ||
    { echo "$1 is not valid api.json" >&2; return 1; }
  [[ -z "$url" ]] && return 0
  [[ "$url" == https://* ]] || { echo "api URL '$url' is not https" >&2; return 1; }
  [[ "$url" != "https://$TUNNEL_API_HOST" ]] || { echo "api URL '$url' is cloudflared's API host, not a tunnel" >&2; return 1; }
  url_answers_health "$url" "${PUBLISH_HEALTH_TRIES:-3}" || { echo "api URL '$url' does not answer /health" >&2; return 1; }
}
