#!/usr/bin/env bash
# The DEEP 10M study (DESIGN.md section 8) on free Kaggle CPU sessions, one
# kernel per part (scripts/kaggle_deep10m.py):
#   ours | hnswlib | faiss   one library at 10M, in its own kernel
#   scaling                  all three libraries at 1M, 2M and 5M
#
#   scripts/kaggle-deep10m.sh push [SHA]   # SHA must be on GitHub; default origin/main
#   scripts/kaggle-deep10m.sh status
#   scripts/kaggle-deep10m.sh fetch        # kernel outputs -> results/deep*.json
#
# PARTS="faiss scaling" limits any command to some parts (default: all four).
# push exits 1 if Kaggle refused any part (e.g. the concurrent-session limit)
# and prints REFUSED: <parts>, so a retry can push just those.
#
# Uses the kaggle CLI with the token in ~/.kaggle (never copied anywhere). The
# kernels are private, CPU only + internet, on the free tier: nothing here
# costs money.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
PARTS=${PARTS:-ours hnswlib faiss scaling}
SCRIPT=scripts/kaggle_deep10m.py

kernel() { echo "$USER_SLUG/search-engine-deep10m-$1"; }

case "${1:-}" in
  push)
    SHA=${2:-$(git rev-parse origin/main)}
    git fetch -q origin
    [[ -n $(git branch -r --contains "$SHA") ]] || { echo "$SHA is not on GitHub; push it first" >&2; exit 1; }
    git cat-file -e "$SHA:src/search_engine/bench/deep.py" ||
      { echo "$SHA: no src/search_engine/bench/deep.py" >&2; exit 1; }
    refused=()
    for part in $PARTS; do
      case "$part" in ours | hnswlib | faiss | scaling) ;; *) echo "unknown part $part" >&2; exit 2 ;; esac
      DIR=$(mktemp -d -t "kaggle-deep10m-$part")
      sed -e "s/^SHA = \"__SHA__\"/SHA = \"$SHA\"/" -e "s/^PART = \"__PART__\"/PART = \"$part\"/" \
        "$SCRIPT" >"$DIR/run.py"
      if grep -qE '^(SHA|PART) = "__' "$DIR/run.py"; then
        echo "unfilled placeholder in $DIR/run.py" >&2
        exit 1
      fi
      cat >"$DIR/kernel-metadata.json" <<EOF
{
  "id": "$(kernel "$part")",
  "title": "search-engine-deep10m-$part",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": false,
  "enable_internet": true,
  "dataset_sources": [],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": []
}
EOF
      # The CLI exits 0 even when Kaggle refuses the push (e.g. a session
      # count limit), so check what it printed.
      OUT=$(kaggle kernels push -p "$DIR" 2>&1) || true
      echo "$OUT"
      if grep -qi "error" <<<"$OUT"; then
        echo "push of $(kernel "$part") refused" >&2
        refused+=("$part")
      else
        echo "pushed $(kernel "$part") at $SHA ($DIR)"
      fi
    done
    if ((${#refused[@]})); then
      echo "REFUSED: ${refused[*]}"
      exit 1
    fi
    ;;
  status)
    for part in $PARTS; do
      kaggle kernels status "$(kernel "$part")" || true
    done
    ;;
  fetch)
    for part in $PARTS; do
      DIR=$(mktemp -d -t "kaggle-deep10m-$part-out")
      kaggle kernels output "$(kernel "$part")" -p "$DIR" >/dev/null
      find "$DIR" -maxdepth 2 -type f -name '*.json' | sort
      for f in "$DIR"/out/deep*.json; do
        [[ -f $f ]] && cp "$f" results/
      done
      if [[ -f $DIR/out/status.json ]]; then
        python3 -c "import json,sys; s=json.load(open(sys.argv[1])); bad=[x['step'] for x in s['steps'] if x.get('rc')]; print('$part failed steps:', bad or 'none')" "$DIR/out/status.json"
      fi
      echo "copied $part results from $DIR"
    done
    ;;
  *)
    echo "usage: $0 push [SHA] | status | fetch" >&2
    exit 2
    ;;
esac
