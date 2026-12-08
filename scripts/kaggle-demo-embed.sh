#!/usr/bin/env bash
# Dense vectors for the arXiv demo (1,999,486 papers) on free Kaggle CPU sessions, one kernel
# per row range (scripts/kaggle_demo_embed.py -> bench/embed_demo.py).
#
#   scripts/kaggle-demo-embed.sh push [SHA]   # SHA must be on GitHub; default origin/main
#   scripts/kaggle-demo-embed.sh status
#   scripts/kaggle-demo-embed.sh fetch        # kernel outputs -> data/demo/dense/
#
# SHARDS (default 8) splits the demo's rows (results/demo_build.json docs) into near-equal ranges; PARTS
# ("0 3 5", default all) limits any command to some of them. ROWS=A:B with a
# single part pushes that range instead of the part's own (to finish a range a
# session's time limit cut short). MAX_S (default 39600, 11 h) caps encoding.
# push exits 1 if Kaggle refused any part (at most 5 sessions run at once) and
# prints REFUSED: <parts>, so a retry can push just those.
#
# Uses the kaggle CLI with the token in ~/.kaggle (never copied anywhere). The
# kernels are private, CPU only + internet, on the free tier: nothing here
# costs money.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
SHARDS=${SHARDS:-8}
PARTS=${PARTS:-$(seq -s ' ' 0 $((SHARDS - 1)))}
SCRIPT=scripts/kaggle_demo_embed.py
N=$(python3 -c "import json; print(json.load(open('results/demo_build.json'))['docs'])")

kernel() { echo "$USER_SLUG/search-engine-demo-embed-$1"; }
rows() {
  python3 -c "import sys; n, k, i = map(int, sys.argv[1:]); print(f'{n * i // k}:{n * (i + 1) // k}')" \
    "$N" "$SHARDS" "$1"
}

case "${1:-}" in
  push)
    SHA=${2:-$(git rev-parse origin/main)}
    git fetch -q origin
    [[ -n $(git branch -r --contains "$SHA") ]] || { echo "$SHA is not on GitHub; push it first" >&2; exit 1; }
    git cat-file -e "$SHA:src/search_engine/bench/embed_demo.py" ||
      { echo "$SHA: no src/search_engine/bench/embed_demo.py" >&2; exit 1; }
    if [[ -n ${ROWS:-} && $(wc -w <<<"$PARTS") -ne 1 ]]; then
      echo "ROWS needs exactly one part in PARTS" >&2
      exit 2
    fi
    refused=()
    for part in $PARTS; do
      [[ $part =~ ^[0-9]+$ && $part -lt $SHARDS ]] || { echo "part $part not in 0..$((SHARDS - 1))" >&2; exit 2; }
      R=${ROWS:-$(rows "$part")}
      DIR=$(mktemp -d -t "kaggle-demo-embed-$part")
      sed -e "s/__SHA__/$SHA/" -e "s/__ROWS__/$R/" -e "s/__MAX_S__/${MAX_S:-39600}/" \
        "$SCRIPT" >"$DIR/run.py"
      if grep -q '"__[A-Z_]*__"' "$DIR/run.py"; then
        echo "unfilled placeholder in $DIR/run.py" >&2
        exit 1
      fi
      cat >"$DIR/kernel-metadata.json" <<EOF
{
  "id": "$(kernel "$part")",
  "title": "search-engine-demo-embed-$part",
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
        echo "pushed $(kernel "$part") rows $R at $SHA ($DIR)"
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
    mkdir -p data/demo/dense
    for part in $PARTS; do
      DIR=$(mktemp -d -t "kaggle-demo-embed-$part-out")
      kaggle kernels output "$(kernel "$part")" -p "$DIR" >/dev/null
      found=0
      for f in "$DIR"/out/demo_emb_*.npy "$DIR"/out/demo_emb_*.json; do
        [[ -f $f ]] && { cp "$f" data/demo/dense/; found=1; }
      done
      ((found)) || echo "part $part: no vectors in $DIR (still running or failed?)" >&2
      echo "copied part $part from $DIR"
    done
    ;;
  *)
    echo "usage: $0 push [SHA] | status | fetch" >&2
    exit 2
    ;;
esac
