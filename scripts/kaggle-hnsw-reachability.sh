#!/usr/bin/env bash
# 1M HNSW recall/QPS before and after the reachability repair, on a free Kaggle
# CPU machine (scripts/kaggle_hnsw_reachability.py).
#
#   scripts/kaggle-hnsw-reachability.sh push OLD_SHA NEW_SHA   # both on GitHub
#   scripts/kaggle-hnsw-reachability.sh status
#   scripts/kaggle-hnsw-reachability.sh fetch [OUT]            # default results/hnsw_reachability_1000000.json
#
# The first run (pre-repair code vs the repair) is results/hnsw_reachability_1000000.json;
# the self-link recheck (f77fea1 vs the self-link fix) is fetched to
# results/hnsw_selflinks_1000000.json so it does not replace the first.
#
# The vectors are the private Kaggle dataset arxiv-cs-minilm-1m (a copy of
# data/vectors/arxiv_cs_1000000*.npy; the kernel checks their sha256). Uses the
# kaggle CLI token in ~/.kaggle (never copied). Private kernel, CPU, free tier.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
SLUG=search-engine-hnsw-reachability
KERNEL="$USER_SLUG/$SLUG"

case "${1:-}" in
  push)
    OLD=${2:?OLD_SHA}
    NEW=${3:?NEW_SHA}
    git fetch -q origin
    for s in "$OLD" "$NEW"; do
      [[ -n $(git branch -r --contains "$s") ]] || { echo "$s is not on GitHub" >&2; exit 1; }
    done
    OLD=$(git rev-parse "$OLD")
    NEW=$(git rev-parse "$NEW")
    DIR=$(mktemp -d -t kaggle-hnsw)
    sed -e "s/__OLD_SHA__/$OLD/" -e "s/__NEW_SHA__/$NEW/" scripts/kaggle_hnsw_reachability.py >"$DIR/run.py"
    grep -q '"__[A-Z_]*__"' "$DIR/run.py" && { echo "unfilled placeholder" >&2; exit 1; }
    cat >"$DIR/kernel-metadata.json" <<EOF
{
  "id": "$KERNEL",
  "title": "$SLUG",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": ["$USER_SLUG/arxiv-cs-minilm-1m"],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": []
}
EOF
    OUT=$(kaggle kernels push -p "$DIR" 2>&1) || true
    echo "$OUT"
    grep -qi "error" <<<"$OUT" && { echo "push refused" >&2; exit 1; }
    echo "pushed $KERNEL old=$OLD new=$NEW"
    ;;
  status)
    kaggle kernels status "$KERNEL"
    ;;
  fetch)
    DIR=$(mktemp -d -t kaggle-hnsw-out)
    kaggle kernels output "$KERNEL" -p "$DIR" --file-pattern "^out/" -q >/dev/null
    uv run --no-sync python -m search_engine.bench.hnsw_reachability report --src "$DIR/out" \
      --out "${2:-results/hnsw_reachability_1000000.json}"
    ;;
  *)
    echo "usage: $0 push OLD_SHA NEW_SHA | status | fetch" >&2
    exit 2
    ;;
esac
