#!/usr/bin/env bash
# Low self-recall parallel HNSW builds before and after the self-link fix, on a
# free Kaggle CPU machine (scripts/kaggle_hnsw_lowrecall.py).
#
#   scripts/kaggle-hnsw-lowrecall.sh push PRE_SHA FIXED_SHA   # both on GitHub
#   scripts/kaggle-hnsw-lowrecall.sh status
#   scripts/kaggle-hnsw-lowrecall.sh fetch                    # raw logs + results/hnsw_lowrecall.json
#
# The patches are read from the current HEAD, which must be on GitHub. Uses the
# kaggle CLI token in ~/.kaggle (never copied). Private kernel, CPU, free tier.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
SLUG=search-engine-hnsw-lowrecall
KERNEL="$USER_SLUG/$SLUG"

case "${1:-}" in
  push)
    PRE=${2:?PRE_SHA}
    FIXED=${3:?FIXED_SHA}
    git fetch -q origin
    HEAD_SHA=$(git rev-parse HEAD)
    for s in "$PRE" "$FIXED" "$HEAD_SHA"; do
      [[ -n $(git branch -r --contains "$s") ]] || { echo "$s is not on GitHub" >&2; exit 1; }
    done
    PRE=$(git rev-parse "$PRE")
    FIXED=$(git rev-parse "$FIXED")
    DIR=$(mktemp -d -t kaggle-lowrecall)
    sed -e "s/__PRE_SHA__/$PRE/" -e "s/__FIXED_SHA__/$FIXED/" -e "s/__PATCH_SHA__/$HEAD_SHA/" \
      scripts/kaggle_hnsw_lowrecall.py >"$DIR/run.py"
    grep -q '"__[A-Z_]*__"' "$DIR/run.py" && { echo "unfilled placeholder" >&2; exit 1; }
    cat >"$DIR/kernel-metadata.json" <<META
{
  "id": "$KERNEL",
  "title": "$SLUG",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": [],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": []
}
META
    OUT=$(kaggle kernels push -p "$DIR" 2>&1) || true
    echo "$OUT"
    grep -qi "error" <<<"$OUT" && { echo "push refused" >&2; exit 1; }
    echo "pushed $KERNEL pre=$PRE fixed=$FIXED patches=$HEAD_SHA"
    ;;
  status)
    kaggle kernels status "$KERNEL"
    ;;
  fetch)
    DIR=$(mktemp -d -t kaggle-lowrecall-out)
    kaggle kernels output "$KERNEL" -p "$DIR" --file-pattern "^out/" -q >/dev/null
    mkdir -p results/hnsw_lowrecall
    for name in pre fixed; do
      cp "$DIR/out/$name/diag.log" "results/hnsw_lowrecall/${name}_diag.log"
    done
    cp "$DIR/out/summary.txt" results/hnsw_lowrecall/summary.txt
    uv run --no-sync python -m search_engine.bench.hnsw_lowrecall report
    ;;
  *)
    echo "usage: $0 push PRE_SHA FIXED_SHA | status | fetch" >&2
    exit 2
    ;;
esac
