#!/usr/bin/env bash
# The demo's dense index (dense.hnsw + dense_ids.npy) on a free Kaggle CPU session, built
# from the outputs of the embedding kernels (scripts/kaggle-demo-embed.sh) without
# downloading them first (scripts/kaggle_demo_dense.py -> bench/build_demo_dense.py).
#
#   scripts/kaggle-demo-dense.sh push [SHA]   # SHA must be on GitHub; default origin/main
#   scripts/kaggle-demo-dense.sh status
#   scripts/kaggle-demo-dense.sh fetch        # -> data/demo/dense.hnsw, dense_ids.{npy,json},
#                                             #    results/demo_dense_build.json
#
# SHARDS (default 8) is how many embedding kernels there are; EXTRA names further
# kernels whose outputs finish a range ("search-engine-demo-embed-3b ...");
# DATASETS names private Kaggle datasets holding further demo_emb_* files, for
# ranges encoded elsewhere (.github/workflows/demo-embed.yml), e.g.
#   SHARDS=6 DATASETS=search-engine-demo-emb-actions scripts/kaggle-demo-dense.sh push SHA
# Every embedding kernel must be complete: the build refuses a gap, an overlap or
# an unfinished range. The index is about 3.4 GB; fetch needs that much free disk.
#
# Uses the kaggle CLI with the token in ~/.kaggle (never copied anywhere). The
# kernel is private, CPU only + internet, on the free tier: nothing here costs money.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
SHARDS=${SHARDS:-8}
KERNEL="$USER_SLUG/search-engine-demo-dense"
SCRIPT=scripts/kaggle_demo_dense.py

case "${1:-}" in
  push)
    SHA=${2:-$(git rev-parse origin/main)}
    git fetch -q origin
    [[ -n $(git branch -r --contains "$SHA") ]] || { echo "$SHA is not on GitHub; push it first" >&2; exit 1; }
    git cat-file -e "$SHA:src/search_engine/bench/build_demo_dense.py" ||
      { echo "$SHA: no src/search_engine/bench/build_demo_dense.py" >&2; exit 1; }
    sources=()
    for i in $(seq 0 $((SHARDS - 1))); do sources+=("$USER_SLUG/search-engine-demo-embed-$i"); done
    for extra in ${EXTRA:-}; do sources+=("$USER_SLUG/$extra"); done
    DIR=$(mktemp -d -t kaggle-demo-dense)
    sed -e "s/__SHA__/$SHA/" "$SCRIPT" >"$DIR/run.py"
    if grep -q '"__[A-Z_]*__"' "$DIR/run.py"; then
      echo "unfilled placeholder in $DIR/run.py" >&2
      exit 1
    fi
    datasets=()
    for d in ${DATASETS:-}; do datasets+=("$USER_SLUG/$d"); done
    DATASET_SOURCES="${datasets[*]:-}" python3 - "$DIR/kernel-metadata.json" "$KERNEL" "${sources[@]}" <<'PY'
import json
import os
import sys

path, kernel, *sources = sys.argv[1:]
meta = {
    "id": kernel,
    "title": kernel.split("/")[1],
    "code_file": "run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": os.environ["DATASET_SOURCES"].split(),
    "kernel_sources": sources,
    "competition_sources": [],
    "model_sources": [],
}
json.dump(meta, open(path, "w"), indent=2)
PY
    # The CLI exits 0 even when Kaggle refuses the push, so check what it printed.
    OUT=$(kaggle kernels push -p "$DIR" 2>&1) || true
    echo "$OUT"
    if grep -qi "error" <<<"$OUT"; then
      echo "push of $KERNEL refused" >&2
      exit 1
    fi
    echo "pushed $KERNEL at $SHA with ${#sources[@]} input kernels and ${#datasets[@]} datasets ($DIR)"
    ;;
  status)
    kaggle kernels status "$KERNEL"
    ;;
  fetch)
    DIR=$(mktemp -d -t kaggle-demo-dense-out)
    kaggle kernels output "$KERNEL" -p "$DIR" >/dev/null
    for f in dense.hnsw dense_ids.npy dense_ids.json demo_dense_build.json; do
      [[ -f $DIR/out/$f ]] || { echo "no $f in $DIR/out (still running or failed?)" >&2; exit 1; }
    done
    # A running server maps dense.hnsw: never write into it in place. Copy
    # all three files next to their targets first, then rename each over the
    # old one. Each rename is atomic but the three are not one step, so a
    # server that starts between two renames could pair a new dense.hnsw with
    # old ids: restart the server after a fetch, not during one.
    mkdir -p data/demo/.incoming
    for f in dense.hnsw dense_ids.npy dense_ids.json; do
      cp "$DIR/out/$f" "data/demo/.incoming/$f"
    done
    for f in dense.hnsw dense_ids.npy dense_ids.json; do
      mv -f "data/demo/.incoming/$f" "data/demo/$f"
    done
    rmdir data/demo/.incoming
    cp "$DIR/out/demo_dense_build.json" results/
    echo "fetched into data/demo and results/ (log: $DIR/out/build.log)"
    ;;
  *)
    echo "usage: $0 push [SHA] | status | fetch" >&2
    exit 2
    ;;
esac
