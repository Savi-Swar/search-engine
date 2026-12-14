#!/usr/bin/env bash
# Did the change at HEAD move the query time of a raw (version-2) index?
#
#   scripts/raw-path-check.sh BASE_SHA INDEX DATASET_DIR OUT_DIR [SPLIT]
#
# Builds the extension at BASE_SHA in a second checkout with its own
# virtualenv, then times INDEX with each build in separate processes in the
# order base new new base new base base new (scripts/raw_path_time.py), and
# writes OUT_DIR/raw_path_check.json: the new build's time over the base
# build's per pair of processes. Run it where the machine is otherwise idle
# (a runner); HEAD's virtualenv must already be built (uv sync).
set -euo pipefail
base_sha=$1 index=$2 data=$3 out=$4 split=${5:-test}
here=$(git rev-parse --show-toplevel)
new_sha=$(git -C "$here" rev-parse HEAD)
base="${RAW_PATH_BASE_DIR:-${RUNNER_TEMP:-/tmp}/se-raw-path-base}"
mkdir -p "$out"
if [ ! -x "$base/.venv/bin/python" ]; then
  git -C "$here" cat-file -e "$base_sha^{commit}" 2>/dev/null || git -C "$here" fetch -q origin "$base_sha"
  git -C "$here" worktree add -q --detach "$base" "$base_sha"
  (cd "$base" && uv sync --frozen -q)
fi
i=0
for arm in base new new base new base base new; do
  i=$((i + 1))
  if [ "$arm" = base ]; then py="$base/.venv/bin/python" sha=$base_sha; else py="$here/.venv/bin/python" sha=$new_sha; fi
  "$py" "$here/scripts/raw_path_time.py" time "$index" "$data" --split "$split" \
    --label "$arm" --sha "$sha" --out "$out/raw_path_$i.json"
done
"$here/.venv/bin/python" "$here/scripts/raw_path_time.py" summary \
  "$out"/raw_path_[1-8].json --out "$out/raw_path_check.json"
