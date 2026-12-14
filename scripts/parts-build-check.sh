#!/usr/bin/env bash
# Does an index built in parts and merged equal the index built in one go,
# and what does each build cost in time and memory?
#
#   scripts/parts-build-check.sh DATASET PART_DOCS [LIMIT] [TAG]
#
# Three processes, one after another, on the BEIR corpus DATASET (TAG, if
# given, is added to each results name: parts_one_DATASET_TAG, and so on):
#   1. bench/index_scale: one build, saved raw    -> results/parts_one_DATASET.json
#   2. bench/packed_ab convert: that file packed  -> results/parts_convert_DATASET.json
#   3. bench/index_scale --part-docs PART_DOCS, the merged file compared with
#      step 2's by SHA-256, then quality and query time on the merged file
#                                                 -> results/parts_build_DATASET.json
# Each JSON is also copied to $SE_KEEP_DIR or $OUT after every phase. Run it
# where the machine is otherwise idle (a runner); the virtualenv must be built.
set -euo pipefail
ds=$1 part=$2 limit=${3:-0} tag=${4:+_$4}
here=$(git rev-parse --show-toplevel)
cd "$here"
py=(uv run --no-sync python -m)
idx="$here/data/indexes"
"${py[@]}" search_engine.bench.index_scale "$ds" --out "parts_one_$ds$tag" --limit "$limit" \
  --no-quality --drop-zip
"${py[@]}" search_engine.bench.packed_ab convert "$idx/parts_one_$ds$tag.idx" \
  --dst "$idx/parts_one_$ds$tag.v3.idx" --no-check --out "parts_convert_$ds$tag"
rm -f "$idx/parts_one_$ds$tag.idx"
"${py[@]}" search_engine.bench.index_scale "$ds" --out "parts_build_$ds$tag" --limit "$limit" \
  --part-docs "$part" --same-as "$idx/parts_one_$ds$tag.v3.idx" --drop-index
rm -f "$idx/parts_one_$ds$tag.v3.idx"
