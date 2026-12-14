#!/usr/bin/env bash
# Does an index built in parts and merged equal the index built in one go,
# and what does each build cost in time and memory?
#
#   scripts/parts-build-check.sh DATASET PART_DOCS [LIMIT]
#
# Three processes, one after another, on the BEIR corpus DATASET:
#   1. bench/index_scale: one build, saved raw    -> results/parts_one_DATASET.json
#   2. bench/packed_ab convert: that file packed  -> results/parts_convert_DATASET.json
#   3. bench/index_scale --part-docs PART_DOCS, the merged file compared with
#      step 2's by SHA-256, then quality and query time on the merged file
#                                                 -> results/parts_build_DATASET.json
# Each JSON is also copied to $SE_KEEP_DIR or $OUT after every phase. Run it
# where the machine is otherwise idle (a runner); the virtualenv must be built.
set -euo pipefail
ds=$1 part=$2 limit=${3:-0}
here=$(git rev-parse --show-toplevel)
cd "$here"
py=(uv run --no-sync python -m)
idx="$here/data/indexes"
"${py[@]}" search_engine.bench.index_scale "$ds" --out "parts_one_$ds" --limit "$limit" \
  --no-quality --drop-zip
"${py[@]}" search_engine.bench.packed_ab convert "$idx/parts_one_$ds.idx" \
  --dst "$idx/parts_one_$ds.v3.idx" --no-check --out "parts_convert_$ds"
rm -f "$idx/parts_one_$ds.idx"
"${py[@]}" search_engine.bench.index_scale "$ds" --out "parts_build_$ds" --limit "$limit" \
  --part-docs "$part" --same-as "$idx/parts_one_$ds.v3.idx" --drop-index
rm -f "$idx/parts_one_$ds.v3.idx"
