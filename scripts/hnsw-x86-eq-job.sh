#!/bin/bash
# One scored job of results/hnsw_x86_eq_prediction.json, on an offload runner
# (x86, 4 vCPUs). Dispatch from the Mac at the pinned commit:
#
#   ~/Projects/bin/offload -t 240 Savi-Swar/search-engine <PIN> "bash scripts/hnsw-x86-eq-job.sh N"
#
# N is the job number (1 to 4). The job re-embeds the 100,000 arXiv abstracts
# on the runner's CPU (the id list is checked against the local one), builds
# both indexes, and times the two arms of hnsw_x86_eq.ARMS against hnswlib.
# results/hnsw_x86_eq_N.json is copied to $OUT every 30 s and after each arm.
set -eo pipefail
N=${1:?job number}
case "$N" in 1 | 2 | 3 | 4) ;; *) echo "job number must be 1 to 4" >&2; exit 2 ;; esac
NAME="hnsw_x86_eq_$N"
OUT=${OUT:-/tmp/hnsw-x86-eq-out}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=
git log -1 --format=%H
echo "MODEL: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
nproc
uname -r
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
grep -o -w -E 'avx512f|avx2' /proc/cpuinfo | sort -u | tr '\n' ' '
echo
uv sync --frozen -q
uv pip install -q pip
.venv/bin/python -m pip wheel -q --no-binary :all: --no-deps hnswlib==0.8.0 -w wheels
uv pip install -q wheels/hnswlib-*.whl
uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q sentence-transformers==6.3.0 transformers==5.25.1 pyarrow==26.0.1 psutil
mkdir -p data/arxiv
for i in 0 1 2 3 4; do
  curl -sSfL -o "data/arxiv/train-$i.parquet" \
    "https://huggingface.co/api/datasets/gfissore/arxiv-abstracts-2021/parquet/default/train/$i.parquet"
done
uv run --no-sync python -m search_engine.bench.embed --n 100000 --queries 1000 >"$OUT/embed.log" 2>&1
tail -c 300 "$OUT/embed.log"
echo
uv run --no-sync python -c "import hashlib,json; ids=json.load(open('data/vectors/arxiv_cs_100000.ids.json')); h=hashlib.sha256(json.dumps(ids).encode()).hexdigest(); print(len(ids),h); assert h=='d6402060cceb2f373944f3fda8b7816651920b3963a040ff4c1f9a3caf02b9a1'"
(while sleep 30; do cp "results/$NAME.json" "results/${NAME}_raw.json.gz" "$OUT/" 2>/dev/null || true; done) &
COPIER=$!
# shellcheck disable=SC2046  # the arguments are one word each
uv run --no-sync python -m search_engine.bench.hnsw_x86_ab --vectors data/vectors/arxiv_cs_100000.npy \
  --name "$NAME" $(uv run --no-sync python -m search_engine.bench.hnsw_x86_eq args) --note "scored job $N"
kill "$COPIER" 2>/dev/null || true
cp "results/$NAME.json" "results/${NAME}_raw.json.gz" "$OUT/"
echo DONE
