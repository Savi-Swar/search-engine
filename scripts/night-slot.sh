#!/usr/bin/env bash
# The search-engine benchmark slot under ~/Projects/BENCH-PROTOCOL.md.
#
#   scripts/night-slot.sh [step ...]     # default: every step, in order
#
# Steps: build, demo, answer, hnsw100k, hnsw1m, bm25, load. Each step logs to
# data/logs/night/<step>.log and records its exit status; a failed step does
# not stop the rest. The script checks the box (load, swap, heavy foreign
# processes) and refuses to start if another session holds the lock; it writes
# the lock but does NOT remove it: results are committed through the README
# manifest first, then the lock is released by hand (protocol step 3).
set -uo pipefail
cd "$(dirname "$0")/.."

LOCK="$HOME/Projects/.bench-lock"
LOGS=data/logs/night
mkdir -p "$LOGS"
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(build demo answer hnsw100k hnsw1m bm25 load)

box() {
  echo "== box check $(date -u +%FT%TZ)"
  uptime
  sysctl vm.swapusage
  echo "processes above 50% CPU or 1 GB resident:"
  ps -axo pid=,pcpu=,rss=,comm= | awk '$2 > 50 || $3 > 1048576 {printf "  %s %s%% %.1f GB %s\n", $1, $2, $3/1048576, $4}'
}

if [[ -f "$LOCK" ]] && ! grep -q '^search-engine ' "$LOCK"; then
  echo "bench lock held by someone else: $(cat "$LOCK")" >&2
  exit 1
fi
echo "search-engine $(date -u +%FT%TZ) ${STEPS[*]}" >"$LOCK"
box | tee "$LOGS/box-start.log"

run() {
  local name=$1
  shift
  echo "== $name: $* ($(date -u +%T)Z)"
  local t0=$SECONDS
  "$@" >"$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$name exit=$rc seconds=$((SECONDS - t0))" | tee -a "$LOGS/status.log"
  return 0
}

for step in "${STEPS[@]}"; do
  case $step in
    build)
      # Release extension for every number below (CLAUDE.md: never a debug build).
      run build uv sync --group bench --reinstall-package search-engine ;;
    demo)
      run demo uv run --no-sync python -m search_engine.bench.build_demo \
        --n 2000000 --fill-other --out data/demo ;;
    answer)
      pgrep -x ollama >/dev/null || { (ollama serve >"$LOGS/ollama.log" 2>&1 &); sleep 5; }
      # SE_LLM_BACKEND pins the free local model: default_llm would pick the
      # paid API if a key happened to be in the environment.
      run answer env SE_LLM_BACKEND=ollama uv run --no-sync python -m search_engine.bench.answer_eval \
        --n 200 --model qwen2.5:7b-instruct --out answer_eval_7b
      # Unload the model so it stops holding GPU memory (protocol: Ollama is a
      # heavy foreign process for every other benchmark).
      ollama stop qwen2.5:7b-instruct || true ;;
    hnsw100k)
      run hnsw100k uv run --no-sync python -m search_engine.bench.hnsw \
        --vectors data/vectors/arxiv_cs_100000.npy --efs 10 20 40 80 160 320 ;;
    hnsw1m)
      run hnsw1m uv run --no-sync python -m search_engine.bench.hnsw \
        --vectors data/vectors/arxiv_cs_1000000.npy --efs 10 20 40 80 160 320 ;;
    bm25)
      # One thread, as for the eight datasets already in results/beir_bm25.json.
      run bm25 env RAYON_NUM_THREADS=1 uv run --no-sync python -m search_engine.bench.beir_bm25 \
        nq dbpedia-entity hotpotqa fever climate-fever --reference results/pyserini_bm25.json ;;
    load)
      # End-to-end demo latency: the API over the 2M build, driven
      # with SciDocs queries (paper titles, the same domain as the corpus).
      [[ -f data/demo/bm25.idx ]] || { echo "load: no data/demo" | tee -a "$LOGS/status.log"; continue; }
      # Not in public mode: its per-client rate limit would throttle the local
      # load generator. Same files, same DocStore, so the same memory.
      SE_LEXICAL_INDEX=data/demo/bm25.idx SE_DOCS=data/demo/docs.jsonl \
        uv run --no-sync uvicorn search_engine.serve:app --host 127.0.0.1 --port 8011 \
        >"$LOGS/load-api.log" 2>&1 &
      api=$!
      for _ in $(seq 1 600); do curl -sf http://127.0.0.1:8011/health >/dev/null && break; sleep 1; done
      run load uv run --no-sync python -m search_engine.bench.load --url http://127.0.0.1:8011 \
        --queries data/beir/scidocs/queries.jsonl --concurrency 1 8 32 --seconds 30 --out demo_load
      echo "load api rss: $(ps -axo rss=,command= | awk '/uvicorn .*port 8011/ && !/awk/ {print $1}' | sort -n | tail -1) KB" | tee -a "$LOGS/status.log"
      kill "$api"; wait "$api" 2>/dev/null ;;
    *) echo "unknown step $step" >&2 ;;
  esac
done

box | tee "$LOGS/box-end.log"
echo "done; commit results through the README manifest, then rm $LOCK"
