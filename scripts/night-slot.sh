#!/usr/bin/env bash
# The search-engine benchmark slot under ~/Projects/BENCH-PROTOCOL.md.
#
#   scripts/night-slot.sh [step ...]     # default: the phase-1 steps, in order
#   scripts/night-slot.sh phase2         # the model and training steps
#
# Phase 1 (the queued benchmarks): build demo hnsw100k hnsw1m bm25 load answer
# Phase 2 (models and training):   v2gen v2draft rejudge splade rerank ltr rm3 freshness
#
# Each step logs to data/logs/night/<step>.log and appends its exit status to
# status.log; a failed step does not stop the rest. The script checks the box
# (load, swap, heavy foreign processes), refuses to start if another session
# holds the lock, writes the lock and does NOT remove it: results are committed
# through the README manifest first, then the lock is released by hand.
#
# Model rules (control, 2026-12-03): one Ollama model loaded at a time and
# `ollama stop` after each; llama3.1:8b only pulled and loaded under the lock;
# swap must stay under 2 GB, so every model step checks it first and the
# remaining model steps are skipped once it is exceeded.
set -uo pipefail
cd "$(dirname "$0")/.."

LOCK="$HOME/Projects/.bench-lock"
LOGS=data/logs/night
mkdir -p "$LOGS"
PHASE1=(build demo hnsw100k hnsw1m bm25 load answer)
PHASE2=(v2gen v2draft rejudge splade rerank ltr rm3 freshness)
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=("${PHASE1[@]}")
[[ "${STEPS[*]}" == phase2 ]] && STEPS=("${PHASE2[@]}")
QWEN=qwen2.5:7b-instruct
LLAMA=llama3.1:8b
PY=(uv run --no-sync python -m)
MODELS_OK=1

box() {
  echo "== box check $(date -u +%FT%TZ)"
  uptime
  sysctl vm.swapusage
  echo "processes above 50% CPU or 1 GB resident:"
  ps -axo pid=,pcpu=,rss=,comm= | awk '$2 > 50 || $3 > 1048576 {printf "  %s %s%% %.1f GB %s\n", $1, $2, $3/1048576, $4}'
}

swap_mb() {
  sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)([MG]).*/\1 \2/' |
    awk '{print ($2 == "G") ? $1 * 1024 : $1}'
}

# True when model steps may run: swap under 2 GB and no earlier breach.
models_ok() {
  local used
  used=$(swap_mb)
  if awk -v u="$used" 'BEGIN {exit !(u > 2048)}'; then
    echo "swap ${used} MB > 2048 MB: skipping the remaining model steps" | tee -a "$LOGS/status.log"
    MODELS_OK=0
  fi
  [[ $MODELS_OK == 1 ]]
}

ollama_up() {
  pgrep -x ollama >/dev/null && return 0
  (OLLAMA_MAX_LOADED_MODELS=1 ollama serve >"$LOGS/ollama.log" 2>&1 &)
  for _ in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && return 0; sleep 1; done
  return 1
}

unload() { ollama stop "$1" >/dev/null 2>&1 || true; }

if [[ -f "$LOCK" ]] && ! grep -q '^search-engine ' "$LOCK"; then
  echo "bench lock held by someone else: $(cat "$LOCK")" >&2
  exit 1
fi
echo "search-engine $(date -u +%FT%TZ) ${STEPS[*]}" >"$LOCK"
box | tee "$LOGS/box-start-$(date +%H%M).log"

run() {
  local name=$1
  shift
  echo "== $name: $* ($(date -u +%T)Z)"
  local t0=$SECONDS
  "$@" >"$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$name exit=$rc seconds=$((SECONDS - t0)) swap_mb=$(swap_mb)" | tee -a "$LOGS/status.log"
  return 0
}

for step in "${STEPS[@]}"; do
  case $step in
    build)
      # Release extension for every number below (CLAUDE.md: never a debug build).
      run build uv sync --group bench --reinstall-package search-engine ;;
    demo)
      run demo "${PY[@]}" search_engine.bench.build_demo --n 2000000 --fill-other --out data/demo ;;
    hnsw100k)
      run hnsw100k "${PY[@]}" search_engine.bench.hnsw \
        --vectors data/vectors/arxiv_cs_100000.npy --efs 10 20 40 80 160 320 ;;
    hnsw1m)
      run hnsw1m "${PY[@]}" search_engine.bench.hnsw \
        --vectors data/vectors/arxiv_cs_1000000.npy --efs 10 20 40 80 160 320 ;;
    bm25)
      # One thread, as for the eight datasets already in results/beir_bm25.json.
      run bm25 env RAYON_NUM_THREADS=1 "${PY[@]}" search_engine.bench.beir_bm25 \
        nq dbpedia-entity hotpotqa fever climate-fever --reference results/pyserini_bm25.json ;;
    load)
      # End-to-end demo latency over the 2M build, driven with SciDocs queries
      # (paper titles, the corpus's domain). Not in public mode: its per-client
      # rate limit would throttle the local load generator.
      [[ -f data/demo/bm25.idx ]] || { echo "load: no data/demo" | tee -a "$LOGS/status.log"; continue; }
      SE_LEXICAL_INDEX=data/demo/bm25.idx SE_DOCS=data/demo/docs.jsonl \
        uv run --no-sync uvicorn search_engine.serve:app --host 127.0.0.1 --port 8011 \
        >"$LOGS/load-api.log" 2>&1 &
      api=$!
      for _ in $(seq 1 600); do curl -sf http://127.0.0.1:8011/health >/dev/null && break; sleep 1; done
      run load "${PY[@]}" search_engine.bench.load --url http://127.0.0.1:8011 \
        --queries data/beir/scidocs/queries.jsonl --concurrency 1 8 32 --seconds 30 --out demo_load
      echo "load api rss: $(ps -axo rss=,command= | awk '/uvicorn .*port 8011/ && !/awk/ {print $1}' | sort -n | tail -1) KB" | tee -a "$LOGS/status.log"
      kill "$api"; wait "$api" 2>/dev/null ;;
    answer)
      models_ok && ollama_up || continue
      # SE_LLM_BACKEND pins the free local model: default_llm would pick the
      # paid API if a key happened to be in the environment.
      run answer env SE_LLM_BACKEND=ollama "${PY[@]}" search_engine.bench.answer_eval \
        --n 200 --model "$QWEN" --out answer_eval_7b
      unload "$QWEN" ;;
    v2gen)
      models_ok && ollama_up || continue
      run v2gen "${PY[@]}" search_engine.bench.answer_eval_v2 --generate --model "$QWEN"
      unload "$QWEN" ;;
    v2draft)
      # Draft (and for v2 verify) with the 7B model only; judged later.
      models_ok && ollama_up || continue
      run v2draft_v1 "${PY[@]}" search_engine.bench.answer_eval_v2 --layer v1 --model "$QWEN" \
        --judge none --out answer_v2_eval_v1
      models_ok || { unload "$QWEN"; continue; }
      run v2draft_v2 "${PY[@]}" search_engine.bench.answer_eval_v2 --layer v2 --model "$QWEN" \
        --judge none --out answer_v2_eval_v2
      unload "$QWEN" ;;
    rejudge)
      # An independent judge (a different model family from the Qwen drafter
      # and verifier). Still a model judge, not a human label.
      models_ok && ollama_up || continue
      run llama_pull ollama pull "$LLAMA"
      for r in answer_v2_eval_v1 answer_v2_eval_v2; do
        models_ok || break
        run "judge_$r" "${PY[@]}" search_engine.bench.answer_eval_v2 --rejudge "$r" --judge "$LLAMA"
      done
      models_ok && run judge_answer_eval_7b env SE_LLM_BACKEND=ollama "${PY[@]}" \
        search_engine.bench.answer_eval --rejudge eval/answers/judgements_answer_eval_7b.jsonl \
        --judge-model "$LLAMA" --out answer_eval_7b_judge_llama8b
      unload "$LLAMA" ;;
    splade)
      models_ok || continue
      run splade_train "${PY[@]}" search_engine.bench.train_splade --steps 20000 --batch 32 \
        --max-hours 4 --out data/models/splade-distilbert
      run splade_eval "${PY[@]}" search_engine.bench.beir_splade \
        scifact nfcorpus fiqa arguana scidocs trec-covid --model data/models/splade-distilbert ;;
    rerank)
      models_ok || continue
      for ds in scifact nfcorpus fiqa; do
        run "rerank_$ds" "${PY[@]}" search_engine.bench.finetune_reranker "$ds"
      done ;;
    ltr)
      run ltr "${PY[@]}" search_engine.bench.ltr_sim scifact --dense
      run ltr_nfcorpus "${PY[@]}" search_engine.bench.ltr_sim nfcorpus --dense ;;
    rm3)
      run rm3 env RAYON_NUM_THREADS=1 "${PY[@]}" search_engine.bench.beir_rm3 \
        scifact nfcorpus fiqa arguana scidocs trec-covid quora touche2020 ;;
    freshness)
      run freshness "${PY[@]}" search_engine.bench.freshness --base data/demo/bm25.idx \
        --polls 10 --interval 30 ;;
    *) echo "unknown step $step" >&2 ;;
  esac
done

box | tee "$LOGS/box-end-$(date +%H%M).log"
echo "done; commit results through the README manifest, then rm $LOCK"
