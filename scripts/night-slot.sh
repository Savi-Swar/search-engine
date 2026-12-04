#!/usr/bin/env bash
# The search-engine benchmark slot under ~/Projects/BENCH-PROTOCOL.md.
#
#   scripts/night-slot.sh [step ...]     # default: the phase-1 steps, in order
#   scripts/night-slot.sh phase2         # the model and training steps
#
# Phase 1 (the queued benchmarks): build demo hnsw100k hnsw1m bm25 load answer
# Phase 2 (models and training):   v2gen v2draft rejudge splade rerank ltr rm3 freshness
#
# Bench protocol v2: the lock line is "<session> <start> <mode> <what>". Timing
# steps (HNSW, the demo load test, freshness latency) run HARD, when every
# other session pauses; everything else (quality evals, builds, training) runs
# SOFT, when others may build and test on the efficiency cores. Each step's
# results record bg_work (SE_BG_WORK): true under SOFT, false under HARD.
#
# Each step logs to data/logs/night/<step>.log and appends its exit status to
# status.log; a failed step does not stop the rest. The script checks the box
# (load, swap, heavy foreign processes), refuses to start if another session
# holds the lock, writes the lock and does NOT remove it: results are committed
# through the README manifest first, then the lock is released by hand.
#
# Model rules (control, 2026-12-03): one Ollama model loaded at a time and
# `ollama stop` after each; llama3.1:8b only pulled and loaded under the lock.
# Memory gate (control, revised 2026-12-03, replacing the absolute 2 GB swap
# ceiling, which stale swap pages from an earlier run made meaningless):
#   - before each model load, `memory_pressure` must report >= 30% free;
#   - swap used must not rise more than 1 GB during a model step: a watchdog
#     samples it every 5 s and kills the step if it does, and the remaining
#     model steps are skipped.
# Every step's readings (free % before, swap at start, peak and end) go to
# data/logs/night/gates.jsonl, into each results file's machine.slot_gate (via
# SE_SLOT_GATE), and at the end into results/slot_gates.json.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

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

free_pct() {
  memory_pressure 2>/dev/null | awk -F': ' '/memory free percentage/ {sub("%", "", $2); print $2 + 0}'
}

MIN_FREE_PCT=30
MAX_SWAP_RISE_MB=1024

# True when a model may be loaded now: no earlier swap-rise abort and
# memory_pressure free >= 30%.
models_ok() {
  [[ $MODELS_OK == 1 ]] || return 1
  local free
  free=$(free_pct)
  if [[ -z $free ]] || ((free < MIN_FREE_PCT)); then
    echo "memory free ${free:-unknown}% < ${MIN_FREE_PCT}%: not loading a model now" | tee -a "$LOGS/status.log"
    return 1
  fi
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
START=$(date -u +%FT%TZ)
# mode HARD|SOFT WHAT: rewrite the lock line and set SE_BG_WORK for the step.
HARD_NOTICE_S=${HARD_NOTICE_S:-30}
CUR_MODE=""
mode() {
  echo "search-engine $START $1 $2" >"$LOCK"
  if [[ $1 == HARD ]]; then export SE_BG_WORK=0; else export SE_BG_WORK=1; fi
  echo "lock $1 $2 $(date -u +%FT%TZ)" >>"$LOGS/status.log"
  # Give waiting sessions time to see HARD and pause, then record the box.
  if [[ $1 == HARD && $CUR_MODE != HARD ]]; then
    sleep "$HARD_NOTICE_S"
    box | tee "$LOGS/box-hard-$(date +%H%M%S).log"
  fi
  CUR_MODE=$1
}
mode SOFT "${STEPS[*]}"
box | tee "$LOGS/box-start-$(date +%H%M).log"

kill_tree() {
  local pid=$1 child
  for child in $(pgrep -P "$pid"); do kill_tree "$child"; done
  kill "$pid" 2>/dev/null
}

# run NAME CMD...: runs CMD with its output in data/logs/night/NAME.log while
# sampling swap every 5 s. With WATCH=model (model steps) a rise of more than
# 1 GB over the start kills the step and latches MODELS_OK=0. Every step's
# gate readings are appended to gates.jsonl.
run() {
  local name=$1
  shift
  local kind=${WATCH:-plain}
  echo "== $name: $* ($(date -u +%T)Z)"
  local t0=$SECONDS swap0 free0 peak cur aborted=false
  swap0=$(swap_mb)
  free0=$(free_pct)
  peak=$swap0
  SE_SLOT_GATE=$(printf '{"step":"%s","kind":"%s","memory_free_pct_before":%s,"swap_mb_start":%s}' \
    "$name" "$kind" "${free0:-null}" "$swap0") "$@" >"$LOGS/$name.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 5
    cur=$(swap_mb)
    peak=$(awk -v a="$peak" -v b="$cur" 'BEGIN {print (b > a) ? b : a}')
    if [[ $kind == model ]] && awk -v c="$cur" -v s="$swap0" -v m="$MAX_SWAP_RISE_MB" 'BEGIN {exit !(c - s > m)}'; then
      echo "$name: swap rose from ${swap0} to ${cur} MB (> ${MAX_SWAP_RISE_MB} MB): aborting it and the remaining model steps" | tee -a "$LOGS/status.log"
      kill_tree "$pid"
      aborted=true
      MODELS_OK=0
      break
    fi
  done
  wait "$pid"
  local rc=$?
  local swap1
  swap1=$(swap_mb)
  echo "$name exit=$rc seconds=$((SECONDS - t0)) free_before=${free0}% swap_mb start=$swap0 peak=$peak end=$swap1 aborted=$aborted" |
    tee -a "$LOGS/status.log"
  printf '{"step":"%s","kind":"%s","exit":%s,"seconds":%s,"memory_free_pct_before":%s,"swap_mb_start":%s,"swap_mb_peak":%s,"swap_mb_end":%s,"aborted_swap_rise":%s,"finished_utc":"%s"}\n' \
    "$name" "$kind" "$rc" "$((SECONDS - t0))" "${free0:-null}" "$swap0" "$peak" "$swap1" "$aborted" "$(date -u +%FT%TZ)" >>"$LOGS/gates.jsonl"
  return 0
}

# A model step: the free-memory check, then run under the swap-rise watchdog.
run_model() {
  models_ok || return 0
  WATCH=model run "$@"
}

for step in "${STEPS[@]}"; do
  case $step in
    hnsw100k | hnsw1m | load | freshness) mode HARD "$step (timing)" ;;
    *) mode SOFT "$step" ;;
  esac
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
        --queries data/beir/scidocs/queries.jsonl --concurrency 1 8 32 --seconds 30 --out "${LOAD_OUT:-demo_load}"
      echo "load api rss: $(ps -axo rss=,command= | awk '/uvicorn .*port 8011/ && !/awk/ {print $1}' | sort -n | tail -1) KB" | tee -a "$LOGS/status.log"
      kill "$api"; wait "$api" 2>/dev/null ;;
    answer)
      ollama_up || continue
      # SE_LLM_BACKEND pins the free local model: default_llm would pick the
      # paid API if a key happened to be in the environment.
      run_model answer env SE_LLM_BACKEND=ollama "${PY[@]}" search_engine.bench.answer_eval \
        --n 200 --model "$QWEN" --out answer_eval_7b
      unload "$QWEN" ;;
    v2gen)
      ollama_up || continue
      run_model v2gen "${PY[@]}" search_engine.bench.answer_eval_v2 --generate --model "$QWEN"
      unload "$QWEN" ;;
    v2draft)
      # Draft (and for v2 verify) with the 7B model only; judged later.
      ollama_up || continue
      run_model v2draft_v1 "${PY[@]}" search_engine.bench.answer_eval_v2 --layer v1 --model "$QWEN" \
        --judge none --out answer_v2_eval_v1
      run_model v2draft_v2 "${PY[@]}" search_engine.bench.answer_eval_v2 --layer v2 --model "$QWEN" \
        --judge none --out answer_v2_eval_v2
      unload "$QWEN" ;;
    rejudge)
      # An independent judge (a different model family from the Qwen drafter
      # and verifier). Still a model judge, not a human label.
      ollama_up || continue
      models_ok || continue
      run llama_pull ollama pull "$LLAMA"
      for r in answer_v2_eval_v1 answer_v2_eval_v2; do
        run_model "judge_$r" "${PY[@]}" search_engine.bench.answer_eval_v2 --rejudge "$r" --judge "$LLAMA"
      done
      run_model judge_answer_eval_7b env SE_LLM_BACKEND=ollama "${PY[@]}" \
        search_engine.bench.answer_eval --rejudge eval/answers/judgements_answer_eval_7b.jsonl \
        --judge-model "$LLAMA" --out answer_eval_7b_judge_llama8b
      unload "$LLAMA" ;;
    splade)
      run_model splade_train "${PY[@]}" search_engine.bench.train_splade --steps 20000 --batch 32 \
        --max-hours 4 --out data/models/splade-distilbert
      run_model splade_eval "${PY[@]}" search_engine.bench.beir_splade \
        scifact nfcorpus fiqa arguana scidocs trec-covid --model data/models/splade-distilbert ;;
    rerank)
      for ds in scifact nfcorpus fiqa; do
        run_model "rerank_$ds" "${PY[@]}" search_engine.bench.finetune_reranker "$ds"
      done ;;
    ltr)
      run_model ltr "${PY[@]}" search_engine.bench.ltr_sim scifact --dense
      run_model ltr_nfcorpus "${PY[@]}" search_engine.bench.ltr_sim nfcorpus --dense ;;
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
# The gate readings of every step this slot ran, committed with the results.
uv run --no-sync python - "$LOGS/gates.jsonl" <<'PY'
import json, sys
from search_engine.bench.util import RESULTS_DIR
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
gate = {"min_memory_free_pct": 30, "max_swap_rise_mb": 1024, "steps": rows}
(RESULTS_DIR / "slot_gates.json").write_text(json.dumps(gate, indent=2) + "\n")
print(f"wrote {RESULTS_DIR / 'slot_gates.json'} ({len(rows)} steps)")
PY
echo "done; commit results through the README manifest, then rm $LOCK"
