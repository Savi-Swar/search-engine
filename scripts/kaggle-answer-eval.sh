#!/usr/bin/env bash
# Run a model job on a free Kaggle T4. KIND picks the kernel:
#   KIND=answer (default)  the 200-question answer eval (scripts/kaggle_answer_eval.py)
#   KIND=judge             both judges against public human labels
#                          (scripts/kaggle_judge_validation.py)
#   KIND=judge2            the 7B judge against SciFact and full ExpertQA labels
#                          (same script, JUDGE_SET=closer)
#   KIND=judge3            both judges on constructed in-domain negatives
#                          (same script, JUDGE_SET=negatives)
#   KIND=splade            train SPLADE, then BEIR on the smaller datasets
#                          (scripts/kaggle_splade.py; the model lands in
#                          data/models/splade-<base>-kaggle on fetch). BASE (a
#                          pinned repo, default DistilBERT), LAMBDA_Q, LAMBDA_D
#                          set the base and the FLOPS weights. RESUME=1 with
#                          DATASET=owner/slug (a private dataset holding a
#                          checkpoint with train_state.pt) continues a run.
#   KIND=splade-ref        a published SPLADE checkpoint through the same BEIR
#                          pipeline (scripts/kaggle_splade_reference.py)
#   KIND=splade-eval       a trained SPLADE checkpoint, attached as the private
#                          Kaggle dataset DATASET (owner/slug), evaluated with no
#                          training (scripts/kaggle_splade_eval.py); SLICES="..."
#                          runs bench/splade_slices.py with those arguments.
#
#   KIND=rerank-ft         fine-tune the cross-encoder reranker on the BEIR
#                          train split of every dataset in EVAL
#                          (scripts/kaggle_reranker.py); EPOCHS, MAX_TRAIN_S,
#                          POS_IN_POOL=1 (train on in-pool positives only).
#                          Fetch puts the models in data/models/reranker-<d>.
#
#                          SHARD=I/N encodes slice I of N of one dataset's
#                          documents and saves vectors (bench/beir_splade.py
#                          --shard); fetch puts them in data/splade_shards/.
#
#   KIND=answer-v2         answer layer v2's 1,000-question evaluation, one session
#                          per PHASE (scripts/kaggle_answer_v2.py): PHASE=questions
#                          generates and freezes the questions; PHASE=answers drafts
#                          v1 and v2; PHASE=judges drafts the planner-off ablation
#                          and runs both judges. Each output is committed before
#                          the next phase is pushed; the negatives are built from
#                          the committed answers on a GitHub runner, not on Kaggle.
#
#   scripts/kaggle-answer-eval.sh push [SHA]   # SHA must be on GitHub; default origin/main
#   CPU=1 scripts/kaggle-answer-eval.sh push   # a CPU machine instead of the T4
#                                              # (splade-ref, splade-eval, rerank-ft)
#   scripts/kaggle-answer-eval.sh status
#   scripts/kaggle-answer-eval.sh fetch        # kernel output -> results/ and eval/answers/
#
# Uses the kaggle CLI with the token in ~/.kaggle (never copied anywhere). The
# kernel is private, GPU (T4) + internet, on the free tier: nothing here costs
# money. Models and digests come from src/search_engine/pins.py.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_SLUG=${KAGGLE_USER:-saviturswarup1}
KIND=${KIND:-answer}
case "$KIND" in
  answer) SLUG=search-engine-answer-eval SCRIPT=scripts/kaggle_answer_eval.py ;;
  judge) SLUG=search-engine-judge-validation SCRIPT=scripts/kaggle_judge_validation.py SET=public ;;
  judge2) SLUG=search-engine-judge-closer SCRIPT=scripts/kaggle_judge_validation.py SET=closer ;;
  judge3) SLUG=search-engine-judge-negatives SCRIPT=scripts/kaggle_judge_validation.py SET=negatives ;;
  splade) SLUG=search-engine-splade SCRIPT=scripts/kaggle_splade.py ;;
  splade-ref) SLUG=search-engine-splade-reference SCRIPT=scripts/kaggle_splade_reference.py ;;
  splade-eval) SLUG=search-engine-splade-eval SCRIPT=scripts/kaggle_splade_eval.py ;;
  rerank-ft) SLUG=search-engine-reranker SCRIPT=scripts/kaggle_reranker.py ;;
  rerank13)
    [[ ${PHASE:-} == rehearse || ${PHASE:-} == train || ${PHASE:-} == big || ${PHASE:-} == xlprobe ]] ||
      { echo "KIND=rerank13 needs PHASE=rehearse, PHASE=train, PHASE=big or PHASE=xlprobe" >&2; exit 2; }
    SLUG=search-engine-rerank13-$PHASE SCRIPT=scripts/kaggle_rerank13.py
    ;;
  answer-v2)
    [[ ${PHASE:-} == questions || ${PHASE:-} == answers || ${PHASE:-} == judges ]] ||
      { echo "KIND=answer-v2 needs PHASE=questions, PHASE=answers or PHASE=judges" >&2; exit 2; }
    SLUG=search-engine-answer-v2-$PHASE SCRIPT=scripts/kaggle_answer_v2.py
    ;;
  *) echo "KIND must be answer, judge, judge2, judge3, splade, splade-ref, splade-eval, rerank-ft, rerank13 or answer-v2" >&2; exit 2 ;;
esac
# SUFFIX names a separate kernel of the same kind (search-engine-splade-eval-<SUFFIX>),
# so shards of one evaluation can run side by side.
SLUG=$SLUG${SUFFIX:+-$SUFFIX}
KERNEL="$USER_SLUG/$SLUG"

pin() { uv run --no-sync python -c "from search_engine.pins import $1; print($1['$2'])"; }

case "${1:-}" in
  push)
    SHA=${2:-$(git rev-parse origin/main)}
    git fetch -q origin
    [[ -n $(git branch -r --contains "$SHA") ]] || { echo "$SHA is not on GitHub; push it first" >&2; exit 1; }
    git cat-file -e "$SHA:src/search_engine/pins.py" ||
      { echo "$SHA: no pins.py" >&2; exit 1; }
    if [[ ${CPU:-0} == 1 && $KIND != splade-ref && $KIND != splade-eval && $KIND != rerank-ft ]]; then
      echo "CPU=1 is only for KIND=splade-ref, splade-eval and rerank-ft" >&2
      exit 2
    fi
    SOURCES=""
    if [[ $KIND == splade-eval ]]; then
      [[ -n ${DATASET:-} ]] || { echo "KIND=splade-eval needs DATASET=owner/slug" >&2; exit 2; }
      SOURCES="\"$DATASET\""
    fi
    KSOURCES=""
    if [[ $KIND == rerank13 ]]; then
      if [[ $PHASE != xlprobe ]]; then
        [[ -n ${DATASET:-} ]] || { echo "KIND=rerank13 needs DATASET=owner/slug (the SPLADE model)" >&2; exit 2; }
        SOURCES="\"$DATASET\""
      fi
      if [[ $PHASE == big ]]; then
        [[ -n ${RERANKER_KERNEL:-} ]] || { echo "PHASE=big needs RERANKER_KERNEL=owner/slug" >&2; exit 2; }
        KSOURCES="\"$RERANKER_KERNEL\""
      fi
      if [[ $PHASE == xlprobe ]]; then
        # unscored, but never without a named base or a self-stop cap
        [[ -n ${BASE:-} ]] || { echo "PHASE=xlprobe needs BASE=<pinned repo>" >&2; exit 2; }
        [[ ${CAP_S:-0} -gt 0 ]] || { echo "PHASE=xlprobe needs CAP_S > 0" >&2; exit 2; }
      elif [[ $PHASE != rehearse ]]; then
        # a scored session must be the prediction's session, with its cap
        [[ ${SESSION:-} =~ ^[ABC]$ ]] || { echo "PHASE=$PHASE needs SESSION=A, B or C (results/rerank13_prediction.json)" >&2; exit 2; }
        PLAN=$(mktemp -d "${TMPDIR:-/tmp}/rerank13-plan.XXXXXX")
        git show "$SHA:results/rerank13_prediction.json" >"$PLAN/prediction.json" ||
          { echo "$SHA has no results/rerank13_prediction.json" >&2; exit 1; }
        ADDENDUM=()
        if git cat-file -e "$SHA:results/rerank13_prediction_addendum.json" 2>/dev/null; then
          git show "$SHA:results/rerank13_prediction_addendum.json" >"$PLAN/addendum.json"
          ADDENDUM=("$PLAN/addendum.json")
        fi
        CAP_S=$(uv run --no-sync python -m search_engine.bench.rerank13_score session "$SESSION" \
          "$PLAN/prediction.json" ${ADDENDUM[@]+"${ADDENDUM[@]}"} --phase "$PHASE" --eval "${EVAL:-}" \
          --result "${RESULT:-}" --kernel "$KERNEL" --steps "${STEPS:-0}" --slices="${SLICES:-}" \
          ${CAP_S:+--cap "$CAP_S"}) || exit 2
        echo "session $SESSION: CAP_S $CAP_S from the plan at $SHA"
      fi
    fi
    if [[ $KIND == splade && -n ${RESUME:-} ]]; then
      [[ -n ${DATASET:-} ]] || { echo "RESUME=1 needs DATASET=owner/slug" >&2; exit 2; }
      SOURCES="\"$DATASET\""
    fi
    if [[ ${CPU:-0} == 1 ]]; then GPU=false SHAPE=""; else GPU=true SHAPE='"machine_shape": "NvidiaTeslaT4",'; fi
    if [[ -n ${BASE:-} ]]; then
      uv run --no-sync python -c "import sys; from search_engine.pins import revision_for as r; sys.exit(r('$BASE') is None)" ||
        { echo "BASE=$BASE is not a pinned repo (search_engine/pins.py)" >&2; exit 2; }
    fi
    DIR=$(mktemp -d "${TMPDIR:-/tmp}/kaggle-answer-eval.XXXXXX")
    sed -e "s/__SHA__/$SHA/" -e "s/__QWEN__/$(pin OLLAMA_ANSWER model)/" \
      -e "s/__QWEN_DIGEST__/$(pin OLLAMA_ANSWER digest)/" -e "s/__LLAMA__/$(pin OLLAMA_JUDGE model)/" \
      -e "s/__LLAMA_DIGEST__/$(pin OLLAMA_JUDGE digest)/" -e "s/__JUDGE_SET__/${SET:-public}/" \
      -e "s|__BASE__|${BASE:-$(pin DISTILBERT repo)}|" -e "s/__LAMBDA_Q__/${LAMBDA_Q:-5e-4}/" \
      -e "s/__LAMBDA_D__/${LAMBDA_D:-3e-4}/" -e "s/__STEPS__/${STEPS:-0}/" \
      -e "s/__D_LEN__/${D_LEN:-0}/" -e "s/__GRAD_CKPT__/${GRAD_CKPT:-0}/" -e "s/__RESUME__/${RESUME:-}/" \
      -e "s/__TRAIN_HOURS__/${TRAIN_HOURS:-7.0}/" -e "s/__NOCAP__/${NOCAP:-1}/" \
      -e "s/__EVAL__/${EVAL:-scifact nfcorpus}/" -e "s/__Q_LENS__/${Q_LENS:-64}/" \
      -e "s/__MAX_LENS__/${MAX_LENS:-256}/" -e "s/__RESULT__/${RESULT:-beir_splade_eval}/" \
      -e "s/__TRAIN_JSON__/${TRAIN_JSON:-splade_train}/" -e "s|__SHARD__|${SHARD:-}|" -e "s|__SLICES__|${SLICES:-}|" \
      -e "s/__EPOCHS__/${EPOCHS:-2}/" -e "s/__MAX_TRAIN_S__/${MAX_TRAIN_S:-0}/" \
      -e "s/__POS_IN_POOL__/${POS_IN_POOL:-0}/" -e "s/__V2_PHASE__/${PHASE:-}/" -e "s/__CAP_S__/${CAP_S:-0}/" \
      "$SCRIPT" >"$DIR/run.py"
    grep -q "__[A-Z_]*__\"" "$DIR/run.py" && { echo "unfilled placeholder in run.py" >&2; exit 1; }
    cat >"$DIR/kernel-metadata.json" <<EOF
{
  "id": "$KERNEL",
  "title": "$SLUG",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": $GPU,
  "enable_internet": true,
  $SHAPE
  "dataset_sources": [$SOURCES],
  "kernel_sources": [$KSOURCES],
  "competition_sources": [],
  "model_sources": []
}
EOF
    # The CLI exits 0 even when Kaggle refuses the push (e.g. "Maximum batch
    # GPU session count of 2 reached"), so check what it printed.
    OUT=$(kaggle kernels push -p "$DIR" 2>&1) || true
    echo "$OUT"
    if grep -qi "error" <<<"$OUT"; then
      echo "push of $KERNEL refused" >&2
      exit 1
    fi
    echo "pushed $KERNEL at $SHA ($DIR)"
    ;;
  status)
    kaggle kernels status "$KERNEL"
    ;;
  fetch)
    DIR=$(mktemp -d "${TMPDIR:-/tmp}/kaggle-answer-eval-out.XXXXXX")
    kaggle kernels output "$KERNEL" -p "$DIR" >/dev/null
    find "$DIR" -maxdepth 2 -type f | sort
    for f in "$DIR"/out/answer_eval_7b*.json "$DIR"/answer_eval_7b*.json \
      "$DIR"/out/judge_validation_*.json "$DIR"/out/judge_negatives_*.json \
      "$DIR"/out/splade_train.json "$DIR"/out/beir_splade.json \
      "$DIR"/out/beir_splade_*.json "$DIR"/out/reranker_finetune.json; do
      [[ -f $f ]] && cp "$f" results/
    done
    for f in "$DIR"/out/*.npz; do
      [[ -f $f ]] || continue
      mkdir -p data/splade_shards
      cp "$f" data/splade_shards/
    done
    for f in "$DIR"/out/judgements_answer_eval_7b*.jsonl "$DIR"/judgements_answer_eval_7b*.jsonl; do
      [[ -f $f ]] && cp "$f" eval/answers/
    done
    # answer-v2: new question sets, generation record and frozen inputs; answers.
    for f in "$DIR"/out/questions_single_new.jsonl "$DIR"/out/questions_multihop.jsonl \
      "$DIR"/out/questions_out_of_corpus.jsonl "$DIR"/out/generation_answer_v2.json \
      "$DIR"/out/inputs_answer_v2.json.gz; do
      [[ -f $f ]] && cp "$f" eval/answers/
    done
    # By name: the kernel's output must never overwrite results/answer_v2_1000_prediction.json.
    for f in "$DIR"/out/answer_v2_1000_v2_single.json "$DIR"/out/answer_v2_1000_v2_rest.json \
      "$DIR"/out/answer_v2_1000_v1.json "$DIR"/out/answer_v2_1000_v2_noplan_single.json \
      "$DIR"/out/answer_v2_1000_v2_noplan_drafts.json "$DIR"/out/answer_v2_1000_judged_qwen7b.json \
      "$DIR"/out/answer_v2_1000_judged_llama8b.json; do
      [[ -f $f ]] && cp "$f" results/
    done
    for m in "$DIR"/out/reranker-*/; do
      [[ -d $m ]] || continue
      mkdir -p data/models
      rm -rf "data/models/$(basename "$m")"
      cp -R "$m" "data/models/$(basename "$m")"
    done
    for m in "$DIR"/out/splade-*/; do
      [[ -d $m ]] || continue
      mkdir -p data/models
      rm -rf "data/models/$(basename "$m")-kaggle"
      cp -R "$m" "data/models/$(basename "$m")-kaggle"
    done
    echo "copied results from $DIR"
    ;;
  *)
    echo "usage: $0 push [SHA] | status | fetch" >&2
    exit 2
    ;;
esac
