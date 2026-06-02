#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG_DIR="$PROJECT_ROOT/outputs/logs/rag_v2_rerun"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
QUEUE_LOG="${QUEUE_LOG:-$LOG_DIR/rag_v2_rerun_queue_${RUN_ID}.log}"
LOCK_DIR="$LOG_DIR/.rag_v2_rerun_queue.lock"

EXP4_OUTPUT_DIR="$PROJECT_ROOT/outputs/checkpoints/exp4_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora"
EXP4_METRICS="$EXP4_OUTPUT_DIR/train_metrics.json"
EXP4_PATTERN="run_qwen35_9b_bf16_lora.py.*[e]xp4_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora"

mkdir -p "$LOG_DIR"

usage() {
  cat <<'EOF'
Usage:
  scripts/experiments/run_rag_v2_rerun_queue.sh [--from TASK]

Runs the RAG v2 rerun queue serially. If the exp4 adapter training is already
running, the queue waits for it and verifies train_metrics.json before moving on.

Tasks:
  wait_or_train_exp4
  train_exp3_rag_sft_variants
  eval_base_rag
  eval_finlex20k_rag
  eval_rag_sft_rag
  score_main_rag
  run_exp3_retrieval
  run_exp3_rag_sft_variants
  summarize_exp3
  stat_sig_final_testset
EOF
}

START_FROM="wait_or_train_exp4"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from)
      START_FROM="${2:?missing task after --from}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${RAG_V2_QUEUE_REDIRECTED:-}" ]]; then
  export RAG_V2_QUEUE_REDIRECTED=1
  exec > >(tee -a "$QUEUE_LOG") 2>&1
fi

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

log() {
  echo "[$(timestamp)] $*"
}

fail() {
  log "ERROR: $*"
  exit 1
}

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  fail "Another rerun queue appears to be active: $LOCK_DIR"
fi
trap 'rm -rf "$LOCK_DIR"' EXIT

cd "$PROJECT_ROOT"

export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$PROJECT_ROOT/../.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
if [[ ! -d "$PROJECT_ROOT/../.venv/lib/python3.12/site-packages/nvidia/cu13/lib" ]]; then
  export LD_LIBRARY_PATH="/home/user/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
fi

declare -a TASKS=(
  wait_or_train_exp4
  train_exp3_rag_sft_variants
  eval_base_rag
  eval_finlex20k_rag
  eval_rag_sft_rag
  score_main_rag
  run_exp3_retrieval
  run_exp3_rag_sft_variants
  summarize_exp3
  stat_sig_final_testset
)

task_exists() {
  local needle="$1"
  local task
  for task in "${TASKS[@]}"; do
    [[ "$task" == "$needle" ]] && return 0
  done
  return 1
}

should_run_task() {
  local task="$1"
  local seen_start=0
  local item
  for item in "${TASKS[@]}"; do
    [[ "$item" == "$START_FROM" ]] && seen_start=1
    [[ "$item" == "$task" && "$seen_start" -eq 1 ]] && return 0
  done
  return 1
}

run_task() {
  local name="$1"
  shift
  if ! should_run_task "$name"; then
    log "SKIP $name (--from $START_FROM)"
    return 0
  fi

  local task_log="$LOG_DIR/${name}_${RUN_ID}.log"
  log "START $name"
  log "LOG   $task_log"
  log "CMD   $*"

  set +e
  "$@" >"$task_log" 2>&1
  local status=$?
  set -e

  if [[ "$status" -ne 0 ]]; then
    log "FAILED $name (exit=$status). Last 80 log lines:"
    tail -n 80 "$task_log" || true
    exit "$status"
  fi

  log "DONE  $name"
}

run_bash_task() {
  local name="$1"
  local script="$2"
  run_task "$name" bash -lc "$script"
}

find_exp4_pids() {
  pgrep -f "$EXP4_PATTERN" || true
}

wait_for_existing_exp4() {
  local pids
  pids="$(find_exp4_pids | tr '\n' ' ')"
  if [[ -z "$pids" ]]; then
    return 1
  fi

  log "Detected existing exp4 training process(es): $pids"
  log "Waiting for exp4 training to finish before continuing."

  while [[ -n "$(find_exp4_pids | tr '\n' ' ')" ]]; do
    sleep 60
    log "Still waiting for exp4 training..."
  done

  [[ -f "$EXP4_METRICS" ]] || fail "exp4 process ended but $EXP4_METRICS was not created"
  log "Existing exp4 training completed: $EXP4_METRICS"
  return 0
}

train_exp4_if_needed() {
  if ! should_run_task "wait_or_train_exp4"; then
    log "SKIP wait_or_train_exp4 (--from $START_FROM)"
    return 0
  fi

  log "START wait_or_train_exp4"
  if wait_for_existing_exp4; then
    log "DONE  wait_or_train_exp4"
    return 0
  fi

  if [[ -f "$EXP4_METRICS" ]]; then
    log "exp4 train_metrics.json already exists; treating exp4 adapter as complete."
    log "DONE  wait_or_train_exp4"
    return 0
  fi

  log "No existing exp4 training found; launching exp4 training inside the queue."
  run_task wait_or_train_exp4 \
    python3 scripts/train/run_qwen35_9b_bf16_lora.py \
      --model-path models/Qwen3.5-9B \
      --train-jsonl data_processed/finlex_sft/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft.jsonl \
      --output-dir outputs/checkpoints/exp4_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora \
      --max-length 4128 --num-train-epochs 1.0 --batch-size 1 --grad-accum 8 \
      --learning-rate 2e-4 --warmup-ratio 0.03 --weight-decay 0.0 \
      --logging-steps 5 --save-strategy steps --save-steps 250 --save-total-limit 3 \
      --seed 42 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05
}

if ! task_exists "$START_FROM"; then
  usage >&2
  fail "Unknown --from task: $START_FROM"
fi

log "RAG v2 rerun queue started."
log "Project: $PROJECT_ROOT"
log "Queue log: $QUEUE_LOG"
log "Run id: $RUN_ID"
log "Start from: $START_FROM"

train_exp4_if_needed

run_task train_exp3_rag_sft_variants \
  python3 scripts/experiments/run_exp3_ablation.py train-rag-sft --execute

run_task eval_base_rag \
  python3 scripts/eval/eval_final_testset_rag.py \
    --model-path models/Qwen3.5-9B \
    --chunks-jsonl data_processed/finlex_chunks/finlex_rag_chunks_v2.jsonl \
    --testset-jsonl data_processed/testset/final_testset_slots.jsonl \
    --output-jsonl outputs/predictions/final_testset_qwen35_9b_base_rag_full.jsonl \
    --retrieval-preset hybrid_full

run_task eval_finlex20k_rag \
  python3 scripts/eval/eval_final_testset_rag.py \
    --model-path models/Qwen3.5-9B \
    --adapter-path outputs/checkpoints/exp2_qwen35_9b_finlex_instruct_20k_bf16_lora \
    --chunks-jsonl data_processed/finlex_chunks/finlex_rag_chunks_v2.jsonl \
    --testset-jsonl data_processed/testset/final_testset_slots.jsonl \
    --output-jsonl outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_rag_full.jsonl \
    --retrieval-preset hybrid_full

run_task eval_rag_sft_rag \
  python3 scripts/eval/eval_final_testset_rag.py \
    --model-path models/Qwen3.5-9B \
    --adapter-path outputs/checkpoints/exp4_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora \
    --chunks-jsonl data_processed/finlex_chunks/finlex_rag_chunks_v2.jsonl \
    --testset-jsonl data_processed/testset/final_testset_slots.jsonl \
    --output-jsonl outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora_rag_full.jsonl \
    --retrieval-preset hybrid_full

run_bash_task score_main_rag '
set -euo pipefail
for pred in \
  outputs/predictions/final_testset_qwen35_9b_base_rag_full.jsonl \
  outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_rag_full.jsonl \
  outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora_rag_full.jsonl
do
  python3 scripts/eval/score_final_testset_auto.py \
    --testset-jsonl data_processed/testset/final_testset_slots.jsonl \
    --predictions-jsonl "$pred" \
    --output-dir outputs/tables
done
'

run_bash_task run_exp3_retrieval '
set -euo pipefail
python3 scripts/experiments/run_exp3_ablation.py run-retrieval --system base --execute
python3 scripts/experiments/run_exp3_ablation.py run-retrieval --system finlex20k --execute
'

run_task run_exp3_rag_sft_variants \
  python3 scripts/experiments/run_exp3_ablation.py run-rag-sft \
    --system rag_sft_no_oracle_rag \
    --system rag_sft_core_rag \
    --system rag_sft_refusal_only_rag \
    --system rag_sft_temporal_only_rag \
    --execute

run_task summarize_exp3 \
  python3 scripts/experiments/run_exp3_ablation.py summarize --execute

run_task stat_sig_final_testset \
  python3 scripts/eval/stat_sig_final_testset.py \
    --system base=outputs/tables/final_testset_qwen35_9b_base_full_auto_eval_items.jsonl \
    --system base_rag=outputs/tables/final_testset_qwen35_9b_base_rag_full_auto_eval_items.jsonl \
    --system lawinstruct_sft=outputs/tables/final_testset_qwen35_9b_lawinstruct_sft_bf16_lora_full_auto_eval_items.jsonl \
    --system lawinstruct_finlex=outputs/tables/final_testset_qwen35_9b_lawinstruct_plus_finlex_sft_bf16_lora_full_auto_eval_items.jsonl \
    --system finlex_5k=outputs/tables/final_testset_qwen35_9b_finlex_instruct_5k_bf16_lora_full_auto_eval_items.jsonl \
    --system finlex_20k=outputs/tables/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_full_auto_eval_items.jsonl \
    --system finlex_20k_rag=outputs/tables/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_rag_full_auto_eval_items.jsonl \
    --system rag_sft_rag=outputs/tables/final_testset_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora_rag_full_auto_eval_items.jsonl \
    --output-dir outputs/tables/stat_sig

log "RAG v2 rerun queue completed successfully."
