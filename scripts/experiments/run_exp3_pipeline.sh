#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="$ROOT/scripts/experiments/run_exp3_ablation.py"
DATA_DIR="$ROOT/data_processed/finlex_sft/ablation"
LOG_DIR="$ROOT/outputs/ablation/exp3/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/exp3_pipeline_$(date -u +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$LOG_FILE") 2>&1

DATASET_STATS=(
  "$DATA_DIR/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft_no_oracle_stats.json"
  "$DATA_DIR/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft_core_stats.json"
  "$DATA_DIR/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft_refusal_only_stats.json"
  "$DATA_DIR/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft_temporal_only_stats.json"
)

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

datasets_ready() {
  local path
  for path in "${DATASET_STATS[@]}"; do
    if [[ ! -f "$path" ]]; then
      return 1
    fi
  done
  return 0
}

build_running() {
  pgrep -f "run_exp3_ablation.py build-datasets --execute" >/dev/null 2>&1 \
    || pgrep -f "build_retrieval_augmented_sft_dataset.py" >/dev/null 2>&1
}

wait_for_datasets() {
  local waited=0
  local interval=60
  while ! datasets_ready; do
    echo "[$(timestamp)] Waiting for exp3 dataset variants... elapsed=${waited}s"
    sleep "$interval"
    waited=$((waited + interval))
  done
  echo "[$(timestamp)] All exp3 dataset variants are ready."
}

echo "[$(timestamp)] Exp3 pipeline started."
echo "[$(timestamp)] Log file: $LOG_FILE"

if datasets_ready; then
  echo "[$(timestamp)] Dataset variants already exist."
elif build_running; then
  echo "[$(timestamp)] Dataset build already running in another process."
else
  echo "[$(timestamp)] Launching dataset build."
  python3 "$RUNNER" build-datasets --execute &
  BUILD_PID=$!
  echo "[$(timestamp)] Dataset build launched in background (pid=$BUILD_PID)."
fi

echo "[$(timestamp)] Running retrieval ablation for Base."
python3 "$RUNNER" run-retrieval --system base --execute

echo "[$(timestamp)] Running retrieval ablation for Finlex 20k."
python3 "$RUNNER" run-retrieval --system finlex20k --execute

if datasets_ready; then
  echo "[$(timestamp)] Dataset variants ready before training."
else
  echo "[$(timestamp)] Retrieval ablations finished; waiting for dataset variants before training."
  wait_for_datasets
fi

echo "[$(timestamp)] Training new RAG-SFT ablation variants."
python3 "$RUNNER" train-rag-sft --execute

echo "[$(timestamp)] Evaluating new RAG-SFT ablation variants."
python3 "$RUNNER" run-rag-sft --execute

echo "[$(timestamp)] Generating exp3 summary tables."
python3 "$RUNNER" summarize --execute

echo "[$(timestamp)] Exp3 pipeline completed successfully."
