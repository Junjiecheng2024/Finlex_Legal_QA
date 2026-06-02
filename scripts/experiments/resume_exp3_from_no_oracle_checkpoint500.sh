#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="/home/user/.venv/bin/python3"
RUNNER="$ROOT/scripts/experiments/run_exp3_ablation.py"
TRAINER="$ROOT/scripts/train/run_qwen35_9b_bf16_lora.py"

NO_ORACLE_OUT="$ROOT/outputs/ablation/exp3/checkpoints/exp3_qwen35_9b_finlex_instruct_20k_rag_sft_no_oracle_bf16_lora"
NO_ORACLE_CKPT="$NO_ORACLE_OUT/checkpoint-500"
LOG_DIR="$ROOT/outputs/ablation/exp3/logs"
LOG_FILE="${1:-$LOG_DIR/exp3_resume_$(date -u +%Y%m%d_%H%M%S).log}"

mkdir -p "$LOG_DIR"
exec >> "$LOG_FILE" 2>&1

timestamp() {
  date -u +"%Y-%m-%d %H:%M:%S UTC"
}

trap 'status=$?; echo "[$(timestamp)] ERROR: command failed at line $LINENO with exit status $status"; exit "$status"' ERR

echo "[$(timestamp)] Exp3 resume pipeline started."
echo "[$(timestamp)] Log file: $LOG_FILE"

if [[ ! -d "$NO_ORACLE_CKPT" ]]; then
  echo "[$(timestamp)] ERROR: missing resume checkpoint: $NO_ORACLE_CKPT"
  exit 1
fi

echo "[$(timestamp)] Resuming no_oracle training from checkpoint-500."
"$PY" "$TRAINER" \
  --model-path "$ROOT/models/Qwen3.5-9B" \
  --train-jsonl "$ROOT/data_processed/finlex_sft/ablation/finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft_no_oracle.jsonl" \
  --output-dir "$NO_ORACLE_OUT" \
  --max-length 4128 \
  --num-train-epochs 1.0 \
  --batch-size 1 \
  --grad-accum 8 \
  --learning-rate 0.0002 \
  --warmup-ratio 0.03 \
  --weight-decay 0.0 \
  --logging-steps 5 \
  --save-strategy steps \
  --save-steps 250 \
  --save-total-limit 3 \
  --seed 42 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --resume-from-checkpoint "$NO_ORACLE_CKPT"

echo "[$(timestamp)] no_oracle training finished. Continuing remaining RAG-SFT ablation trainings."
"$PY" "$RUNNER" train-rag-sft \
  --system rag_sft_core_rag \
  --system rag_sft_refusal_only_rag \
  --system rag_sft_temporal_only_rag \
  --execute

echo "[$(timestamp)] RAG-SFT ablation trainings finished. Running RAG-SFT evals and scoring."
"$PY" "$RUNNER" run-rag-sft \
  --system rag_sft_no_oracle_rag \
  --system rag_sft_core_rag \
  --system rag_sft_refusal_only_rag \
  --system rag_sft_temporal_only_rag \
  --execute

echo "[$(timestamp)] Generating exp3 summary tables."
"$PY" "$RUNNER" summarize --execute

echo "[$(timestamp)] Exp3 resume pipeline completed successfully."
