#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-finlex_teacher_train20k}"
REQUESTS_JSONL="${2:-data_processed/finlex_sft/finlex_instruct_v1_teacher_train20k_train_requests.jsonl}"
OUTPUT_PREFIX="${3:-finlex_instruct_v1_teacher_train20k}"
OUTPUT_DIR="${4:-data_processed/finlex_sft}"
PYTHON_BIN="${5:-/home/user/.venv/bin/python}"
OPENAI_MODEL="${6:-gpt-4o}"
LOG_PATH="${OUTPUT_DIR}/${OUTPUT_PREFIX}.screen.log"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Error: OPENAI_API_KEY is required for GPT-4o teacher generation."
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python"
fi

if screen -list | grep -q "\.${SESSION_NAME}[[:space:]]"; then
  echo "Screen session already exists: ${SESSION_NAME}"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

screen -dmS "${SESSION_NAME}" bash -lc "
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" && \
${PYTHON_BIN} -u scripts/build_sft/generate_finlex_instruct_v1_teacher.py \
  --mode generate \
  --requests-jsonl ${REQUESTS_JSONL} \
  --openai-model ${OPENAI_MODEL} \
  --output-dir ${OUTPUT_DIR} \
  --output-prefix ${OUTPUT_PREFIX} \
  --batch-size 1 \
  --resume \
  2>&1 | tee -a ${LOG_PATH}
"

echo "Started screen session: ${SESSION_NAME}"
echo "Requests: ${REQUESTS_JSONL}"
echo "Log: ${LOG_PATH}"
echo "Python: ${PYTHON_BIN}"
echo "OpenAI model: ${OPENAI_MODEL}"
echo
echo "Useful commands:"
echo "  screen -ls"
echo "  screen -r ${SESSION_NAME}"
echo "  screen -S ${SESSION_NAME} -X quit"
