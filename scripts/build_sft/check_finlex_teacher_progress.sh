#!/usr/bin/env bash
set -euo pipefail

PREFIX="${1:-data_processed/finlex_sft/finlex_instruct_v1_teacher_pilot1k_train}"

resolve_paths() {
  local prefix="$1"
  local requests_jsonl=""
  local raw_jsonl=""
  local generated_jsonl=""

  if [[ -f "${prefix}_requests.jsonl" ]]; then
    requests_jsonl="${prefix}_requests.jsonl"
    raw_jsonl="${prefix}_raw.jsonl"
    generated_jsonl="${prefix}_generated.jsonl"
  elif [[ -f "${prefix}_train_requests.jsonl" ]]; then
    requests_jsonl="${prefix}_train_requests.jsonl"
    raw_jsonl="${prefix}_train_raw.jsonl"
    generated_jsonl="${prefix}_train_generated.jsonl"
  elif [[ -f "${prefix}_val_requests.jsonl" ]]; then
    requests_jsonl="${prefix}_val_requests.jsonl"
    raw_jsonl="${prefix}_val_raw.jsonl"
    generated_jsonl="${prefix}_val_generated.jsonl"
  else
    return 1
  fi

  printf '%s\n%s\n%s\n' "${requests_jsonl}" "${raw_jsonl}" "${generated_jsonl}"
}

if ! mapfile -t RESOLVED_PATHS < <(resolve_paths "${PREFIX}"); then
  echo "Prefix: ${PREFIX}"
  echo
  echo "Error: could not resolve matching requests/raw/generated files for this prefix."
  echo "Tried:"
  echo "  ${PREFIX}_requests.jsonl"
  echo "  ${PREFIX}_train_requests.jsonl"
  echo "  ${PREFIX}_val_requests.jsonl"
  exit 1
fi

REQUESTS_JSONL="${RESOLVED_PATHS[0]}"
RAW_JSONL="${RESOLVED_PATHS[1]}"
GENERATED_JSONL="${RESOLVED_PATHS[2]}"

echo "Prefix: ${PREFIX}"
echo "Resolved:"
echo "  requests  : ${REQUESTS_JSONL}"
echo "  raw       : ${RAW_JSONL}"
echo "  generated : ${GENERATED_JSONL}"
echo

echo "Process:"
if command -v rg >/dev/null 2>&1; then
  ps -ef | rg 'generate_finlex_instruct_v1_teacher.py' || true
else
  ps -ef | grep -E 'generate_finlex_instruct_v1_teacher.py' | grep -v grep || true
fi
echo

python - <<'PY' "${REQUESTS_JSONL}" "${RAW_JSONL}" "${GENERATED_JSONL}"
import json
import sys
from pathlib import Path

requests_path = Path(sys.argv[1])
raw_path = Path(sys.argv[2])
generated_path = Path(sys.argv[3])

def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return sum(1 for _ in handle)

def tail_jsonl(path: Path, limit: int = 3) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        rows = handle.readlines()[-limit:]
    out = []
    for row in rows:
        row = row.strip()
        if not row:
            continue
        try:
            out.append(json.loads(row))
        except json.JSONDecodeError:
            out.append({"raw_line": row[:300]})
    return out

total = count_lines(requests_path)
processed = count_lines(raw_path)
accepted = count_lines(generated_path)
rejected = max(processed - accepted, 0)
progress = (processed / total * 100) if total else 0.0

print("Counts:")
print(f"  total_requests : {total}")
print(f"  processed      : {processed}")
print(f"  accepted       : {accepted}")
print(f"  rejected       : {rejected}")
print(f"  progress       : {progress:.2f}%")

print()
print("Latest raw rows:")
for row in tail_jsonl(raw_path, limit=3):
    if "request_id" in row:
        print(f"  {row['request_id']} | {row.get('status','')} | {row.get('reason','')}")
    else:
        print(f"  {row.get('raw_line','')}")

print()
print("Latest generated rows:")
for row in tail_jsonl(generated_path, limit=2):
    if "id" in row:
        print(f"  {row['id']} | {row.get('question_type','')} | {row.get('request_kind','')}")
    else:
        print(f"  {row.get('raw_line','')}")
PY
