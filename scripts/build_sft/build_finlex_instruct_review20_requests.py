#!/usr/bin/env python3
"""Build a balanced 20-request review slice for Finlex-Instruct v1 teacher generation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "data_processed" / "finlex_sft" / "finlex_instruct_v1_teacher_train_requests.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data_processed" / "finlex_sft" / "finlex_instruct_v1_teacher_review20_train_requests.jsonl"
DEFAULT_STATS = REPO_ROOT / "data_processed" / "finlex_sft" / "finlex_instruct_v1_teacher_review20_train_requests_stats.json"

DOMAINS = ("employment", "housing", "welfare")
TASKS = (
    "fact_definition",
    "statute_localization",
    "grounded_answer",
    "scenario_application",
    "temporal_sensitivity",
)

# Base coverage is 1 request per domain-task combination (=15).
# These 5 extras bring every task to 4 examples while keeping domain counts near-balanced (7/7/6).
EXTRA_PLAN = {
    "fact_definition": "employment",
    "statute_localization": "housing",
    "grounded_answer": "welfare",
    "scenario_application": "employment",
    "temporal_sensitivity": "housing",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    rows = load_jsonl(DEFAULT_INPUT)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["domain"], row["task_type"])].append(row)

    selected = []
    used_ids = set()

    for task in TASKS:
        for domain in DOMAINS:
            record = grouped[(domain, task)][0]
            selected.append(record)
            used_ids.add(record["request_id"])

    for task in TASKS:
        domain = EXTRA_PLAN[task]
        for candidate in grouped[(domain, task)]:
            if candidate["request_id"] not in used_ids:
                selected.append(candidate)
                used_ids.add(candidate["request_id"])
                break

    selected.sort(key=lambda row: (TASKS.index(row["task_type"]), DOMAINS.index(row["domain"]), row["request_id"]))

    write_jsonl(DEFAULT_OUTPUT, selected)

    stats = {
        "requests": len(selected),
        "domains": dict(sorted(Counter(row["domain"] for row in selected).items())),
        "tasks": dict(sorted(Counter(row["task_type"] for row in selected).items())),
        "domain_task": {
            f"{domain}::{task}": sum(
                1 for row in selected if row["domain"] == domain and row["task_type"] == task
            )
            for task in TASKS
            for domain in DOMAINS
        },
        "extra_plan": EXTRA_PLAN,
        "request_ids": [row["request_id"] for row in selected],
    }
    DEFAULT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"requests": str(DEFAULT_OUTPUT), "stats": str(DEFAULT_STATS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
