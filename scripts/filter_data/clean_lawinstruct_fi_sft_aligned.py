#!/usr/bin/env python3
"""Clean the task-aligned Finnish LawInstruct subset."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

MIN_INSTRUCTION_CHARS = 40
MIN_PROMPT_CHARS = 3000
MIN_ANSWER_CHARS = 1500
MAX_PROMPT_CHARS = 500000

SUMMARY_HEADER_LINES = {
    "TIIVISTELMÄ ASIAKIRJASTA:",
    "TIIVISTELMÄ ASIAKIRJOISTA:",
}

WEBPAGE_BOILERPLATE_PATTERNS = (
    "Skip to main content",
    "Access to European Union law",
    "The requested document does not exist.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clean the Finnish LawInstruct SFT-aligned subset by removing "
            "malformed rows, non-Finnish contamination, and extreme outliers."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "data_processed/"
            "lawinstruct_fi_sft_aligned/lawinstruct_fi_sft_aligned.jsonl"
        ),
        help="Input JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data_processed/"
            "lawinstruct_fi_sft_aligned_cleaned"
        ),
        help="Directory for cleaned JSONL and stats.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    normalized_lines: list[str] = []
    prev_blank = False
    for line in lines:
        blank = not line
        if blank and prev_blank:
            continue
        normalized_lines.append(line)
        prev_blank = blank
    return "\n".join(normalized_lines).strip()


def normalize_answer(answer: str) -> tuple[str, dict[str, int]]:
    answer = normalize_text(answer)
    lines = [line.strip() for line in answer.split("\n") if line.strip()]

    operations = {
        "leading_duplicate_title_removed": 0,
        "summary_header_removed": 0,
    }

    if len(lines) >= 2 and lines[0] == lines[1]:
        del lines[1]
        operations["leading_duplicate_title_removed"] = 1

    cleaned_lines: list[str] = []
    for line in lines:
        if line in SUMMARY_HEADER_LINES:
            operations["summary_header_removed"] += 1
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip(), operations


def safe_detect(text: str) -> str:
    try:
        return detect(text)
    except LangDetectException:
        return "error"


def looks_like_webpage_boilerplate(record: dict) -> bool:
    prompt = record.get("prompt", "") or ""
    answer = record.get("answer", "") or ""
    return any(pattern in prompt or pattern in answer for pattern in WEBPAGE_BOILERPLATE_PATTERNS)


def record_key(record: dict) -> str:
    payload = "\n<SEP>\n".join(
        [
            record.get("instruction", "") or "",
            record.get("prompt", "") or "",
            record.get("answer", "") or "",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def update_stats(
    record: dict,
    counters: dict[str, Counter],
    totals: dict[str, int],
    examples: list[dict],
) -> None:
    totals["num_records"] += 1
    totals["instruction_chars"] += len(record.get("instruction", "") or "")
    totals["prompt_chars"] += len(record.get("prompt", "") or "")
    totals["answer_chars"] += len(record.get("answer", "") or "")

    for key in ["dataset_name", "subset_name", "task_type", "jurisdiction", "source_file"]:
        counters[key][record.get(key, "") or ""] += 1

    if len(examples) < 5:
        examples.append(
            {
                "instruction_preview": (record.get("instruction", "") or "")[:180],
                "prompt_preview": (record.get("prompt", "") or "")[:180],
                "answer_preview": (record.get("answer", "") or "")[:180],
                "source_file": record.get("source_file", ""),
            }
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = args.output_dir / "lawinstruct_fi_sft_aligned_cleaned.jsonl"
    output_stats = args.output_dir / "lawinstruct_fi_sft_aligned_cleaned_stats.json"

    seen = set()
    drop_reasons = Counter()
    counters = {
        "dataset_name": Counter(),
        "subset_name": Counter(),
        "task_type": Counter(),
        "jurisdiction": Counter(),
        "source_file": Counter(),
    }
    totals = {
        "num_records": 0,
        "instruction_chars": 0,
        "prompt_chars": 0,
        "answer_chars": 0,
    }
    normalization_counts = Counter()
    kept_examples: list[dict] = []
    dropped_examples: list[dict] = []
    input_records = 0

    with args.input_jsonl.open("r", encoding="utf-8") as in_f, output_jsonl.open(
        "w", encoding="utf-8"
    ) as out_f:
        for line_number, line in enumerate(in_f, start=1):
            input_records += 1
            record = json.loads(line)

            record["instruction"] = normalize_text(record.get("instruction", "") or "")
            record["prompt"] = normalize_text(record.get("prompt", "") or "")
            record["answer"], answer_ops = normalize_answer(record.get("answer", "") or "")
            normalization_counts.update(answer_ops)

            reason = None
            if any(not isinstance(record.get(field), str) or not record.get(field, "").strip() for field in ["instruction", "prompt", "answer"]):
                reason = "bad_format"
            elif record.get("task_type") != "SUMMARIZATION":
                reason = "wrong_task_type"
            elif len(record["instruction"]) < MIN_INSTRUCTION_CHARS:
                reason = "instruction_too_short"
            elif len(record["prompt"]) < MIN_PROMPT_CHARS:
                reason = "prompt_too_short"
            elif len(record["answer"]) < MIN_ANSWER_CHARS:
                reason = "answer_too_short"
            elif len(record["prompt"]) > MAX_PROMPT_CHARS:
                reason = "prompt_too_long"
            elif looks_like_webpage_boilerplate(record):
                reason = "webpage_boilerplate"

            if reason is None and safe_detect(record["instruction"]) != "fi":
                reason = "instruction_non_fi"
            if reason is None and safe_detect(record["answer"][:4000]) != "fi":
                reason = "answer_non_fi"
            if reason is None and safe_detect(record["prompt"][:4000]) != "fi":
                reason = "prompt_non_fi"

            if reason is None:
                key = record_key(record)
                if key in seen:
                    reason = "duplicate"
                else:
                    seen.add(key)

            if reason is not None:
                drop_reasons[reason] += 1
                if len(dropped_examples) < 10:
                    dropped_examples.append(
                        {
                            "line_number": line_number,
                            "reason": reason,
                            "prompt_chars": len(record["prompt"]),
                            "answer_chars": len(record["answer"]),
                            "prompt_preview": record["prompt"][:180],
                            "answer_preview": record["answer"][:180],
                        }
                    )
                continue

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            update_stats(record, counters, totals, kept_examples)

    num_records = totals["num_records"]
    stats = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(output_jsonl),
        "input_records": input_records,
        "num_records": num_records,
        "dropped_records": input_records - num_records,
        "drop_reasons": dict(drop_reasons),
        "normalization_counts": dict(normalization_counts),
        "avg_instruction_chars": round(totals["instruction_chars"] / num_records, 2) if num_records else 0,
        "avg_prompt_chars": round(totals["prompt_chars"] / num_records, 2) if num_records else 0,
        "avg_answer_chars": round(totals["answer_chars"] / num_records, 2) if num_records else 0,
        "top_dataset_name": counters["dataset_name"].most_common(10),
        "top_subset_name": counters["subset_name"].most_common(10),
        "top_task_type": counters["task_type"].most_common(10),
        "top_jurisdiction": counters["jurisdiction"].most_common(10),
        "top_source_file": counters["source_file"].most_common(10),
        "kept_examples": kept_examples,
        "dropped_examples": dropped_examples,
        "cleaning_rules": {
            "min_instruction_chars": MIN_INSTRUCTION_CHARS,
            "min_prompt_chars": MIN_PROMPT_CHARS,
            "min_answer_chars": MIN_ANSWER_CHARS,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "webpage_boilerplate_patterns": list(WEBPAGE_BOILERPLATE_PATTERNS),
            "language_detection": {
                "instruction": "langdetect == fi",
                "answer": "langdetect(answer[:4000]) == fi",
                "prompt": "langdetect(prompt[:4000]) == fi",
            },
        },
    }

    output_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
