#!/usr/bin/env python3
"""Extract a Finnish subset from a local LawInstruct snapshot."""

from __future__ import annotations

import argparse
import json
import lzma
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a language-filtered subset from a local LawInstruct "
            "download and emit summary statistics."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data_raw/lawinstruct/data"),
        help="Directory containing LawInstruct .jsonl.xz shards.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data_processed/lawinstruct_fi"),
        help="Directory where the filtered subset and stats will be written.",
    )
    parser.add_argument(
        "--prompt-language",
        default="fi",
        help="Required prompt_language value.",
    )
    parser.add_argument(
        "--answer-language",
        default="fi",
        help="Required answer_language value.",
    )
    parser.add_argument(
        "--instruction-language",
        default="",
        help=(
            "Optional required instruction_language value. Leave empty to keep "
            "all instruction languages after prompt/answer filtering."
        ),
    )
    return parser.parse_args()


def safe_len(value: str | None) -> int:
    if not value:
        return 0
    return len(value)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_dir / "lawinstruct_fi.jsonl"
    stats_json = output_dir / "lawinstruct_fi_stats.json"

    counters = {
        "dataset_name": Counter(),
        "subset_name": Counter(),
        "task_type": Counter(),
        "jurisdiction": Counter(),
        "instruction_language": Counter(),
        "source_file": Counter(),
    }
    totals = {
        "num_records": 0,
        "prompt_chars": 0,
        "answer_chars": 0,
        "instruction_chars": 0,
    }
    example_records: list[dict[str, str]] = []

    shard_paths = sorted(input_dir.glob("*.jsonl.xz"))
    if not shard_paths:
        raise FileNotFoundError(f"No .jsonl.xz shards found in {input_dir}")

    with output_jsonl.open("w", encoding="utf-8") as out_f:
        for shard_path in shard_paths:
            with lzma.open(shard_path, "rt", encoding="utf-8") as in_f:
                for line in in_f:
                    record = json.loads(line)
                    prompt_language = record.get("prompt_language", "") or ""
                    answer_language = record.get("answer_language", "") or ""
                    instruction_language = record.get("instruction_language", "") or ""

                    if prompt_language != args.prompt_language:
                        continue
                    if answer_language != args.answer_language:
                        continue
                    if args.instruction_language and instruction_language != args.instruction_language:
                        continue

                    record["source_file"] = shard_path.name
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    totals["num_records"] += 1
                    totals["prompt_chars"] += safe_len(record.get("prompt"))
                    totals["answer_chars"] += safe_len(record.get("answer"))
                    totals["instruction_chars"] += safe_len(record.get("instruction"))

                    for key in counters:
                        value = record.get(key, "") or ""
                        counters[key][value] += 1

                    if len(example_records) < 5:
                        example_records.append(
                            {
                                "subset_name": record.get("subset_name", ""),
                                "task_type": record.get("task_type", ""),
                                "instruction_language": instruction_language,
                                "prompt_language": prompt_language,
                                "answer_language": answer_language,
                                "prompt_preview": (record.get("prompt", "") or "")[:280],
                                "answer_preview": (record.get("answer", "") or "")[:280],
                            }
                        )

    num_records = totals["num_records"]
    stats = {
        "filter": {
            "prompt_language": args.prompt_language,
            "answer_language": args.answer_language,
            "instruction_language": args.instruction_language or None,
        },
        "input_dir": str(input_dir),
        "output_jsonl": str(output_jsonl),
        "num_records": num_records,
        "avg_prompt_chars": round(totals["prompt_chars"] / num_records, 2) if num_records else 0,
        "avg_answer_chars": round(totals["answer_chars"] / num_records, 2) if num_records else 0,
        "avg_instruction_chars": round(totals["instruction_chars"] / num_records, 2) if num_records else 0,
        "num_source_files": len(counters["source_file"]),
        "top_dataset_name": counters["dataset_name"].most_common(20),
        "top_subset_name": counters["subset_name"].most_common(20),
        "top_task_type": counters["task_type"].most_common(20),
        "top_jurisdiction": counters["jurisdiction"].most_common(20),
        "instruction_language_distribution": counters["instruction_language"].most_common(),
        "source_file_distribution": counters["source_file"].most_common(),
        "example_records": example_records,
    }

    stats_json.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
