#!/usr/bin/env python3
"""Merge multiple teacher-generated JSONL datasets into one file with basic checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Input JSONL files to merge, in order.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        required=True,
        help="Merged JSONL output path.",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        help="Optional merge stats output path.",
    )
    parser.add_argument(
        "--id-field",
        default="id",
        help="Record field used to detect duplicate rows across inputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats_path = args.stats_json or args.output_jsonl.with_name(
        args.output_jsonl.stem + "_merge_stats.json"
    )

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    input_counts: dict[str, int] = {}
    question_type_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    request_kind_counts: Counter[str] = Counter()
    total_rows = 0

    with args.output_jsonl.open("w", encoding="utf-8") as out_handle:
        for input_path in args.inputs:
            count = 0
            with input_path.open("r", encoding="utf-8") as in_handle:
                for line_number, line in enumerate(in_handle, start=1):
                    row = json.loads(line)
                    row_id = str(row.get(args.id_field, "") or "")
                    if row_id:
                        if row_id in seen_ids:
                            duplicate_ids.append(row_id)
                            continue
                        seen_ids.add(row_id)

                    out_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
                    total_rows += 1
                    question_type_counts[row.get("question_type", "")] += 1
                    domain_counts[row.get("domain", "")] += 1
                    request_kind_counts[row.get("request_kind", "standard")] += 1
            input_counts[str(input_path)] = count

    stats = {
        "inputs": [str(path) for path in args.inputs],
        "output_jsonl": str(args.output_jsonl),
        "id_field": args.id_field,
        "total_rows": total_rows,
        "input_counts": input_counts,
        "duplicate_id_count": len(duplicate_ids),
        "duplicate_id_examples": duplicate_ids[:20],
        "by_question_type": dict(sorted(question_type_counts.items())),
        "by_domain": dict(sorted(domain_counts.items())),
        "by_request_kind": dict(sorted(request_kind_counts.items())),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
