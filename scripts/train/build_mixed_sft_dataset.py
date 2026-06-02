#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


DEFAULT_LAWINSTRUCT = Path(
    "data_processed/"
    "lawinstruct_fi_sft_aligned_trainable/lawinstruct_fi_sft_aligned_trainable.jsonl"
)
DEFAULT_FINLEX = Path(
    "data_processed/finlex_sft/"
    "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8.jsonl"
)
DEFAULT_OUTPUT = Path(
    "data_processed/mixed_sft/"
    "lawinstruct_plus_finlex_instruct_v1.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lawinstruct-jsonl", type=Path, default=DEFAULT_LAWINSTRUCT)
    parser.add_argument("--finlex-jsonl", type=Path, default=DEFAULT_FINLEX)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def normalize_lawinstruct(row: dict, index: int) -> dict:
    normalized = dict(row)
    normalized.setdefault("id", f"lawinstruct_{index:05d}")
    normalized["mixture_source"] = "lawinstruct"
    normalized.setdefault("domain", "generic_legal")
    normalized.setdefault("question_type", "summarization")
    normalized.setdefault("request_kind", "standard")
    normalized.setdefault("answerability", "answerable")
    return normalized


def normalize_finlex(row: dict) -> dict:
    normalized = dict(row)
    normalized["mixture_source"] = "finlex"
    return normalized


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    law_rows = [normalize_lawinstruct(row, idx) for idx, row in enumerate(load_rows(args.lawinstruct_jsonl), start=1)]
    finlex_rows = [normalize_finlex(row) for row in load_rows(args.finlex_jsonl)]

    merged = law_rows + finlex_rows
    ids = [row.get("id") for row in merged if row.get("id")]
    unique_ids = set(ids)
    duplicate_ids = len(ids) - len(unique_ids)
    if duplicate_ids:
        raise RuntimeError(f"Found {duplicate_ids} duplicate ids in merged dataset")

    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "lawinstruct_jsonl": str(args.lawinstruct_jsonl),
        "finlex_jsonl": str(args.finlex_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "rows_total": len(merged),
        "rows_by_source": dict(Counter(row.get("mixture_source", "unknown") for row in merged)),
        "rows_by_domain": dict(Counter(row.get("domain", "") for row in merged)),
        "rows_by_question_type": dict(Counter(row.get("question_type", "") for row in merged)),
        "rows_by_answerability": dict(Counter(row.get("answerability", "") for row in merged)),
        "duplicate_ids": duplicate_ids,
    }
    stats_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_stats.json")
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "output_jsonl": str(args.output_jsonl),
                "stats_json": str(stats_path),
                "rows_total": len(merged),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
