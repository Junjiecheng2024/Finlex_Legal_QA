#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(
    "data_processed/finlex_sft/"
    "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8.jsonl"
)
DEFAULT_OUTPUT = Path(
    "data_processed/finlex_sft/"
    "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_5k_stratified.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def stratum_key(row: dict) -> tuple[str, str, str, str]:
    return (
        row.get("domain", ""),
        row.get("question_type", ""),
        row.get("request_kind", "standard"),
        row.get("answerability", "answerable"),
    )


def allocate_sizes(groups: dict[tuple[str, ...], list[dict]], target_size: int) -> dict[tuple[str, ...], int]:
    total = sum(len(rows) for rows in groups.values())
    if target_size > total:
        raise ValueError(f"target_size={target_size} exceeds total rows={total}")

    raw = {}
    base = {}
    remainder = []
    for key, rows in groups.items():
        share = target_size * len(rows) / total
        floor_share = math.floor(share)
        raw[key] = share
        base[key] = min(floor_share, len(rows))
        remainder.append((share - floor_share, key))

    assigned = sum(base.values())
    leftover = target_size - assigned
    for _, key in sorted(remainder, reverse=True):
        if leftover <= 0:
            break
        if base[key] < len(groups[key]):
            base[key] += 1
            leftover -= 1

    if leftover != 0:
        raise RuntimeError(f"Failed to allocate exactly target_size. leftover={leftover}")
    return base


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.input_jsonl)

    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        groups[stratum_key(row)].append(row)

    allocation = allocate_sizes(groups, args.target_size)
    rng = random.Random(args.seed)
    sampled: list[dict] = []
    for key, bucket in sorted(groups.items()):
        k = allocation[key]
        if k <= 0:
            continue
        sampled.extend(rng.sample(bucket, k))

    rng.shuffle(sampled)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in sampled:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    input_domain = Counter(row.get("domain", "") for row in rows)
    output_domain = Counter(row.get("domain", "") for row in sampled)
    input_qtype = Counter(row.get("question_type", "") for row in rows)
    output_qtype = Counter(row.get("question_type", "") for row in sampled)
    input_rk = Counter(row.get("request_kind", "") for row in rows)
    output_rk = Counter(row.get("request_kind", "") for row in sampled)
    input_ans = Counter(row.get("answerability", "") for row in rows)
    output_ans = Counter(row.get("answerability", "") for row in sampled)
    output_stats = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "seed": args.seed,
        "input_rows": len(rows),
        "output_rows": len(sampled),
        "target_size": args.target_size,
        "strata_count": len(groups),
        "input_distribution": {
            "domain": dict(input_domain),
            "question_type": dict(input_qtype),
            "request_kind": dict(input_rk),
            "answerability": dict(input_ans),
        },
        "output_distribution": {
            "domain": dict(output_domain),
            "question_type": dict(output_qtype),
            "request_kind": dict(output_rk),
            "answerability": dict(output_ans),
        },
        "allocation_by_stratum": {
            " | ".join(key): allocation[key] for key in sorted(allocation)
        },
    }
    stats_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_stats.json")
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(output_stats, handle, ensure_ascii=False, indent=2)

    print(json.dumps({"output_jsonl": str(args.output_jsonl), "stats_json": str(stats_path), "rows": len(sampled)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
