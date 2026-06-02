#!/usr/bin/env python3
"""Build a trainable Finnish LawInstruct SFT subset under a token budget."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_INPUT = Path(
    "data_processed/"
    "lawinstruct_fi_sft_aligned_cleaned/lawinstruct_fi_sft_aligned_cleaned.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    "data_processed/"
    "lawinstruct_fi_sft_aligned_trainable"
)
DEFAULT_TOKENIZER = Path(
    "models/Qwen3.5-27B-FP8"
)

TRUNCATION_MARKER = "\n\n[... lyhennetty lakiteksti ...]\n\n"
ALT_BUDGETS = (4096, 6144, 8192)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a trainable LawInstruct Finnish SFT subset by truncating "
            "long prompts to fit within a token budget."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input cleaned JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the trainable JSONL and stats.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help="Tokenizer path used to measure and truncate tokens.",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=4096,
        help="Maximum tokens allowed for instruction + prompt + answer.",
    )
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        default=512,
        help="Minimum prompt tokens to keep after truncation.",
    )
    parser.add_argument(
        "--head-ratio",
        type=float,
        default=0.75,
        help="Fraction of retained prompt tokens allocated to the document head.",
    )
    parser.add_argument(
        "--min-tail-tokens",
        type=int,
        default=128,
        help="Minimum tail tokens to preserve when prompt truncation is needed.",
    )
    return parser.parse_args()


def record_key(record: dict) -> str:
    payload = "\n<SEP>\n".join(
        [
            record.get("instruction", "") or "",
            record.get("prompt", "") or "",
            record.get("answer", "") or "",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def token_stats(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {
            "min": 0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "avg": 0,
        }

    sorted_values = sorted(values)

    def percentile(fraction: float) -> int:
        index = min(len(sorted_values) - 1, int(len(sorted_values) * fraction))
        return sorted_values[index]

    return {
        "min": sorted_values[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": sorted_values[-1],
        "avg": round(sum(sorted_values) / len(sorted_values), 2),
    }


def fit_prompt_to_budget(
    prompt_ids: list[int],
    prompt_budget: int,
    tokenizer,
    marker_ids: list[int],
    head_ratio: float,
    min_tail_tokens: int,
) -> tuple[str, dict[str, int | bool | str]]:
    if len(prompt_ids) <= prompt_budget:
        prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True).strip()
        return prompt_text, {
            "was_truncated": False,
            "original_prompt_tokens": len(prompt_ids),
            "trainable_prompt_tokens": len(prompt_ids),
            "retained_head_tokens": len(prompt_ids),
            "retained_tail_tokens": 0,
            "prompt_budget": prompt_budget,
            "truncation_strategy": "none",
        }

    if prompt_budget <= len(marker_ids) + 1:
        kept_ids = prompt_ids[:prompt_budget]
        prompt_text = tokenizer.decode(kept_ids, skip_special_tokens=True).strip()
        prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))
        return prompt_text, {
            "was_truncated": True,
            "original_prompt_tokens": len(prompt_ids),
            "trainable_prompt_tokens": prompt_tokens,
            "retained_head_tokens": min(len(kept_ids), prompt_tokens),
            "retained_tail_tokens": 0,
            "prompt_budget": prompt_budget,
            "truncation_strategy": "head_only",
        }

    usable_budget = prompt_budget - len(marker_ids)
    preferred_tail = max(
        int(round(usable_budget * (1.0 - head_ratio))),
        min(min_tail_tokens, max(1, usable_budget - 1)),
    )
    tail_budget = min(preferred_tail, max(1, usable_budget - 1))
    head_budget = max(1, usable_budget - tail_budget)

    while True:
        head_text = tokenizer.decode(prompt_ids[:head_budget], skip_special_tokens=True).strip()
        tail_text = tokenizer.decode(prompt_ids[-tail_budget:], skip_special_tokens=True).strip()
        prompt_text = f"{head_text}{TRUNCATION_MARKER}{tail_text}".strip()
        prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))

        if prompt_tokens <= prompt_budget:
            return prompt_text, {
                "was_truncated": True,
                "original_prompt_tokens": len(prompt_ids),
                "trainable_prompt_tokens": prompt_tokens,
                "retained_head_tokens": head_budget,
                "retained_tail_tokens": tail_budget,
                "prompt_budget": prompt_budget,
                "truncation_strategy": "head_tail",
            }

        overflow = prompt_tokens - prompt_budget
        if head_budget >= tail_budget and head_budget > 1:
            head_budget = max(1, head_budget - overflow)
        elif tail_budget > 1:
            tail_budget = max(1, tail_budget - overflow)
        else:
            kept_ids = prompt_ids[:prompt_budget]
            prompt_text = tokenizer.decode(kept_ids, skip_special_tokens=True).strip()
            prompt_tokens = len(tokenizer.encode(prompt_text, add_special_tokens=False))
            return prompt_text, {
                "was_truncated": True,
                "original_prompt_tokens": len(prompt_ids),
                "trainable_prompt_tokens": prompt_tokens,
                "retained_head_tokens": min(len(kept_ids), prompt_tokens),
                "retained_tail_tokens": 0,
                "prompt_budget": prompt_budget,
                "truncation_strategy": "head_only",
            }


def budget_feasibility(
    records: list[dict],
    min_prompt_tokens: int,
) -> dict[str, dict[str, int]]:
    results: dict[str, dict[str, int]] = {}
    for budget in ALT_BUDGETS:
        kept = 0
        answer_too_long = 0
        insufficient_prompt_budget = 0
        for record in records:
            prompt_budget = budget - record["instruction_tokens"] - record["answer_tokens"]
            if prompt_budget < min_prompt_tokens:
                if budget - record["instruction_tokens"] <= record["answer_tokens"]:
                    answer_too_long += 1
                else:
                    insufficient_prompt_budget += 1
                continue
            kept += 1
        results[str(budget)] = {
            "kept_records": kept,
            "dropped_records": len(records) - kept,
            "answer_too_long_for_budget": answer_too_long,
            "insufficient_prompt_budget": insufficient_prompt_budget,
        }
    return results


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = args.output_dir / "lawinstruct_fi_sft_aligned_trainable.jsonl"
    output_stats = args.output_dir / "lawinstruct_fi_sft_aligned_trainable_stats.json"

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        trust_remote_code=True,
    )
    marker_ids = tokenizer.encode(TRUNCATION_MARKER, add_special_tokens=False)

    prepared_records: list[dict] = []
    with args.input_jsonl.open("r", encoding="utf-8") as in_f:
        for line_number, line in enumerate(in_f, start=1):
            record = json.loads(line)
            instruction_tokens = len(
                tokenizer.encode(record.get("instruction", "") or "", add_special_tokens=False)
            )
            prompt_tokens = len(
                tokenizer.encode(record.get("prompt", "") or "", add_special_tokens=False)
            )
            answer_tokens = len(
                tokenizer.encode(record.get("answer", "") or "", add_special_tokens=False)
            )
            prepared_records.append(
                {
                    "line_number": line_number,
                    "record": record,
                    "instruction_tokens": instruction_tokens,
                    "prompt_tokens": prompt_tokens,
                    "answer_tokens": answer_tokens,
                }
            )

    feasibility = budget_feasibility(prepared_records, args.min_prompt_tokens)

    drop_reasons = Counter()
    trainable_examples: list[dict] = []
    dropped_examples: list[dict] = []
    truncated_records = 0
    truncation_strategy_counts = Counter()
    totals = {
        "num_records": 0,
        "instruction_tokens": [],
        "original_prompt_tokens": [],
        "trainable_prompt_tokens": [],
        "answer_tokens": [],
        "original_total_tokens": [],
        "trainable_total_tokens": [],
    }
    seen = set()

    with output_jsonl.open("w", encoding="utf-8") as out_f:
        for item in prepared_records:
            record = dict(item["record"])
            instruction_tokens = item["instruction_tokens"]
            prompt_tokens = item["prompt_tokens"]
            answer_tokens = item["answer_tokens"]
            prompt_budget = args.max_total_tokens - instruction_tokens - answer_tokens

            if prompt_budget < args.min_prompt_tokens:
                if args.max_total_tokens - instruction_tokens <= answer_tokens:
                    reason = "answer_too_long_for_budget"
                else:
                    reason = "insufficient_prompt_budget"
                drop_reasons[reason] += 1
                if len(dropped_examples) < 10:
                    dropped_examples.append(
                        {
                            "line_number": item["line_number"],
                            "reason": reason,
                            "instruction_tokens": instruction_tokens,
                            "prompt_tokens": prompt_tokens,
                            "answer_tokens": answer_tokens,
                            "original_total_tokens": (
                                instruction_tokens + prompt_tokens + answer_tokens
                            ),
                            "prompt_preview": (record.get("prompt", "") or "")[:180],
                            "answer_preview": (record.get("answer", "") or "")[:180],
                        }
                    )
                continue

            prompt_ids = tokenizer.encode(record.get("prompt", "") or "", add_special_tokens=False)
            trainable_prompt, truncation_meta = fit_prompt_to_budget(
                prompt_ids=prompt_ids,
                prompt_budget=prompt_budget,
                tokenizer=tokenizer,
                marker_ids=marker_ids,
                head_ratio=args.head_ratio,
                min_tail_tokens=args.min_tail_tokens,
            )

            record["prompt"] = trainable_prompt
            record["trainable_max_total_tokens"] = args.max_total_tokens
            record["trainable_min_prompt_tokens"] = args.min_prompt_tokens
            record["original_instruction_tokens"] = instruction_tokens
            record["original_prompt_tokens"] = prompt_tokens
            record["original_answer_tokens"] = answer_tokens
            record["original_total_tokens"] = instruction_tokens + prompt_tokens + answer_tokens
            record["trainable_prompt_tokens"] = int(
                truncation_meta["trainable_prompt_tokens"]
            )
            record["trainable_total_tokens"] = (
                instruction_tokens
                + int(truncation_meta["trainable_prompt_tokens"])
                + answer_tokens
            )
            record["prompt_was_truncated"] = bool(truncation_meta["was_truncated"])
            record["retained_head_tokens"] = int(truncation_meta["retained_head_tokens"])
            record["retained_tail_tokens"] = int(truncation_meta["retained_tail_tokens"])
            record["truncation_strategy"] = str(truncation_meta["truncation_strategy"])

            key = record_key(record)
            if key in seen:
                drop_reasons["duplicate_after_truncation"] += 1
                if len(dropped_examples) < 10:
                    dropped_examples.append(
                        {
                            "line_number": item["line_number"],
                            "reason": "duplicate_after_truncation",
                            "instruction_tokens": instruction_tokens,
                            "prompt_tokens": prompt_tokens,
                            "answer_tokens": answer_tokens,
                            "original_total_tokens": (
                                instruction_tokens + prompt_tokens + answer_tokens
                            ),
                            "prompt_preview": record["prompt"][:180],
                            "answer_preview": (record.get("answer", "") or "")[:180],
                        }
                    )
                continue
            seen.add(key)

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            totals["num_records"] += 1
            totals["instruction_tokens"].append(instruction_tokens)
            totals["original_prompt_tokens"].append(prompt_tokens)
            totals["trainable_prompt_tokens"].append(record["trainable_prompt_tokens"])
            totals["answer_tokens"].append(answer_tokens)
            totals["original_total_tokens"].append(record["original_total_tokens"])
            totals["trainable_total_tokens"].append(record["trainable_total_tokens"])

            truncation_strategy_counts[record["truncation_strategy"]] += 1
            if record["prompt_was_truncated"]:
                truncated_records += 1

            if len(trainable_examples) < 5:
                trainable_examples.append(
                    {
                        "line_number": item["line_number"],
                        "original_prompt_tokens": prompt_tokens,
                        "trainable_prompt_tokens": record["trainable_prompt_tokens"],
                        "answer_tokens": answer_tokens,
                        "trainable_total_tokens": record["trainable_total_tokens"],
                        "prompt_was_truncated": record["prompt_was_truncated"],
                        "truncation_strategy": record["truncation_strategy"],
                        "prompt_preview": record["prompt"][:220],
                        "answer_preview": (record.get("answer", "") or "")[:180],
                    }
                )

    num_records = totals["num_records"]
    stats = {
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(output_jsonl),
        "tokenizer_path": str(args.tokenizer_path),
        "input_records": len(prepared_records),
        "output_records": num_records,
        "dropped_records": len(prepared_records) - num_records,
        "drop_reasons": drop_reasons.most_common(),
        "budget_config": {
            "max_total_tokens": args.max_total_tokens,
            "min_prompt_tokens": args.min_prompt_tokens,
            "head_ratio": args.head_ratio,
            "min_tail_tokens": args.min_tail_tokens,
            "truncation_marker": TRUNCATION_MARKER,
        },
        "alt_budget_feasibility": feasibility,
        "truncated_records": truncated_records,
        "untouched_records": num_records - truncated_records,
        "truncation_strategy_counts": truncation_strategy_counts.most_common(),
        "token_stats": {
            "instruction_tokens": token_stats(totals["instruction_tokens"]),
            "original_prompt_tokens": token_stats(totals["original_prompt_tokens"]),
            "trainable_prompt_tokens": token_stats(totals["trainable_prompt_tokens"]),
            "answer_tokens": token_stats(totals["answer_tokens"]),
            "original_total_tokens": token_stats(totals["original_total_tokens"]),
            "trainable_total_tokens": token_stats(totals["trainable_total_tokens"]),
        },
        "trainable_examples": trainable_examples,
        "dropped_examples": dropped_examples,
    }

    with output_stats.open("w", encoding="utf-8") as out_f:
        json.dump(stats, out_f, ensure_ascii=False, indent=2)

    print(f"Wrote {num_records} records to {output_jsonl}")
    print(f"Wrote stats to {output_stats}")


if __name__ == "__main__":
    main()
