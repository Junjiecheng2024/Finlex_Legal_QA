#!/usr/bin/env python3
"""Build versioned Finnish LawInstruct subsets from an extracted fi-fi snapshot."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path


SUMMARY_TEMPLATES = [
    "Laadi seuraavasta oikeudellisesta tekstistä lyhyt suomenkielinen yhteenveto.",
    "Tiivista seuraava oikeudellinen teksti selkeaksi suomenkieliseksi yhteenvedoksi.",
    "Kirjoita seuraavasta oikeudellisesta asiakirjasta ytimekas yhteenveto suomeksi.",
    "Tee annetusta oikeudellisesta tekstista lyhyt ja informatiivinen yhteenveto suomeksi.",
    "Muodosta seuraavasta lakitekstista selkea suomenkielinen yhteenveto.",
]

EXCLUDED_SFT_TASK_TYPES = {
    "TEXT_CLASSIFICATION",
    "NAMED_ENTITY_RECOGNITION",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create raw, strict, and SFT-aligned Finnish LawInstruct variants "
            "from an existing fi-fi extraction."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path(
            "data_processed/lawinstruct_fi/lawinstruct_fi.jsonl"
        ),
        help="Path to the existing fi-fi LawInstruct JSONL file.",
    )
    parser.add_argument(
        "--input-stats",
        type=Path,
        default=Path(
            "data_processed/lawinstruct_fi/lawinstruct_fi_stats.json"
        ),
        help="Path to the stats JSON for the existing fi-fi extraction.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data_processed"),
        help="Root directory where the versioned subsets will be created.",
    )
    return parser.parse_args()


def safe_len(value: str | None) -> int:
    if not value:
        return 0
    return len(value)


def normalize_prompt(prompt: str) -> str:
    text = (prompt or "").strip()
    if text.startswith("Passage:"):
        text = "Lakiteksti:\n" + text[len("Passage:") :].lstrip()
    return text


def normalize_answer(answer: str) -> str:
    text = (answer or "").strip()
    if text.startswith("Summary:"):
        text = text[len("Summary:") :].lstrip()
    return text


def choose_summary_instruction(index: int) -> str:
    return SUMMARY_TEMPLATES[index % len(SUMMARY_TEMPLATES)]


def ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def replace_file(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def base_stats(variant_name: str, description: str) -> dict:
    return {
        "variant_name": variant_name,
        "description": description,
        "num_records": 0,
        "avg_prompt_chars": 0,
        "avg_answer_chars": 0,
        "avg_instruction_chars": 0,
        "num_source_files": 0,
        "top_dataset_name": [],
        "top_subset_name": [],
        "top_task_type": [],
        "top_jurisdiction": [],
        "instruction_language_distribution": [],
        "source_file_distribution": [],
        "example_records": [],
    }


def finalize_stats(
    stats: dict,
    totals: dict,
    counters: dict[str, Counter],
    example_records: list[dict],
) -> dict:
    num_records = totals["num_records"]
    stats["num_records"] = num_records
    stats["avg_prompt_chars"] = round(totals["prompt_chars"] / num_records, 2) if num_records else 0
    stats["avg_answer_chars"] = round(totals["answer_chars"] / num_records, 2) if num_records else 0
    stats["avg_instruction_chars"] = round(
        totals["instruction_chars"] / num_records, 2
    ) if num_records else 0
    stats["num_source_files"] = len(counters["source_file"])
    stats["top_dataset_name"] = counters["dataset_name"].most_common(20)
    stats["top_subset_name"] = counters["subset_name"].most_common(20)
    stats["top_task_type"] = counters["task_type"].most_common(20)
    stats["top_jurisdiction"] = counters["jurisdiction"].most_common(20)
    stats["instruction_language_distribution"] = counters["instruction_language"].most_common()
    stats["source_file_distribution"] = counters["source_file"].most_common()
    stats["example_records"] = example_records
    return stats


def update_stats(
    record: dict,
    totals: dict,
    counters: dict[str, Counter],
    example_records: list[dict],
) -> None:
    totals["num_records"] += 1
    totals["prompt_chars"] += safe_len(record.get("prompt"))
    totals["answer_chars"] += safe_len(record.get("answer"))
    totals["instruction_chars"] += safe_len(record.get("instruction"))
    for key in counters:
        counters[key][record.get(key, "") or ""] += 1
    if len(example_records) < 5:
        example_records.append(
            {
                "subset_name": record.get("subset_name", ""),
                "task_type": record.get("task_type", ""),
                "instruction_language": record.get("instruction_language", ""),
                "prompt_language": record.get("prompt_language", ""),
                "answer_language": record.get("answer_language", ""),
                "instruction_preview": (record.get("instruction", "") or "")[:220],
                "prompt_preview": (record.get("prompt", "") or "")[:220],
                "answer_preview": (record.get("answer", "") or "")[:220],
            }
        )


def new_counters() -> dict[str, Counter]:
    return {
        "dataset_name": Counter(),
        "subset_name": Counter(),
        "task_type": Counter(),
        "jurisdiction": Counter(),
        "instruction_language": Counter(),
        "source_file": Counter(),
    }


def new_totals() -> dict:
    return {
        "num_records": 0,
        "prompt_chars": 0,
        "answer_chars": 0,
        "instruction_chars": 0,
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_raw_variant(
    input_jsonl: Path,
    input_stats: Path,
    output_root: Path,
) -> dict:
    variant_dir = output_root / "lawinstruct_fi_raw"
    ensure_clean_dir(variant_dir)

    dst_jsonl = variant_dir / "lawinstruct_fi_raw.jsonl"
    dst_stats = variant_dir / "lawinstruct_fi_raw_stats.json"

    replace_file(input_jsonl, dst_jsonl)

    stats = json.loads(input_stats.read_text(encoding="utf-8"))
    stats["variant_name"] = "lawinstruct_fi_raw"
    stats["description"] = (
        "Raw Finnish LawInstruct subset filtered only by prompt_language=fi "
        "and answer_language=fi."
    )
    stats["output_jsonl"] = str(dst_jsonl)
    write_json(dst_stats, stats)

    return {
        "variant_name": "lawinstruct_fi_raw",
        "output_dir": str(variant_dir),
        "output_jsonl": str(dst_jsonl),
        "output_stats": str(dst_stats),
        "num_records": stats["num_records"],
    }


def build_filtered_variant(
    input_jsonl: Path,
    output_root: Path,
    variant_name: str,
    description: str,
    transform_fn,
) -> dict:
    variant_dir = output_root / variant_name
    ensure_clean_dir(variant_dir)

    dst_jsonl = variant_dir / f"{variant_name}.jsonl"
    dst_stats = variant_dir / f"{variant_name}_stats.json"

    counters = new_counters()
    totals = new_totals()
    example_records: list[dict] = []

    with input_jsonl.open("r", encoding="utf-8") as in_f, dst_jsonl.open(
        "w", encoding="utf-8"
    ) as out_f:
        kept_index = 0
        for line in in_f:
            record = json.loads(line)
            transformed = transform_fn(record, kept_index)
            if transformed is None:
                continue
            out_f.write(json.dumps(transformed, ensure_ascii=False) + "\n")
            update_stats(transformed, totals, counters, example_records)
            kept_index += 1

    stats = base_stats(variant_name, description)
    stats["output_jsonl"] = str(dst_jsonl)
    finalize_stats(stats, totals, counters, example_records)
    write_json(dst_stats, stats)

    return {
        "variant_name": variant_name,
        "output_dir": str(variant_dir),
        "output_jsonl": str(dst_jsonl),
        "output_stats": str(dst_stats),
        "num_records": stats["num_records"],
    }


def strict_transform(record: dict, _: int) -> dict | None:
    if (record.get("instruction_language", "") or "") != "fi":
        return None
    return record


def sft_aligned_transform(record: dict, kept_index: int) -> dict | None:
    if (record.get("task_type", "") or "") in EXCLUDED_SFT_TASK_TYPES:
        return None

    transformed = dict(record)
    transformed["instruction"] = choose_summary_instruction(kept_index)
    transformed["instruction_language"] = "fi"
    transformed["prompt"] = normalize_prompt(transformed.get("prompt", ""))
    transformed["answer"] = normalize_answer(transformed.get("answer", ""))
    return transformed


def main() -> None:
    args = parse_args()

    raw_info = build_raw_variant(args.input_jsonl, args.input_stats, args.output_root)
    strict_info = build_filtered_variant(
        args.input_jsonl,
        args.output_root,
        "lawinstruct_fi_strict",
        (
            "Strict Finnish LawInstruct subset filtered by "
            "prompt_language=fi, answer_language=fi, and instruction_language=fi."
        ),
        strict_transform,
    )
    aligned_info = build_filtered_variant(
        args.input_jsonl,
        args.output_root,
        "lawinstruct_fi_sft_aligned",
        (
            "Task-aligned Finnish LawInstruct subset for SFT. It removes "
            "classification and NER tasks, rewrites the instruction into "
            "Finnish summary templates, and normalizes prompt/answer prefixes."
        ),
        sft_aligned_transform,
    )

    summary = {
        "variants": [
            raw_info,
            strict_info,
            aligned_info,
        ]
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
