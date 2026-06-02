#!/usr/bin/env python3
"""Sample a review slice from an arbitrary Finlex SFT dataset."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_sft"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_review_markdown(path: Path, sample_rows: list[dict], stats: dict) -> None:
    lines = [
        f"# {path.stem.replace('_', ' ').title()}",
        "",
        "## Dataset Summary",
        "",
        f"- Total rows: `{stats['row_count']}`",
        f"- Sample size: `{stats['sample_size']}`",
        f"- Domains: `{stats['by_domain']}`",
        f"- Question types: `{stats['by_question_type']}`",
        f"- Request kinds: `{stats['by_request_kind']}`",
        "",
        "## Manual Review Slice",
        "",
    ]

    for index, row in enumerate(sample_rows, start=1):
        lines.append(f"### {index}. {row['id']}")
        lines.append("")
        lines.append(f"- `domain`: `{row.get('domain', '')}`")
        lines.append(f"- `question_type`: `{row.get('question_type', '')}`")
        lines.append(f"- `request_kind`: `{row.get('request_kind', 'standard')}`")
        lines.append(f"- `source_citation`: `{row.get('source_citation', '')}`")
        if row.get("dialogue_turns", 1) > 1:
            for turn_index, message in enumerate(row.get("messages", []), start=1):
                lines.append(f"- `{message.get('role', '')}_{turn_index}`: `{message.get('content', '')}`")
        else:
            lines.append(f"- `prompt_fi`: `{row.get('prompt', '')}`")
            lines.append(f"- `answer_fi`: `{row.get('answer', '')}`")
        lines.append("- `gold_citations`:")
        for citation in row.get("gold_citations", []):
            lines.append(f"  - `{citation}`")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.input_jsonl)
    rng = random.Random(args.seed)
    if args.sample_size <= 0:
        sample_rows = []
    elif args.sample_size >= len(rows):
        sample_rows = list(rows)
    else:
        sample_rows = rng.sample(rows, args.sample_size)
        sample_rows.sort(key=lambda row: row.get("id", ""))

    stats = {
        "input_jsonl": str(args.input_jsonl),
        "row_count": len(rows),
        "sample_size": len(sample_rows),
        "seed": args.seed,
        "by_domain": dict(sorted(Counter(row.get("domain", "") for row in rows).items())),
        "by_question_type": dict(sorted(Counter(row.get("question_type", "") for row in rows).items())),
        "by_request_kind": dict(sorted(Counter(row.get("request_kind", "standard") for row in rows).items())),
    }

    qc_stats_path = args.output_dir / f"{args.output_prefix}_qc_stats.json"
    sample_jsonl_path = args.output_dir / f"{args.output_prefix}_review{len(sample_rows)}.jsonl"
    sample_md_path = args.output_dir / f"{args.output_prefix}_review{len(sample_rows)}.md"

    qc_stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    with sample_jsonl_path.open("w", encoding="utf-8") as handle:
        for row in sample_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_review_markdown(sample_md_path, sample_rows, stats)

    print(
        json.dumps(
            {
                "qc_stats": str(qc_stats_path),
                "review_jsonl": str(sample_jsonl_path),
                "review_md": str(sample_md_path),
                "sample_size": len(sample_rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
