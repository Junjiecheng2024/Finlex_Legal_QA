#!/usr/bin/env python3
"""Run automatic QC and build a stratified review slice for Finlex-Instruct teacher output."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_sft"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-jsonl", type=Path, required=True)
    parser.add_argument("--raw-jsonl", type=Path, required=True)
    parser.add_argument("--requests-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def normalized(text: str) -> str:
    return " ".join((text or "").split()).strip()


def starts_with_explicit_refusal(answer: str) -> bool:
    return normalized(answer).startswith("Annettu lakiteksti ei yksin riitä luotettavaan vastaukseen.")


def citation_has_moment(citation: str) -> bool:
    lowered = citation.lower()
    return " mom." in lowered or lowered.endswith(" momentti")


def citation_has_kohta(citation: str) -> bool:
    return " kohta" in citation.lower()


def length_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, round((len(ordered) - 1) * 0.95))
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "p95": ordered[p95_index],
        "max": max(values),
    }


def stratified_sample(records: list[dict], sample_size: int, seed: int) -> list[dict]:
    if sample_size <= 0 or not records:
        return []
    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        grouped[(record["domain"], record["question_type"])].append(record)
    for items in grouped.values():
        rng.shuffle(items)

    group_keys = sorted(grouped)
    if sample_size >= len(records):
        picked = []
        for key in group_keys:
            picked.extend(grouped[key])
        return picked[:sample_size]

    base = sample_size // len(group_keys)
    picked: list[dict] = []
    leftovers: list[tuple[tuple[str, str], dict]] = []
    for key in group_keys:
        items = grouped[key]
        take = min(base, len(items))
        picked.extend(items[:take])
        for item in items[take:]:
            leftovers.append((key, item))

    remaining = sample_size - len(picked)
    if remaining > 0:
        leftovers.sort(key=lambda item: (item[0][0], item[0][1], item[1]["id"]))
        rng.shuffle(leftovers)
        picked.extend(item for _, item in leftovers[:remaining])

    picked.sort(key=lambda item: (item["domain"], item["question_type"], item["id"]))
    return picked[:sample_size]


def build_qc_stats(requests: list[dict], raw_rows: list[dict], generated_rows: list[dict]) -> dict:
    request_count = len(requests) if requests else None
    raw_count = len(raw_rows)
    accepted_count = len(generated_rows)
    raw_status = Counter(row.get("status", "") for row in raw_rows)
    raw_reason = Counter(row.get("reason", "") for row in raw_rows)

    per_domain = Counter(row["domain"] for row in generated_rows)
    per_question_type = Counter(row["question_type"] for row in generated_rows)
    per_request_kind = Counter(row.get("request_kind", "standard") for row in generated_rows)
    per_dialogue_turns = Counter(str(row.get("dialogue_turns", 1)) for row in generated_rows)
    per_domain_type = Counter(f"{row['domain']}::{row['question_type']}" for row in generated_rows)

    prompt_lengths = [len(row.get("prompt", "")) for row in generated_rows]
    answer_lengths = [len(row.get("answer", "")) for row in generated_rows]
    citation_lengths = [len(row.get("gold_citations", [])) for row in generated_rows]

    citation_items = [citation for row in generated_rows for citation in row.get("gold_citations", [])]
    records_with_moment = sum(
        1 for row in generated_rows if any(citation_has_moment(citation) for citation in row.get("gold_citations", []))
    )
    records_with_kohta = sum(
        1 for row in generated_rows if any(citation_has_kohta(citation) for citation in row.get("gold_citations", []))
    )
    citation_items_with_moment = sum(1 for citation in citation_items if citation_has_moment(citation))
    citation_items_with_kohta = sum(1 for citation in citation_items if citation_has_kohta(citation))

    prompt_duplicates = len(generated_rows) - len({normalized(row.get("prompt", "")) for row in generated_rows})
    qa_duplicates = len(generated_rows) - len(
        {
            (
                row.get("domain", ""),
                row.get("question_type", ""),
                normalized(row.get("prompt", "")),
                normalized(row.get("answer", "")),
            )
            for row in generated_rows
        }
    )

    negative_rows = [row for row in generated_rows if row.get("negative_sample")]
    multi_turn_rows = [row for row in generated_rows if row.get("dialogue_turns", 1) > 1]
    explicit_negative_prefix = sum(1 for row in negative_rows if starts_with_explicit_refusal(row.get("answer", "")))

    return {
        "request_count": request_count,
        "raw_count": raw_count,
        "accepted_count": accepted_count,
        "acceptance_rate": round(accepted_count / raw_count, 4) if raw_count else 0.0,
        "status_counts": dict(raw_status),
        "reason_counts": dict(raw_reason.most_common()),
        "accepted_by_domain": dict(sorted(per_domain.items())),
        "accepted_by_question_type": dict(sorted(per_question_type.items())),
        "accepted_by_request_kind": dict(sorted(per_request_kind.items())),
        "accepted_by_dialogue_turns": dict(sorted(per_dialogue_turns.items())),
        "accepted_by_domain_question_type": dict(sorted(per_domain_type.items())),
        "prompt_length_chars": length_stats(prompt_lengths),
        "answer_length_chars": length_stats(answer_lengths),
        "citation_count_per_record": length_stats(citation_lengths),
        "citation_granularity": {
            "records_with_moment": records_with_moment,
            "records_with_kohta": records_with_kohta,
            "citation_items_total": len(citation_items),
            "citation_items_with_moment": citation_items_with_moment,
            "citation_items_with_kohta": citation_items_with_kohta,
        },
        "duplicates": {
            "duplicate_prompt_count": prompt_duplicates,
            "duplicate_prompt_answer_count": qa_duplicates,
        },
        "negative_samples": {
            "count": len(negative_rows),
            "explicit_refusal_prefix_count": explicit_negative_prefix,
        },
        "multi_turn_samples": {
            "count": len(multi_turn_rows),
        },
    }


def write_review_markdown(path: Path, sample_rows: list[dict], qc_stats: dict) -> None:
    lines = [
        f"# {path.stem.replace('_', ' ').title()}",
        "",
        "## QC Summary",
        "",
        f"- Request count: `{qc_stats['request_count']}`",
        f"- Raw output rows: `{qc_stats['raw_count']}`",
        f"- Accepted rows: `{qc_stats['accepted_count']}`",
        f"- Acceptance rate: `{qc_stats['acceptance_rate']}`",
        f"- Negative samples: `{qc_stats['negative_samples']['count']}`",
        f"- Multi-turn samples: `{qc_stats['multi_turn_samples']['count']}`",
        f"- Records with `mom.` citations: `{qc_stats['citation_granularity']['records_with_moment']}`",
        "",
        "## Manual Review Slice",
        "",
    ]

    for index, row in enumerate(sample_rows, start=1):
        lines.append(f"### {index}. {row['id']}")
        lines.append("")
        lines.append(f"- `domain`: `{row['domain']}`")
        lines.append(f"- `question_type`: `{row['question_type']}`")
        lines.append(f"- `request_kind`: `{row.get('request_kind', 'standard')}`")
        lines.append(f"- `source_citation`: `{row.get('source_citation', '')}`")
        if row.get("negative_sample"):
            lines.append("- `answerability`: `insufficient_evidence`")
        if row.get("dialogue_turns", 1) > 1:
            messages = row.get("messages", [])
            for turn_index, message in enumerate(messages, start=1):
                role = message.get("role", "")
                lines.append(f"- `{role}_{turn_index}`: `{message.get('content', '')}`")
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

    requests = load_jsonl(args.requests_jsonl) if args.requests_jsonl else []
    raw_rows = load_jsonl(args.raw_jsonl)
    generated_rows = load_jsonl(args.generated_jsonl)

    qc_stats = build_qc_stats(requests=requests, raw_rows=raw_rows, generated_rows=generated_rows)
    sample_rows = stratified_sample(generated_rows, sample_size=args.sample_size, seed=args.seed)

    qc_stats_path = args.output_dir / f"{args.output_prefix}_qc_stats.json"
    sample_jsonl_path = args.output_dir / f"{args.output_prefix}_review{args.sample_size}.jsonl"
    sample_md_path = args.output_dir / f"{args.output_prefix}_review{args.sample_size}.md"

    qc_stats_path.write_text(json.dumps(qc_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    with sample_jsonl_path.open("w", encoding="utf-8") as handle:
        for row in sample_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_review_markdown(sample_md_path, sample_rows, qc_stats)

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
