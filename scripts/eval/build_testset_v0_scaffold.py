#!/usr/bin/env python3
"""Build the v0 Finlex testset scaffold.

The scaffold fixes:
- 3 subdomains
- 5 question buckets
- 6 slots per bucket

Outputs:
- testset_v0_law_pool.json
- testset_v0_slots.jsonl
- testset_v0_stats.json
- testset_v0_spec.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARSED_PATH = (
    REPO_ROOT / "data_processed" / "finlex_parsed" / "finlex_statutes_fi.jsonl"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "testset"


DOMAINS = [
    {
        "id": "employment",
        "label_en": "Employment and labor law",
        "selection_rationale": (
            "Covers employment contracts, working hours, annual leave, occupational safety, and equal treatment; suitable for definition, "
            "statute-localization, and simple bilateral rights-and-obligations scenario items."
        ),
        "law_numbers": [
            "55/2001",
            "872/2019",
            "162/2005",
            "738/2002",
            "1325/2014",
        ],
    },
    {
        "id": "housing",
        "label_en": "Housing and tenancy law",
        "selection_rationale": (
            "Covers residential tenancy, housing companies, home sales, right of residence, and housing finance; "
            "includes both high-frequency everyday issues and items sensitive to new and amended legislation."
        ),
        "law_numbers": [
            "481/1995",
            "1599/2009",
            "843/1994",
            "393/2021",
            "339/2025",
            "340/2025",
        ],
    },
    {
        "id": "welfare",
        "label_en": "Social welfare and benefits law",
        "selection_rationale": (
            "Covers unemployment security, health insurance, social services, basic benefits, and services for vulnerable groups; "
            "suitable for statute-localization, grounded-answer, and temporal-sensitivity items."
        ),
        "law_numbers": [
            "1412/1997",
            "1290/2002",
            "1224/2004",
            "1301/2014",
            "568/2007",
            "675/2023",
            "417/2007",
        ],
    },
]


BUCKETS = [
    {
        "id": "fact_definition",
        "label_en": "Fact / definition",
        "description_en": "Asks about basic concepts, rights and obligations, threshold conditions, or statutory definitions.",
        "time_sensitive": False,
        "answer_style": "short_grounded_answer",
    },
    {
        "id": "statute_localization",
        "label_en": "Statute localization",
        "description_en": "Asks which law, chapter, or type of provision to consult.",
        "time_sensitive": False,
        "answer_style": "law_and_section_locator",
    },
    {
        "id": "grounded_answer",
        "label_en": "Grounded answer",
        "description_en": "Given the regulatory context, requires answering only from the statutory materials.",
        "time_sensitive": False,
        "answer_style": "multi_sentence_grounded_answer",
    },
    {
        "id": "scenario_application",
        "label_en": "Scenario application",
        "description_en": "Given a short real-world scenario, determine the applicable rules, conditions, or limits.",
        "time_sensitive": False,
        "answer_style": "grounded_case_analysis",
    },
    {
        "id": "temporal_sensitivity",
        "label_en": "Temporal sensitivity",
        "description_en": "Focuses on new legislation, amendments, effective dates, transitional rules, or version differences.",
        "time_sensitive": True,
        "answer_style": "time_version_sensitive_answer",
    },
]


DIFFICULTY_PATTERN = ["easy", "easy", "medium", "medium", "hard", "hard"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parsed-path",
        type=Path,
        default=DEFAULT_PARSED_PATH,
        help="Path to the parsed Finnish Finlex JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the generated v0 scaffold files.",
    )
    return parser.parse_args()


def load_selected_laws(parsed_path: Path) -> dict[str, dict]:
    needed = {law for domain in DOMAINS for law in domain["law_numbers"]}
    selected: dict[str, dict] = {}
    with parsed_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            doc_number = obj.get("doc_number")
            if doc_number in needed and doc_number not in selected:
                selected[doc_number] = {
                    "doc_number": doc_number,
                    "doc_title": obj.get("doc_title"),
                    "date_issued": obj.get("date_issued"),
                    "section_count": obj.get("section_count"),
                    "source_path": obj.get("source_path"),
                    "eli_expression": obj.get("eli_expression"),
                }
    missing = sorted(needed - selected.keys())
    if missing:
        raise SystemExit(f"Missing selected laws in parsed corpus: {missing}")
    return selected


def build_law_pool(law_lookup: dict[str, dict]) -> dict:
    domains = []
    for domain in DOMAINS:
        laws = []
        for doc_number in domain["law_numbers"]:
            law = dict(law_lookup[doc_number])
            law["reserved_for"] = "test_only_v0"
            laws.append(law)
        domains.append(
            {
                "id": domain["id"],
                "label_zh": domain["label_zh"],
                "label_en": domain["label_en"],
                "selection_rationale": domain["selection_rationale"],
                "laws": laws,
            }
        )
    return {
        "version": "testset_v0",
        "purpose": (
            "Seed test-only law pool for the v0 Finlex benchmark. These laws should "
            "be excluded from downstream SFT train/validation data."
        ),
        "domains": domains,
    }


def build_slots(law_pool: dict) -> list[dict]:
    slots = []
    for domain in law_pool["domains"]:
        law_numbers = [law["doc_number"] for law in domain["laws"]]
        law_titles = {law["doc_number"]: law["doc_title"] for law in domain["laws"]}
        for bucket_index, bucket in enumerate(BUCKETS):
            for question_index in range(6):
                seed_idx = (bucket_index + question_index) % len(law_numbers)
                seed_number = law_numbers[seed_idx]
                slot = {
                    "id": (
                        f"testset_v0_{domain['id']}_{bucket['id']}_"
                        f"{question_index + 1:02d}"
                    ),
                    "version": "testset_v0",
                    "split": "test",
                    "status": "todo",
                    "domain": domain["id"],
                    "domain_zh": domain["label_zh"],
                    "domain_en": domain["label_en"],
                    "question_type": bucket["id"],
                    "question_type_zh": bucket["label_zh"],
                    "question_type_en": bucket["label_en"],
                    "question_index_in_bucket": question_index + 1,
                    "difficulty": DIFFICULTY_PATTERN[question_index],
                    "time_sensitive": bucket["time_sensitive"],
                    "needs_citation": True,
                    "seed_law_number": seed_number,
                    "seed_law_title": law_titles[seed_number],
                    "candidate_law_pool": law_numbers,
                    "question_fi": "",
                    "gold_answer_fi": "",
                    "gold_citations": [],
                    "authoring_notes": (
                        "Write a natural Finnish user question. Keep it distinct from "
                        "training templates and answerable from the reserved law pool."
                    ),
                    "answer_style": bucket["answer_style"],
                }
                slots.append(slot)
    return slots


def build_stats(law_pool: dict, slots: list[dict]) -> dict:
    domain_counts = Counter(slot["domain"] for slot in slots)
    bucket_counts = Counter(slot["question_type"] for slot in slots)
    difficulty_counts = Counter(slot["difficulty"] for slot in slots)
    reserved_laws = {
        domain["id"]: len(domain["laws"]) for domain in law_pool["domains"]
    }
    return {
        "version": "testset_v0",
        "total_domains": len(law_pool["domains"]),
        "total_reserved_laws": sum(reserved_laws.values()),
        "reserved_law_count_by_domain": reserved_laws,
        "total_slots": len(slots),
        "slot_count_by_domain": dict(sorted(domain_counts.items())),
        "slot_count_by_question_type": dict(sorted(bucket_counts.items())),
        "slot_count_by_difficulty": dict(sorted(difficulty_counts.items())),
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_spec_markdown(law_pool: dict, stats: dict) -> str:
    lines = [
        "# Finlex testset v0 spec",
        "",
        "## Scope",
        "",
        "- Version: `testset_v0`",
        "- Target size: `90` questions",
        "- Domains: `3`",
        "- Buckets per domain: `5`",
        "- Questions per bucket: `6`",
        "- Split policy: all reserved laws in this file are `test-only`",
        "",
        "## Domains",
        "",
    ]
    for domain in law_pool["domains"]:
        lines.append(
            f"### {domain['label_zh']} (`{domain['id']}`)"
        )
        lines.append("")
        lines.append(f"- English label: `{domain['label_en']}`")
        lines.append(f"- Selection rationale: {domain['selection_rationale']}")
        lines.append(f"- Reserved law count: `{len(domain['laws'])}`")
        lines.append("- Reserved laws:")
        for law in domain["laws"]:
            lines.append(
                f"  - `{law['doc_number']}` {law['doc_title']} "
                f"({law['date_issued']}, {law['section_count']} sections)"
            )
        lines.append("")

    lines.extend(
        [
            "## Buckets",
            "",
        ]
    )
    for bucket in BUCKETS:
        lines.append(f"### {bucket['label_zh']} (`{bucket['id']}`)")
        lines.append("")
        lines.append(f"- English label: `{bucket['label_en']}`")
        lines.append(f"- Description: {bucket['description_zh']}")
        lines.append(f"- Time sensitive: `{str(bucket['time_sensitive']).lower()}`")
        lines.append(f"- Answer style: `{bucket['answer_style']}`")
        lines.append("")

    lines.extend(
        [
            "## Authoring rules",
            "",
            "- Questions should be written in natural Finnish, not copied from training templates.",
            "- Each question must be answerable from the reserved law pool.",
            "- Every final item should have a gold answer and gold citations before evaluation.",
            "- `temporal_sensitivity` items should explicitly involve entry into force, amendments, or version-sensitive interpretation.",
            "",
            "## Stats",
            "",
            f"- Total reserved laws: `{stats['total_reserved_laws']}`",
            f"- Total slots: `{stats['total_slots']}`",
            f"- Slot count by domain: `{stats['slot_count_by_domain']}`",
            f"- Slot count by question type: `{stats['slot_count_by_question_type']}`",
            f"- Slot count by difficulty: `{stats['slot_count_by_difficulty']}`",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    law_lookup = load_selected_laws(args.parsed_path)
    law_pool = build_law_pool(law_lookup)
    slots = build_slots(law_pool)
    stats = build_stats(law_pool, slots)

    write_json(args.output_dir / "testset_v0_law_pool.json", law_pool)
    write_jsonl(args.output_dir / "testset_v0_slots.jsonl", slots)
    write_json(args.output_dir / "testset_v0_stats.json", stats)
    (args.output_dir / "testset_v0_spec.md").write_text(
        build_spec_markdown(law_pool, stats),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
