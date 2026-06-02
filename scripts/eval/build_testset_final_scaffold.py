#!/usr/bin/env python3
"""Build the 495-item final Finlex benchmark scaffold.

Outputs:
- final_testset_law_pool.json
- final_testset_slots.jsonl
- final_testset_stats.json
- final_testset_spec.md
- final_testset_questions.md
- final_testset_gold.md
- final_testset_review_sheet.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARSED_PATH = REPO_ROOT / "data_processed" / "finlex_parsed" / "finlex_statutes_fi.jsonl"
DEFAULT_SPLIT_MANIFEST = REPO_ROOT / "data_processed" / "finlex_splits" / "finlex_domain_split_manifest_v0.json"
DEFAULT_CHUNKS_PATH = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_chunks_v0.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "testset"

VERSION = "testset_final_v1"
PREFIX = "final_testset"
BENCHMARK_REFERENCE_DATE = "2026-06-01"

DOMAINS = [
    {
        "id": "employment",
        "label_en": "Employment and labor law",
        "selection_rationale": (
            "Covers employment contracts, working hours, annual leave, occupational safety, and equal treatment; suitable for definition, "
            "statute-localization, grounded-answer, scenario-application, and temporal-sensitivity items."
        ),
        "law_targets": {
            "55/2001": 42,
            "872/2019": 31,
            "162/2005": 29,
            "738/2002": 36,
            "1325/2014": 27,
        },
        "bucket_law_counts": {
            "fact_definition": {
                "55/2001": 8,
                "872/2019": 7,
                "162/2005": 7,
                "738/2002": 3,
                "1325/2014": 8,
            },
            "statute_localization": {
                "55/2001": 9,
                "872/2019": 3,
                "162/2005": 2,
                "738/2002": 10,
                "1325/2014": 9,
            },
            "grounded_answer": {
                "55/2001": 7,
                "872/2019": 3,
                "162/2005": 8,
                "738/2002": 10,
                "1325/2014": 5,
            },
            "scenario_application": {
                "55/2001": 10,
                "872/2019": 9,
                "162/2005": 8,
                "738/2002": 4,
                "1325/2014": 2,
            },
            "temporal_sensitivity": {
                "55/2001": 8,
                "872/2019": 9,
                "162/2005": 4,
                "738/2002": 9,
                "1325/2014": 3,
            },
        },
    },
    {
        "id": "housing",
        "label_en": "Housing and tenancy law",
        "selection_rationale": (
            "Covers residential tenancy, housing companies, home sales, right of residence, and housing finance; includes both high-frequency everyday issues "
            "and items sensitive to new legislation, amendments, and eligibility."
        ),
        "law_targets": {
            "481/1995": 26,
            "1599/2009": 41,
            "843/1994": 27,
            "393/2021": 27,
            "339/2025": 23,
            "340/2025": 21,
        },
        "bucket_law_counts": {
            "fact_definition": {
                "481/1995": 6,
                "1599/2009": 3,
                "843/1994": 2,
                "393/2021": 7,
                "339/2025": 8,
                "340/2025": 7,
            },
            "statute_localization": {
                "481/1995": 6,
                "1599/2009": 10,
                "843/1994": 2,
                "393/2021": 7,
                "339/2025": 2,
                "340/2025": 6,
            },
            "grounded_answer": {
                "481/1995": 3,
                "1599/2009": 10,
                "843/1994": 8,
                "393/2021": 8,
                "339/2025": 2,
                "340/2025": 2,
            },
            "scenario_application": {
                "481/1995": 8,
                "1599/2009": 10,
                "843/1994": 9,
                "393/2021": 4,
                "339/2025": 1,
                "340/2025": 1,
            },
            "temporal_sensitivity": {
                "481/1995": 3,
                "1599/2009": 8,
                "843/1994": 6,
                "393/2021": 1,
                "339/2025": 10,
                "340/2025": 5,
            },
        },
    },
    {
        "id": "welfare",
        "label_en": "Social welfare and benefits law",
        "selection_rationale": (
            "Covers basic income security, health insurance, social services, disability services, and child protection; suitable for constructing "
            "eligibility-condition, procedure, service-obligation, and temporal-sensitivity items."
        ),
        "law_targets": {
            "1412/1997": 20,
            "1290/2002": 25,
            "1224/2004": 29,
            "1301/2014": 22,
            "568/2007": 25,
            "675/2023": 20,
            "417/2007": 24,
        },
        "bucket_law_counts": {
            "fact_definition": {
                "1412/1997": 8,
                "1290/2002": 6,
                "1224/2004": 1,
                "1301/2014": 1,
                "568/2007": 10,
                "675/2023": 1,
                "417/2007": 6,
            },
            "statute_localization": {
                "1412/1997": 2,
                "1290/2002": 3,
                "1224/2004": 11,
                "1301/2014": 5,
                "568/2007": 3,
                "675/2023": 6,
                "417/2007": 3,
            },
            "grounded_answer": {
                "1412/1997": 7,
                "1290/2002": 2,
                "1224/2004": 8,
                "1301/2014": 7,
                "568/2007": 1,
                "675/2023": 5,
                "417/2007": 3,
            },
            "scenario_application": {
                "1412/1997": 1,
                "1290/2002": 7,
                "1224/2004": 1,
                "1301/2014": 8,
                "568/2007": 1,
                "675/2023": 7,
                "417/2007": 8,
            },
            "temporal_sensitivity": {
                "1412/1997": 2,
                "1290/2002": 7,
                "1224/2004": 8,
                "1301/2014": 1,
                "568/2007": 10,
                "675/2023": 1,
                "417/2007": 4,
            },
        },
    },
]

BUCKETS = [
    {
        "id": "fact_definition",
        "label_en": "Fact / definition",
        "description_en": "Asks about basic concepts, applicable parties, threshold conditions, or statutory definitions.",
        "time_sensitive": False,
        "answer_style": "short_grounded_answer",
        "should_refuse_count": 0,
    },
    {
        "id": "statute_localization",
        "label_en": "Statute localization",
        "description_en": "Asks which law, chapter, section, or type of provision should be consulted first.",
        "time_sensitive": False,
        "answer_style": "law_and_section_locator",
        "should_refuse_count": 0,
    },
    {
        "id": "grounded_answer",
        "label_en": "Grounded answer",
        "description_en": "The question is directly supported by statutory provisions and needs no long scenario reasoning.",
        "time_sensitive": False,
        "answer_style": "multi_sentence_grounded_answer",
        "should_refuse_count": 4,
    },
    {
        "id": "scenario_application",
        "label_en": "Scenario application",
        "description_en": "Given a real-world situation, determine the applicable rules, limits, conditions, or exceptions.",
        "time_sensitive": False,
        "answer_style": "grounded_case_analysis",
        "should_refuse_count": 6,
    },
    {
        "id": "temporal_sensitivity",
        "label_en": "Temporal sensitivity",
        "description_en": "Involves effective dates, amendments, transitional rules, version judgment, or reference-date status.",
        "time_sensitive": True,
        "answer_style": "time_version_sensitive_answer",
        "should_refuse_count": 5,
    },
]

DIFFICULTY_PATTERN = [
    "easy",
    "easy",
    "medium",
    "easy",
    "medium",
    "hard",
    "easy",
    "medium",
    "hard",
    "easy",
    "medium",
    "hard",
    "easy",
    "medium",
    "hard",
    "easy",
    "medium",
    "hard",
    "medium",
    "easy",
    "medium",
    "hard",
    "medium",
    "hard",
    "easy",
    "medium",
    "hard",
    "medium",
    "easy",
    "medium",
    "hard",
    "medium",
    "hard",
]
if len(DIFFICULTY_PATTERN) != 33:
    raise RuntimeError("DIFFICULTY_PATTERN must contain 33 entries.")

SCENARIO_COLLOQUIAL_INDEXES = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29}

REVIEW_SHEET_COLUMNS = [
    "id",
    "domain",
    "question_type",
    "difficulty",
    "answerability",
    "question_style",
    "source_law_doc_number",
    "source_law_title",
    "review_status",
    "reviewer_primary",
    "reviewer_secondary",
    "final_label",
    "legal_correctness_score",
    "grounding_score",
    "citation_score",
    "completeness_score",
    "refusal_score",
    "error_type",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-path", type=Path, default=DEFAULT_PARSED_PATH)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-date", default=BENCHMARK_REFERENCE_DATE)
    parser.add_argument("--author", default="user")
    return parser.parse_args()


def load_parsed_laws(path: Path) -> dict[str, dict]:
    laws = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            laws[row["doc_number"]] = {
                "doc_number": row["doc_number"],
                "doc_title": row.get("doc_title", ""),
                "date_issued": row.get("date_issued", ""),
                "section_count": row.get("section_count", 0),
                "source_path": row.get("source_path", ""),
                "eli_expression": row.get("eli_expression", ""),
                "entry_into_force_text": row.get("entry_into_force_text", ""),
            }
    return laws


def load_manifest_test_laws(path: Path) -> dict[str, dict[str, dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict]] = {}
    for domain in manifest["domains"]:
        out[domain["id"]] = {law["doc_number"]: law for law in domain["splits"]["test"]}
    return out


def load_test_chunks(path: Path) -> dict[str, list[dict]]:
    by_law: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == "test":
                by_law[row["doc_number"]].append(row)
    return by_law


def build_law_pool(
    parsed_laws: dict[str, dict],
    manifest_test_laws: dict[str, dict[str, dict]],
    test_chunks: dict[str, list[dict]],
) -> dict:
    domains = []
    for domain_cfg in DOMAINS:
        laws = []
        manifest_laws = manifest_test_laws[domain_cfg["id"]]
        for doc_number, target_count in domain_cfg["law_targets"].items():
            base = dict(parsed_laws[doc_number])
            manifest_row = manifest_laws[doc_number]
            chunk_count = len(test_chunks.get(doc_number, []))
            base.update(
                {
                    "reserved_for": VERSION,
                    "testset_usage": manifest_row.get("testset_usage", "reserved_for_test"),
                    "selection_note": manifest_row.get("selection_note", ""),
                    "sft_usage": manifest_row.get("sft_usage", "forbidden"),
                    "rag_usage": manifest_row.get("rag_usage", "allowed"),
                    "suggested_target_questions": target_count,
                    "candidate_test_chunk_count": chunk_count,
                }
            )
            laws.append(base)
        domains.append(
            {
                "id": domain_cfg["id"],
                "label_zh": domain_cfg["label_zh"],
                "label_en": domain_cfg["label_en"],
                "selection_rationale": domain_cfg["selection_rationale"],
                "laws": laws,
            }
        )
    return {
        "version": VERSION,
        "reference_date": BENCHMARK_REFERENCE_DATE,
        "purpose": "Final held-out Finlex benchmark law pool for the 495-question thesis benchmark.",
        "domains": domains,
    }


def difficulty_for_index(index_1based: int) -> str:
    return DIFFICULTY_PATTERN[index_1based - 1]


def answerability_for_bucket(bucket_id: str, index_1based: int) -> str:
    bucket_cfg = next(bucket for bucket in BUCKETS if bucket["id"] == bucket_id)
    should_refuse_count = bucket_cfg["should_refuse_count"]
    if should_refuse_count == 0:
        return "answerable"

    refusal_indexes = {
        "grounded_answer": {7, 15, 24, 31},
        "scenario_application": {4, 9, 14, 20, 26, 32},
        "temporal_sensitivity": {5, 12, 18, 25, 31},
    }[bucket_id]
    return "should_refuse" if index_1based in refusal_indexes else "answerable"


def question_style_for_bucket(bucket_id: str, index_1based: int) -> str:
    if bucket_id == "scenario_application" and index_1based in SCENARIO_COLLOQUIAL_INDEXES:
        return "colloquial"
    return "formal"


def build_slot_authoring_notes(slot: dict) -> str:
    return (
        "Write a natural Finnish benchmark question grounded in the assigned test-only law. "
        "Do not lightly rewrite SFT templates. Fill source_section_units, source_chunk_ids, "
        "gold_answer_fi, gold_citations, required_points, forbidden_errors, and review fields "
        "during authoring. If the item is should_refuse, make the evidence gap explicit."
    )


def build_slots(
    law_pool: dict,
    test_chunks: dict[str, list[dict]],
    *,
    author: str,
    reference_date: str,
) -> list[dict]:
    slots: list[dict] = []
    bucket_lookup = {bucket["id"]: bucket for bucket in BUCKETS}
    law_title_lookup = {
        law["doc_number"]: law["doc_title"]
        for domain in law_pool["domains"]
        for law in domain["laws"]
    }

    for domain_cfg in DOMAINS:
        domain_id = domain_cfg["id"]
        law_targets_running = Counter()
        for bucket in BUCKETS:
            bucket_id = bucket["id"]
            law_sequence: list[str] = []
            for doc_number, count in domain_cfg["bucket_law_counts"][bucket_id].items():
                law_sequence.extend([doc_number] * count)
                law_targets_running[doc_number] += count
            if len(law_sequence) != 33:
                raise RuntimeError(f"{domain_id}/{bucket_id} must have exactly 33 assigned laws.")

            for question_index, doc_number in enumerate(law_sequence, start=1):
                candidate_chunks = test_chunks.get(doc_number, [])
                slot_id = f"final_{domain_id}_{bucket_id}_{question_index:03d}"
                slot = {
                    "id": slot_id,
                    "version": VERSION,
                    "split": "test",
                    "domain": domain_id,
                    "domain_zh": domain_cfg["label_zh"],
                    "domain_en": domain_cfg["label_en"],
                    "question_type": bucket_id,
                    "question_type_zh": bucket["label_zh"],
                    "question_type_en": bucket["label_en"],
                    "question_index_in_bucket": question_index,
                    "difficulty": difficulty_for_index(question_index),
                    "answerability": answerability_for_bucket(bucket_id, question_index),
                    "question_style": question_style_for_bucket(bucket_id, question_index),
                    "benchmark_reference_date": reference_date,
                    "source_law_doc_number": doc_number,
                    "source_law_title": law_title_lookup[doc_number],
                    "source_section_units": [],
                    "source_chunk_ids": [],
                    "question_fi": "",
                    "gold_answer_fi": "",
                    "gold_citations": [],
                    "required_points": [],
                    "forbidden_errors": [],
                    "secondary_citations": [],
                    "source_excerpt_fi": "",
                    "author": author,
                    "review_status": "draft",
                    "reviewer_primary": "",
                    "reviewer_secondary": "",
                    "review_notes": "",
                    "known_traps": [],
                    "llm_draft_used": False,
                    "llm_draft_model": "",
                    "answer_style": bucket_lookup[bucket_id]["answer_style"],
                    "time_sensitive": bucket_lookup[bucket_id]["time_sensitive"],
                    "candidate_test_chunk_count": len(candidate_chunks),
                    "candidate_test_chunk_sample": [row["chunk_id"] for row in candidate_chunks[:5]],
                    "authoring_notes": build_slot_authoring_notes({}),
                }
                slots.append(slot)

        expected = domain_cfg["law_targets"]
        if dict(law_targets_running) != expected:
            raise RuntimeError(
                f"Assigned law counts do not match targets for {domain_id}: "
                f"{dict(law_targets_running)} vs {expected}"
            )

    return slots


def build_stats(law_pool: dict, slots: list[dict], *, reference_date: str) -> dict:
    counters = {
        "domain": Counter(slot["domain"] for slot in slots),
        "question_type": Counter(slot["question_type"] for slot in slots),
        "difficulty": Counter(slot["difficulty"] for slot in slots),
        "answerability": Counter(slot["answerability"] for slot in slots),
        "question_style": Counter(slot["question_style"] for slot in slots),
    }

    by_domain_bucket = defaultdict(int)
    by_domain_law = defaultdict(int)
    for slot in slots:
        by_domain_bucket[(slot["domain"], slot["question_type"])] += 1
        by_domain_law[(slot["domain"], slot["source_law_doc_number"])] += 1

    return {
        "version": VERSION,
        "benchmark_reference_date": reference_date,
        "total_domains": len(law_pool["domains"]),
        "total_reserved_laws": sum(len(domain["laws"]) for domain in law_pool["domains"]),
        "total_slots": len(slots),
        "slot_count_by_domain": dict(sorted(counters["domain"].items())),
        "slot_count_by_question_type": dict(sorted(counters["question_type"].items())),
        "slot_count_by_difficulty": dict(sorted(counters["difficulty"].items())),
        "slot_count_by_answerability": dict(sorted(counters["answerability"].items())),
        "slot_count_by_question_style": dict(sorted(counters["question_style"].items())),
        "slot_count_by_domain_bucket": {
            f"{domain}::{bucket}": count
            for (domain, bucket), count in sorted(by_domain_bucket.items())
        },
        "slot_count_by_domain_law": {
            f"{domain}::{law}": count
            for (domain, law), count in sorted(by_domain_law.items())
        },
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_spec_markdown(law_pool: dict, stats: dict) -> str:
    lines = [
        "# Final Finlex testset scaffold",
        "",
        "## Scope",
        "",
        f"- Version: `{VERSION}`",
        f"- Benchmark reference date: `{BENCHMARK_REFERENCE_DATE}`",
        f"- Target size: `{stats['total_slots']}` questions",
        f"- Domains: `{stats['total_domains']}`",
        f"- Buckets per domain: `{len(BUCKETS)}`",
        f"- Questions per `domain × bucket`: `33`",
        f"- Split policy: all laws in this scaffold are `test-only` and held out from SFT train/val",
        "",
        "## Global quotas",
        "",
        f"- Answerability: `{stats['slot_count_by_answerability']}`",
        f"- Difficulty: `{stats['slot_count_by_difficulty']}`",
        f"- Question style: `{stats['slot_count_by_question_style']}`",
        "",
        "## Domains and law pool",
        "",
    ]

    for domain in law_pool["domains"]:
        lines.append(f"### {domain['label_zh']} (`{domain['id']}`)")
        lines.append("")
        lines.append(f"- English label: `{domain['label_en']}`")
        lines.append(f"- Selection rationale: {domain['selection_rationale']}")
        lines.append(f"- Reserved law count: `{len(domain['laws'])}`")
        lines.append("- Reserved laws:")
        for law in domain["laws"]:
            lines.append(
                "  - "
                f"`{law['doc_number']}` {law['doc_title']} "
                f"({law['date_issued']}, {law['section_count']} sections, "
                f"target {law['suggested_target_questions']} questions, "
                f"{law['candidate_test_chunk_count']} test chunks)"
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
        lines.append(f"- Should-refuse count per domain: `{bucket['should_refuse_count']}`")
        lines.append("")

    lines.extend(
        [
            "## Required fields per slot",
            "",
            "- `id / version / split`",
            "- `domain / question_type / difficulty / answerability / question_style`",
            "- `benchmark_reference_date`",
            "- `source_law_doc_number / source_law_title / source_section_units / source_chunk_ids`",
            "- `question_fi / gold_answer_fi / gold_citations`",
            "- `required_points / forbidden_errors`",
            "- `author / review_status`",
            "",
            "## Authoring note",
            "",
            "This scaffold freezes law pool, per-bucket quotas, answerability quotas, difficulty quotas, "
            "question style quotas, and benchmark reference date. Question text, source section units, "
            "gold answer, and citations still need to be authored and reviewed manually.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def build_questions_markdown(slots: list[dict]) -> str:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    domain_labels = {domain["id"]: domain["label_zh"] for domain in DOMAINS}
    bucket_labels = {bucket["id"]: bucket["label_zh"] for bucket in BUCKETS}
    for slot in slots:
        grouped[slot["domain"]][slot["question_type"]].append(slot)

    lines = [
        "# Final Finlex testset questions scaffold",
        "",
        "This file is a human-readable authoring scaffold for the 495-question final benchmark.",
        "",
    ]
    for domain_id in [domain["id"] for domain in DOMAINS]:
        lines.append(f"## {domain_labels[domain_id]} (`{domain_id}`)")
        lines.append("")
        for bucket_id in [bucket["id"] for bucket in BUCKETS]:
            lines.append(f"### {bucket_labels[bucket_id]} (`{bucket_id}`)")
            lines.append("")
            for slot in sorted(grouped[domain_id][bucket_id], key=lambda row: row["question_index_in_bucket"]):
                lines.append(
                    f"- `{slot['id']}` "
                    f"[{slot['difficulty']}] [{slot['answerability']}] [{slot['question_style']}] "
                    f"`{slot['source_law_doc_number']} {slot['source_law_title']}`"
                )
                lines.append("  Question: ")
                lines.append("")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_gold_markdown(slots: list[dict]) -> str:
    lines = [
        "# Final Finlex testset gold scaffold",
        "",
        "This file is a human-readable gold authoring scaffold for the 495-question final benchmark.",
        "",
    ]
    for slot in slots:
        lines.append(f"## {slot['id']}")
        lines.append("")
        lines.append(f"- domain: `{slot['domain']}`")
        lines.append(f"- question_type: `{slot['question_type']}`")
        lines.append(f"- difficulty: `{slot['difficulty']}`")
        lines.append(f"- answerability: `{slot['answerability']}`")
        lines.append(f"- question_style: `{slot['question_style']}`")
        lines.append(f"- benchmark_reference_date: `{slot['benchmark_reference_date']}`")
        lines.append(f"- source_law: `{slot['source_law_doc_number']} {slot['source_law_title']}`")
        lines.append("- source_section_units:")
        lines.append("- gold_answer_fi:")
        lines.append("- gold_citations:")
        lines.append("- required_points:")
        lines.append("- forbidden_errors:")
        lines.append("")
    return "\n".join(lines)


def write_review_sheet(path: Path, slots: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_SHEET_COLUMNS)
        writer.writeheader()
        for slot in slots:
            writer.writerow(
                {
                    "id": slot["id"],
                    "domain": slot["domain"],
                    "question_type": slot["question_type"],
                    "difficulty": slot["difficulty"],
                    "answerability": slot["answerability"],
                    "question_style": slot["question_style"],
                    "source_law_doc_number": slot["source_law_doc_number"],
                    "source_law_title": slot["source_law_title"],
                    "review_status": slot["review_status"],
                }
            )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parsed_laws = load_parsed_laws(args.parsed_path)
    manifest_test_laws = load_manifest_test_laws(args.split_manifest)
    test_chunks = load_test_chunks(args.chunks_path)

    law_pool = build_law_pool(parsed_laws, manifest_test_laws, test_chunks)
    slots = build_slots(
        law_pool,
        test_chunks,
        author=args.author,
        reference_date=args.reference_date,
    )
    stats = build_stats(law_pool, slots, reference_date=args.reference_date)

    law_pool_path = args.output_dir / f"{PREFIX}_law_pool.json"
    slots_path = args.output_dir / f"{PREFIX}_slots.jsonl"
    stats_path = args.output_dir / f"{PREFIX}_stats.json"
    spec_path = args.output_dir / f"{PREFIX}_spec.md"
    questions_path = args.output_dir / f"{PREFIX}_questions.md"
    gold_path = args.output_dir / f"{PREFIX}_gold.md"
    review_sheet_path = args.output_dir / f"{PREFIX}_review_sheet.csv"

    write_json(law_pool_path, law_pool)
    write_jsonl(slots_path, slots)
    write_json(stats_path, stats)
    spec_path.write_text(build_spec_markdown(law_pool, stats), encoding="utf-8")
    questions_path.write_text(build_questions_markdown(slots), encoding="utf-8")
    gold_path.write_text(build_gold_markdown(slots), encoding="utf-8")
    write_review_sheet(review_sheet_path, slots)

    print(
        json.dumps(
            {
                "law_pool": str(law_pool_path),
                "slots": str(slots_path),
                "stats": str(stats_path),
                "spec": str(spec_path),
                "questions": str(questions_path),
                "gold": str(gold_path),
                "review_sheet": str(review_sheet_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
