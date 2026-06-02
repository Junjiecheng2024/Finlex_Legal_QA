#!/usr/bin/env python3
"""Build a law-level train/val/test split manifest for the Finlex pilot domains."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARSED = REPO_ROOT / "data_processed" / "finlex_parsed" / "finlex_statutes_fi.jsonl"
DEFAULT_TEST_POOL = REPO_ROOT / "data_processed" / "testset" / "testset_v0_law_pool.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_splits"


CURATED_SPLITS = {
    "employment": {
        "label_en": "Employment and labor law",
        "domain_rationale": (
            "Use adjacent labor statutes that are user-facing and legally close to "
            "employment contracts, workplace safety, work participation, and employment services."
        ),
        "train": [
            {
                "doc_number": "1333/2021",
                "selection_note": "Collective workplace dialogue and employee participation.",
            },
            {
                "doc_number": "447/2016",
                "selection_note": "Cross-border employment compliance without overlapping test statutes.",
            },
            {
                "doc_number": "459/2015",
                "selection_note": "Occupational injury and disease coverage for worker-facing scenarios.",
            },
            {
                "doc_number": "380/2023",
                "selection_note": "Current employment services framework with rich procedural content.",
            },
            {
                "doc_number": "684/2015",
                "selection_note": "Concrete workplace safety obligations for grounded safety prompts.",
            },
            {
                "doc_number": "214/2018",
                "selection_note": "Employment-linked pension portability and benefits rights.",
            },
        ],
        "val": [
            {
                "doc_number": "381/2023",
                "selection_note": "Validation law for employment support coordination.",
            },
            {
                "doc_number": "771/2016",
                "selection_note": "Compact validation law for employer-side statutory duties.",
            },
        ],
    },
    "housing": {
        "label_en": "Housing and tenancy law",
        "domain_rationale": (
            "Use adjacent housing finance, tenancy administration, and housing support statutes "
            "that stay close to the residential-law scenarios in the benchmark."
        ),
        "train": [
            {
                "doc_number": "1169/2022",
                "selection_note": "Tenant participation in state-supported rental housing.",
            },
            {
                "doc_number": "1087/2016",
                "selection_note": "Housing repair support with user-facing eligibility language.",
            },
            {
                "doc_number": "852/2016",
                "selection_note": "Housing-credit intermediation for financing-related questions.",
            },
            {
                "doc_number": "941/2014",
                "selection_note": "State guarantees for renovation loans in housing companies.",
            },
            {
                "doc_number": "856/2008",
                "selection_note": "State guarantees for rental-housing construction loans.",
            },
            {
                "doc_number": "604/2001",
                "selection_note": "Interest-subsidy law for rental and right-of-occupancy housing.",
            },
        ],
        "val": [
            {
                "doc_number": "232/2002",
                "selection_note": "Validation law for part-ownership housing financed with interest support.",
            },
            {
                "doc_number": "1074/2000",
                "selection_note": "Validation law for property and rental-brokerage practice.",
            },
        ],
    },
    "welfare": {
        "label_en": "Social welfare and benefits law",
        "domain_rationale": (
            "Use social-services and benefits-adjacent statutes that match service access, "
            "client rights, welfare administration, and vulnerable-group support."
        ),
        "train": [
            {
                "doc_number": "612/2021",
                "selection_note": "Current system-level service-organization statute.",
            },
            {
                "doc_number": "741/2023",
                "selection_note": "Modern supervision statute for social and health services.",
            },
            {
                "doc_number": "739/2023",
                "selection_note": "Patient and social client advisory roles, concise and user-facing.",
            },
            {
                "doc_number": "817/2015",
                "selection_note": "Professional duties in social welfare services.",
            },
            {
                "doc_number": "254/2015",
                "selection_note": "Social-welfare client records and documentation duties.",
            },
            {
                "doc_number": "263/2015",
                "selection_note": "Foster care service statute with concrete client-oriented provisions.",
            },
        ],
        "val": [
            {
                "doc_number": "980/2012",
                "selection_note": "Validation law on services for the elderly population.",
            },
            {
                "doc_number": "938/2014",
                "selection_note": "Validation law on general housing allowance as a benefits task.",
            },
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed-jsonl", type=Path, default=DEFAULT_PARSED)
    parser.add_argument("--test-law-pool", type=Path, default=DEFAULT_TEST_POOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-name", default="finlex_domain_split_manifest_v0")
    return parser.parse_args()


def load_corpus_index(path: Path) -> dict[str, dict]:
    index = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            index[row["doc_number"]] = row
    return index


def load_test_pool(path: Path) -> dict[str, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {domain["id"]: domain["laws"] for domain in payload["domains"]}


def enrich_law(
    domain_id: str,
    split: str,
    source: dict,
    corpus_row: dict,
    selection_note: str,
) -> dict:
    return {
        "domain": domain_id,
        "split": split,
        "doc_number": corpus_row["doc_number"],
        "doc_title": corpus_row["doc_title"],
        "date_issued": corpus_row["date_issued"],
        "section_count": corpus_row["section_count"],
        "source_path": corpus_row["source_path"],
        "eli_expression": corpus_row["eli_expression"],
        "type_statute_label": corpus_row["type_statute_label"],
        "category_statute_label": corpus_row["category_statute_label"],
        "selection_note": selection_note,
        "sft_usage": "train" if split == "train" else ("validation" if split == "val" else "forbidden"),
        "rag_usage": "allowed",
        "testset_usage": "reserved_for_test_v0" if split == "test" else "not_reserved_for_test_v0",
        "origin": source,
    }


def validate_law(corpus_row: dict, doc_number: str) -> None:
    if corpus_row["type_statute_label"] != "Laki":
        raise SystemExit(f"{doc_number} is not a Laki: {corpus_row['type_statute_label']}")
    if corpus_row["category_statute_label"] != "Uusi säädös":
        raise SystemExit(
            f"{doc_number} is not an original statute in this pilot scope: "
            f"{corpus_row['category_statute_label']}"
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    corpus_index = load_corpus_index(args.parsed_jsonl)
    test_pool = load_test_pool(args.test_law_pool)

    used_doc_numbers: dict[str, str] = {}
    manifest_domains: list[dict] = []
    stats = {"domains": {}, "totals": {"laws": 0, "sections": 0}}

    for domain_id, domain_config in CURATED_SPLITS.items():
        domain_entry = {
            "id": domain_id,
            "label_zh": domain_config["label_zh"],
            "label_en": domain_config["label_en"],
            "domain_rationale": domain_config["domain_rationale"],
            "splits": {"train": [], "val": [], "test": []},
        }
        split_stats = defaultdict(lambda: {"laws": 0, "sections": 0})

        for law in test_pool[domain_id]:
            doc_number = law["doc_number"]
            if doc_number in used_doc_numbers:
                raise SystemExit(f"Duplicate doc_number across splits: {doc_number}")
            corpus_row = corpus_index.get(doc_number)
            if corpus_row is None:
                raise SystemExit(f"Missing test law in corpus: {doc_number}")
            validate_law(corpus_row, doc_number)
            used_doc_numbers[doc_number] = f"{domain_id}:test"
            enriched = enrich_law(
                domain_id=domain_id,
                split="test",
                source="testset_v0_law_pool",
                corpus_row=corpus_row,
                selection_note="Reserved for the benchmark only; excluded from SFT train and validation.",
            )
            domain_entry["splits"]["test"].append(enriched)
            split_stats["test"]["laws"] += 1
            split_stats["test"]["sections"] += corpus_row["section_count"]

        for split in ("train", "val"):
            for law in domain_config[split]:
                doc_number = law["doc_number"]
                if doc_number in used_doc_numbers:
                    raise SystemExit(f"Duplicate doc_number across splits: {doc_number}")
                corpus_row = corpus_index.get(doc_number)
                if corpus_row is None:
                    raise SystemExit(f"Missing curated {split} law in corpus: {doc_number}")
                validate_law(corpus_row, doc_number)
                used_doc_numbers[doc_number] = f"{domain_id}:{split}"
                enriched = enrich_law(
                    domain_id=domain_id,
                    split=split,
                    source="curated_pilot_manifest",
                    corpus_row=corpus_row,
                    selection_note=law["selection_note"],
                )
                domain_entry["splits"][split].append(enriched)
                split_stats[split]["laws"] += 1
                split_stats[split]["sections"] += corpus_row["section_count"]

        manifest_domains.append(domain_entry)
        stats["domains"][domain_id] = split_stats
        for split in ("train", "val", "test"):
            stats["totals"]["laws"] += split_stats[split]["laws"]
            stats["totals"]["sections"] += split_stats[split]["sections"]

    manifest = {
        "version": "v0",
        "name": "finlex_domain_split_manifest_v0",
        "source_corpus": str(args.parsed_jsonl),
        "test_law_pool_source": str(args.test_law_pool),
        "scope_note": (
            "This manifest is intentionally narrow: only Finnish statutes marked as "
            "'Uusi säädös' and type 'Laki', restricted to the three thesis pilot domains."
        ),
        "split_policy": {
            "train": "Allowed for SFT training and pilot data generation.",
            "val": "Reserved for tuning and pilot validation; not used for SFT train examples.",
            "test": "Reserved for testset v0 and excluded from SFT train/validation generation.",
        },
        "domains": manifest_domains,
    }

    output_json = args.output_dir / f"{args.output_name}.json"
    output_stats = args.output_dir / f"{args.output_name}_stats.json"
    output_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    output_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"manifest": str(output_json), "stats": str(output_stats)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
