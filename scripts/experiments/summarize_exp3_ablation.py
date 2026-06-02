#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
OUT_ROOT = REPO_ROOT / "outputs" / "ablation" / "exp3"
TABLE_PATH = OUT_ROOT / "tables" / "exp3_ablation_summary.md"
JSON_PATH = OUT_ROOT / "tables" / "exp3_ablation_summary.json"

METRICS = [
    ("item_pass_rate", "item_pass_rate"),
    ("item_partial_or_better_rate", "partial_or_better"),
    ("law_id_accuracy", "law_id_accuracy"),
    ("section_accuracy", "section_accuracy"),
    ("wrong_law_citation_rate", "wrong_law_citation_rate"),
    ("should_refuse_accuracy", "should_refuse_accuracy"),
    ("temporal_accuracy", "temporal_accuracy"),
    ("scenario_accuracy", "scenario_accuracy"),
]


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def retrieval_summary_path(output_root: Path, system_id: str, run_id: str) -> Path:
    return output_root / "tables" / f"exp3_retrieval_{system_id}_{run_id}_auto_eval_summary.json"


def load_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_metric(summary: dict | None, key: str) -> str:
    if not summary:
        return "-"
    value = summary.get(key)
    if value is None:
        return "-"
    return f"{value:.4f}"


def retrieval_records(manifest: dict) -> list[dict]:
    output_root = Path(manifest["defaults"]["ablation_output_root"])
    rows = []
    for system in manifest["retrieval_ablation"]["systems"]:
        for run in manifest["retrieval_ablation"]["runs"]:
            summary_path = retrieval_summary_path(output_root, system["id"], run["id"])
            summary = load_summary(summary_path)
            rows.append(
                {
                    "category": "retrieval",
                    "system_id": system["id"],
                    "system_label": system["label"],
                    "run_id": run["id"],
                    "run_label": run["label"],
                    "status": "ready" if summary else "missing",
                    "summary_json": str(summary_path),
                    "metrics": {alias: fmt_metric(summary, source_key) for source_key, alias in METRICS},
                }
            )
    return rows


def rag_sft_records(manifest: dict) -> list[dict]:
    rows = []
    for system in manifest["rag_sft_ablation"]["systems"]:
        summary_path = Path(system["summary_json"])
        summary = load_summary(summary_path)
        rows.append(
            {
                "category": "rag_sft",
                "system_id": system["id"],
                "system_label": system["label"],
                "status": "ready" if summary else "missing",
                "summary_json": str(summary_path),
                "metrics": {alias: fmt_metric(summary, source_key) for source_key, alias in METRICS},
            }
        )
    return rows


def build_markdown(retrieval_rows: list[dict], rag_rows: list[dict]) -> str:
    lines = [
        "# Exp3 Ablation Summary",
        "",
        "## Retrieval Ablation",
        "",
        "| System | Run | Status | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in retrieval_rows:
        m = row["metrics"]
        lines.append(
            f"| {row['system_label']} | {row['run_label']} | {row['status']} | "
            f"{m['item_pass_rate']} | {m['partial_or_better']} | {m['law_id_accuracy']} | "
            f"{m['section_accuracy']} | {m['wrong_law_citation_rate']} | {m['should_refuse_accuracy']} | "
            f"{m['temporal_accuracy']} | {m['scenario_accuracy']} |"
        )

    lines.extend(
        [
            "",
            "## RAG-SFT Component Ablation",
            "",
            "| System | Status | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rag_rows:
        m = row["metrics"]
        lines.append(
            f"| {row['system_label']} | {row['status']} | {m['item_pass_rate']} | {m['partial_or_better']} | "
            f"{m['law_id_accuracy']} | {m['section_accuracy']} | {m['wrong_law_citation_rate']} | "
            f"{m['should_refuse_accuracy']} | {m['temporal_accuracy']} | {m['scenario_accuracy']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    manifest = load_manifest()
    retrieval_rows = retrieval_records(manifest)
    rag_rows = rag_sft_records(manifest)

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text(build_markdown(retrieval_rows, rag_rows), encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(
            {
                "retrieval_ablation": retrieval_rows,
                "rag_sft_ablation": rag_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"markdown": str(TABLE_PATH), "json": str(JSON_PATH)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
