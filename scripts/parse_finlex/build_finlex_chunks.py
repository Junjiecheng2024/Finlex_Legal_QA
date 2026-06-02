#!/usr/bin/env python3
"""Build a split-aware Finlex chunk corpus from the parsed statutes and split manifest."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARSED = REPO_ROOT / "data_processed" / "finlex_parsed" / "finlex_statutes_fi.jsonl"
DEFAULT_MANIFEST = REPO_ROOT / "data_processed" / "finlex_splits" / "finlex_domain_split_manifest_v0.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_chunks"


SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed-jsonl", type=Path, default=DEFAULT_PARSED)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-name", default="finlex_chunks_v0")
    parser.add_argument("--max-chars", type=int, default=1400)
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--overlap-units", type=int, default=1)
    return parser.parse_args()


def normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def load_manifest(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    flat = {}
    for domain in payload["domains"]:
        for split, laws in domain["splits"].items():
            for law in laws:
                flat[law["doc_number"]] = {
                    "domain": domain["id"],
                    "domain_zh": domain["label_zh"],
                    "domain_en": domain["label_en"],
                    "split": split,
                    **law,
                }
    return flat


def flatten_paragraphs(section: dict) -> list[str]:
    paragraphs = [normalize_ws(item) for item in section.get("paragraph_texts", []) if normalize_ws(item)]
    if paragraphs:
        return paragraphs
    text = normalize_ws(section.get("text", ""))
    return [text] if text else []


def split_long_unit(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [normalize_ws(s) for s in SENTENCE_BOUNDARY.split(text) if normalize_ws(s)]
    if len(sentences) <= 1:
        return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars)]

    parts: list[str] = []
    buffer = []
    buffer_len = 0
    for sent in sentences:
        sent_len = len(sent) + (1 if buffer else 0)
        if buffer and buffer_len + sent_len > max_chars:
            parts.append(" ".join(buffer).strip())
            buffer = [sent]
            buffer_len = len(sent)
        else:
            buffer.append(sent)
            buffer_len += sent_len
    if buffer:
        parts.append(" ".join(buffer).strip())
    return parts


def paragraph_units(section: dict, max_chars: int) -> list[str]:
    units: list[str] = []
    for paragraph in flatten_paragraphs(section):
        units.extend(split_long_unit(paragraph, max_chars=max_chars))
    return [unit for unit in units if unit]


def unit_windows(units: list[str], max_chars: int, overlap_units: int) -> list[tuple[str, int, int]]:
    windows: list[tuple[str, int, int]] = []
    start = 0
    while start < len(units):
        current = []
        current_len = 0
        end = start
        while end < len(units):
            candidate = units[end]
            sep = 1 if current else 0
            if current and current_len + len(candidate) + sep > max_chars:
                break
            current.append(candidate)
            current_len += len(candidate) + sep
            end += 1
        if not current:
            current = [units[start]]
            end = start + 1
        windows.append(("\n".join(current).strip(), start, end - 1))
        if end >= len(units):
            break
        start = max(end - overlap_units, start + 1)
    return windows


def path_prefix(section: dict) -> str:
    nums = [normalize_ws(node.get("num", "")) for node in section.get("path", []) if normalize_ws(node.get("num", ""))]
    return " ".join(nums).strip()


def full_citation(row: dict, section: dict) -> str:
    prefix = path_prefix(section)
    section_num = normalize_ws(section.get("num", ""))
    heading = normalize_ws(section.get("heading", ""))
    parts = [f"{row['doc_number']} {row['doc_title']},"]
    citation_body = " ".join(part for part in [prefix, section_num] if part).strip()
    if citation_body:
        parts.append(citation_body)
    if heading:
        parts.append(heading)
    return " ".join(parts).strip()


def build_chunk_record(
    row: dict,
    manifest_law: dict,
    section: dict,
    section_index: int,
    chunk_index: int,
    text: str,
    unit_start: int,
    unit_end: int,
) -> dict:
    citation_base = " ".join(
        part for part in [path_prefix(section), normalize_ws(section.get("num", ""))] if part
    ).strip()
    return {
        "chunk_id": f"{row['doc_number'].replace('/', '_')}_sec{section_index:03d}_chunk{chunk_index:02d}",
        "domain": manifest_law["domain"],
        "domain_zh": manifest_law["domain_zh"],
        "domain_en": manifest_law["domain_en"],
        "split": manifest_law["split"],
        "doc_number": row["doc_number"],
        "doc_title": row["doc_title"],
        "date_issued": row["date_issued"],
        "law_section_count": row["section_count"],
        "source_path": row["source_path"],
        "section_index": section_index,
        "section_eid": section.get("eId", ""),
        "section_num": normalize_ws(section.get("num", "")),
        "section_heading": normalize_ws(section.get("heading", "")),
        "path_prefix": path_prefix(section),
        "citation": citation_base,
        "full_citation": full_citation(row, section),
        "chunk_text": text,
        "chunk_char_len": len(text),
        "unit_start": unit_start,
        "unit_end": unit_end,
        "entry_into_force_text": normalize_ws(row.get("entry_into_force_text", "")),
        "selection_note": manifest_law["selection_note"],
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.split_manifest)
    output_jsonl = args.output_dir / f"{args.output_name}.jsonl"
    output_stats = args.output_dir / f"{args.output_name}_stats.json"

    counters = Counter()
    by_domain_split = defaultdict(lambda: {"chunks": 0, "laws": set(), "avg_chars_acc": 0})

    with args.parsed_jsonl.open("r", encoding="utf-8") as src, output_jsonl.open(
        "w", encoding="utf-8"
    ) as out:
        for line in src:
            row = json.loads(line)
            manifest_law = manifest.get(row["doc_number"])
            if manifest_law is None:
                continue

            for section_index, section in enumerate(row.get("sections", []), start=1):
                units = paragraph_units(section, max_chars=args.max_chars)
                if not units:
                    continue
                windows = unit_windows(
                    units=units,
                    max_chars=args.max_chars,
                    overlap_units=args.overlap_units,
                )
                chunk_count_for_section = 0
                for text, unit_start, unit_end in windows:
                    text = text.strip()
                    if len(text) < args.min_chars:
                        continue
                    chunk_count_for_section += 1
                    record = build_chunk_record(
                        row=row,
                        manifest_law=manifest_law,
                        section=section,
                        section_index=section_index,
                        chunk_index=chunk_count_for_section,
                        text=text,
                        unit_start=unit_start,
                        unit_end=unit_end,
                    )
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counters["chunks"] += 1
                    counters[f"split:{manifest_law['split']}"] += 1
                    counters[f"domain:{manifest_law['domain']}"] += 1
                    key = f"{manifest_law['domain']}::{manifest_law['split']}"
                    by_domain_split[key]["chunks"] += 1
                    by_domain_split[key]["avg_chars_acc"] += len(text)
                    by_domain_split[key]["laws"].add(row["doc_number"])

    stats = {
        "totals": dict(counters),
        "by_domain_split": {},
    }
    for key, payload in by_domain_split.items():
        domain, split = key.split("::", 1)
        avg_chars = round(payload["avg_chars_acc"] / payload["chunks"], 2) if payload["chunks"] else 0
        stats["by_domain_split"][key] = {
            "domain": domain,
            "split": split,
            "chunks": payload["chunks"],
            "laws": len(payload["laws"]),
            "avg_chunk_chars": avg_chars,
        }
    output_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"chunks_jsonl": str(output_jsonl), "stats": str(output_stats)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
