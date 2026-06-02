#!/usr/bin/env python3
"""Parse Finlex statute.zip AKN XML files into a structured JSONL corpus."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


NS = {
    "a": "http://docs.oasis-open.org/legaldocml/ns/akn/3.0",
    "f": "http://data.finlex.fi/schema/finlex",
}
STRUCTURAL_TAGS = {
    "book",
    "part",
    "title",
    "chapter",
    "subchapter",
    "division",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse Finlex AKN statute.zip into a structured Finnish JSONL corpus."
    )
    parser.add_argument(
        "--input-zip",
        type=Path,
        default=Path("data_raw/finlex/statute.zip"),
        help="Input Finlex statute.zip path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data_processed/finlex_parsed"),
        help="Output directory for parsed JSONL and stats.",
    )
    parser.add_argument(
        "--output-name",
        default="finlex_statutes_fi",
        help="Base name for output JSONL and stats.",
    )
    parser.add_argument(
        "--expression-folder",
        default="fin@",
        help="Expression folder to parse, e.g. fin@ or swe@.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of records to parse. 0 means no limit.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N parsed records.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def text_of(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return normalize_text("".join(element.itertext()))


def direct_text(element: ET.Element, child_name: str) -> str:
    child = element.find(f"a:{child_name}", NS)
    return text_of(child)


def unique_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def build_concept_map(root: ET.Element) -> dict[str, str]:
    concept_map: dict[str, str] = {}
    for concept in root.findall(".//a:references/a:TLCConcept", NS):
        e_id = concept.get("eId")
        show_as = concept.get("showAs")
        if e_id and show_as:
            concept_map[f"#{e_id}"] = show_as
    return concept_map


def path_metadata(entry_name: str) -> dict[str, str]:
    parts = entry_name.split("/")
    return {
        "collection": parts[0] if len(parts) > 0 else "",
        "country": parts[1] if len(parts) > 1 else "",
        "document_type": parts[2] if len(parts) > 2 else "",
        "subtype": parts[3] if len(parts) > 3 else "",
        "year": parts[4] if len(parts) > 4 else "",
        "statute_number": parts[5] if len(parts) > 5 else "",
        "expression_folder": parts[6] if len(parts) > 6 else "",
        "filename": parts[-1],
    }


def collect_paragraph_texts(element: ET.Element) -> list[str]:
    texts = []
    for node in element.iter():
        if local_name(node.tag) == "p":
            text = text_of(node)
            if text:
                texts.append(text)
    return texts


def collect_structural_sections(body: ET.Element) -> list[dict]:
    sections: list[dict] = []

    def walk(node: ET.Element, stack: list[dict]) -> None:
        tag = local_name(node.tag)

        if tag in STRUCTURAL_TAGS:
            stack = stack + [
                {
                    "tag": tag,
                    "eId": node.get("eId", ""),
                    "num": direct_text(node, "num"),
                    "heading": direct_text(node, "heading"),
                }
            ]

        if tag == "section":
            paragraph_texts = collect_paragraph_texts(node)
            section_record = {
                "eId": node.get("eId", ""),
                "num": direct_text(node, "num"),
                "heading": direct_text(node, "heading"),
                "path": stack,
                "text": normalize_text("\n".join(paragraph_texts)),
                "paragraph_texts": paragraph_texts,
                "subsection_count": sum(
                    1 for child in node.iter() if local_name(child.tag) == "subsection"
                ),
                "paragraph_count": sum(
                    1 for child in node.iter() if local_name(child.tag) == "paragraph"
                ),
                "subparagraph_count": sum(
                    1 for child in node.iter() if local_name(child.tag) == "subparagraph"
                ),
            }
            sections.append(section_record)

        for child in node:
            walk(child, stack)

    walk(body, [])
    return sections


def parse_statute_xml(xml_bytes: bytes, entry_name: str) -> dict:
    root = ET.fromstring(xml_bytes)
    concept_map = build_concept_map(root)
    path_meta = path_metadata(entry_name)
    act = root.find("a:act", NS)
    meta = act.find("a:meta", NS) if act is not None else None
    body = act.find("a:body", NS) if act is not None else None

    frbr_work = meta.find("a:identification/a:FRBRWork", NS) if meta is not None else None
    frbr_expression = (
        meta.find("a:identification/a:FRBRExpression", NS) if meta is not None else None
    )
    frbr_manifestation = (
        meta.find("a:identification/a:FRBRManifestation", NS) if meta is not None else None
    )

    proprietary = meta.find("a:proprietary", NS) if meta is not None else None
    type_ref = proprietary.find("f:typeStatute", NS).get("refersTo", "") if proprietary is not None and proprietary.find("f:typeStatute", NS) is not None else ""
    category_ref = proprietary.find("f:categoryStatute", NS).get("refersTo", "") if proprietary is not None and proprietary.find("f:categoryStatute", NS) is not None else ""
    statute_book = (
        proprietary.find("f:statuteBookOfFinlandReference", NS)
        if proprietary is not None
        else None
    )

    doc_number = text_of(act.find("a:preface/a:p/a:docNumber", NS)) if act is not None else ""
    doc_title = text_of(act.find("a:preface/a:p/a:docTitle", NS)) if act is not None else ""
    entry_into_force = (
        act.find("a:body/a:hcontainer[@name='entryIntoForce']", NS) if act is not None else None
    )
    conclusions = (
        act.find("a:body/a:hcontainer[@name='conclusions']", NS) if act is not None else None
    )

    body_paragraphs = collect_paragraph_texts(body) if body is not None else []
    sections = collect_structural_sections(body) if body is not None else []
    if not sections and body_paragraphs:
        sections = [
            {
                "eId": "",
                "num": "",
                "heading": "",
                "path": [],
                "text": normalize_text("\n".join(body_paragraphs)),
                "paragraph_texts": body_paragraphs,
                "subsection_count": 0,
                "paragraph_count": 0,
                "subparagraph_count": 0,
                "fallback_type": "body_fallback",
            }
        ]
    affected_documents = unique_preserve_order(
        [
            href
            for href in (
                node.get("href", "")
                for node in root.findall(".//a:affectedDocument", NS)
            )
            if href
        ]
    )

    return {
        "source_path": entry_name,
        **path_meta,
        "contains": act.get("contains", "") if act is not None else "",
        "work_uri": frbr_work.find("a:FRBRuri", NS).get("value", "") if frbr_work is not None and frbr_work.find("a:FRBRuri", NS) is not None else "",
        "expression_uri": frbr_expression.find("a:FRBRuri", NS).get("value", "") if frbr_expression is not None and frbr_expression.find("a:FRBRuri", NS) is not None else "",
        "manifestation_uri": frbr_manifestation.find("a:FRBRuri", NS).get("value", "") if frbr_manifestation is not None and frbr_manifestation.find("a:FRBRuri", NS) is not None else "",
        "eli_work": frbr_work.find("a:FRBRalias", NS).get("value", "") if frbr_work is not None and frbr_work.find("a:FRBRalias", NS) is not None else "",
        "eli_expression": frbr_expression.find("a:FRBRalias", NS).get("value", "") if frbr_expression is not None and frbr_expression.find("a:FRBRalias", NS) is not None else "",
        "eli_manifestation": frbr_manifestation.find("a:FRBRalias", NS).get("value", "") if frbr_manifestation is not None and frbr_manifestation.find("a:FRBRalias", NS) is not None else "",
        "date_issued": frbr_work.find("a:FRBRdate", NS).get("date", "") if frbr_work is not None and frbr_work.find("a:FRBRdate", NS) is not None else "",
        "date_produced": frbr_manifestation.find("a:FRBRdate", NS).get("date", "") if frbr_manifestation is not None and frbr_manifestation.find("a:FRBRdate", NS) is not None else "",
        "language": frbr_expression.find("a:FRBRlanguage", NS).get("language", "") if frbr_expression is not None and frbr_expression.find("a:FRBRlanguage", NS) is not None else "",
        "doc_number": doc_number,
        "doc_title": doc_title,
        "type_statute_ref": type_ref,
        "type_statute_label": concept_map.get(type_ref, ""),
        "category_statute_ref": category_ref,
        "category_statute_label": concept_map.get(category_ref, ""),
        "document_year_meta": text_of(
            proprietary.find("f:documentYear", NS) if proprietary is not None else None
        ),
        "statute_book_reference": {
            "year": statute_book.find("f:year", NS).get("value", "") if statute_book is not None and statute_book.find("f:year", NS) is not None else "",
            "number": statute_book.find("f:number", NS).get("value", "") if statute_book is not None and statute_book.find("f:number", NS) is not None else "",
            "date": statute_book.find("f:date", NS).get("date", "") if statute_book is not None and statute_book.find("f:date", NS) is not None else "",
        },
        "affected_documents": affected_documents,
        "entry_into_force_text": text_of(entry_into_force),
        "conclusions_text": text_of(conclusions),
        "body_text": normalize_text("\n".join(body_paragraphs)),
        "body_paragraphs": body_paragraphs,
        "sections": sections,
        "section_count": len(sections),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = args.output_dir / f"{args.output_name}.jsonl"
    output_stats = args.output_dir / f"{args.output_name}_stats.json"

    counts = Counter()
    section_counts: list[int] = []
    body_char_counts: list[int] = []
    examples: list[dict] = []
    errors: list[dict] = []

    with zipfile.ZipFile(args.input_zip) as zf, output_jsonl.open("w", encoding="utf-8") as out_f:
        for entry_name in zf.namelist():
            if not entry_name.endswith("/main.xml"):
                continue
            if f"/{args.expression_folder}/" not in entry_name:
                counts["skipped_other_expression"] += 1
                continue

            try:
                record = parse_statute_xml(zf.read(entry_name), entry_name)
            except Exception as exc:
                counts["parse_errors"] += 1
                if len(errors) < 20:
                    errors.append({"source_path": entry_name, "error": repr(exc)})
                continue

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts["records_written"] += 1
            section_counts.append(record["section_count"])
            body_char_counts.append(len(record["body_text"]))
            counts[f"category::{record['category_statute_label'] or 'UNKNOWN'}"] += 1

            if len(examples) < 5:
                examples.append(
                    {
                        "source_path": record["source_path"],
                        "doc_number": record["doc_number"],
                        "doc_title": record["doc_title"],
                        "category_statute_label": record["category_statute_label"],
                        "section_count": record["section_count"],
                        "body_preview": record["body_text"][:240],
                    }
                )

            if args.progress_every and counts["records_written"] % args.progress_every == 0:
                print(f"parsed {counts['records_written']} records")

            if args.limit and counts["records_written"] >= args.limit:
                break

    records_written = counts["records_written"]
    stats = {
        "input_zip": str(args.input_zip),
        "output_jsonl": str(output_jsonl),
        "expression_folder": args.expression_folder,
        "records_written": records_written,
        "parse_errors": counts["parse_errors"],
        "skipped_other_expression": counts["skipped_other_expression"],
        "avg_section_count": round(sum(section_counts) / records_written, 2)
        if records_written
        else 0,
        "avg_body_chars": round(sum(body_char_counts) / records_written, 2)
        if records_written
        else 0,
        "max_body_chars": max(body_char_counts) if body_char_counts else 0,
        "category_distribution": [
            [key.removeprefix("category::"), value]
            for key, value in counts.items()
            if key.startswith("category::")
        ],
        "examples": examples,
        "errors": errors,
    }

    with output_stats.open("w", encoding="utf-8") as out_f:
        json.dump(stats, out_f, ensure_ascii=False, indent=2)

    print(f"Wrote {records_written} records to {output_jsonl}")
    print(f"Wrote stats to {output_stats}")


if __name__ == "__main__":
    main()
