#!/usr/bin/env python3
"""Derive a clean finlex_rag_chunks_v2 corpus from the v1 corpus.

Background: finlex_rag_chunks_v1.jsonl (rebuilt 2026-04-20, 12074 rows) has two
defects introduced by the chunk builder:

  1. chunk_id collisions: chunk_id was built from section_num alone, which is
     not unique within a law because Finnish section numbers restart per
     chapter (luku). 2634 rows share a chunk_id with another row.
  2. 731 pure-duplicate chunks: single-paragraph sections emit BOTH a section
     chunk and a subsection chunk with identical chunk_text.

This script post-processes v1 (it does NOT rebuild from the parsed source, to
avoid introducing a third, silently divergent corpus version). It only:
  - drops the redundant subsection chunk of single-paragraph sections, and
  - regenerates chunk_id from `citation` (unique per section within a law).
chunk_text and every other field are left byte-identical to v1.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_rag_chunks_v1.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_rag_chunks_v2.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def slug(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_")


def kind_index(old_chunk_id: str, chunk_kind: str) -> str:
    """Recover the within-section index from the original chunk_id suffix."""
    marker = f"_{chunk_kind}_"
    if marker not in old_chunk_id:
        raise ValueError(f"cannot parse index from chunk_id={old_chunk_id!r}")
    return old_chunk_id.rsplit(marker, 1)[1]


def main() -> None:
    args = parse_args()
    rows = [json.loads(line) for line in args.input_jsonl.open("r", encoding="utf-8")]

    # Group rows by section. (doc_number, citation) uniquely identifies a section.
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["doc_number"], row["citation"])].append(row)

    # A section group is a pure-duplicate single-paragraph section iff it has
    # exactly one section chunk and one subsection chunk with identical text.
    pure_dup_groups: set[tuple[str, str]] = set()
    for key, group in groups.items():
        secs = [r for r in group if r["chunk_kind"] == "section"]
        subs = [r for r in group if r["chunk_kind"] == "subsection"]
        if len(secs) == 1 and len(subs) == 1 and secs[0]["chunk_text"] == subs[0]["chunk_text"]:
            pure_dup_groups.add(key)

    kept: list[dict] = []
    dropped = 0
    for row in rows:
        key = (row["doc_number"], row["citation"])
        if key in pure_dup_groups and row["chunk_kind"] == "subsection":
            dropped += 1
            continue
        idx = kind_index(row["chunk_id"], row["chunk_kind"])
        row["chunk_id"] = f"{slug(row['doc_number'])}_{slug(row['citation'])}_{row['chunk_kind']}_{idx}"
        kept.append(row)

    # Verification.
    ids = [r["chunk_id"] for r in kept]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"FAIL: chunk_id not unique ({len(ids)} rows, {len(set(ids))} distinct)")
    section_chunks = sum(1 for r in kept if r["chunk_kind"] == "section")
    subsection_chunks = sum(1 for r in kept if r["chunk_kind"] == "subsection")
    laws = {r["doc_number"] for r in kept}
    sections = {(r["doc_number"], r["citation"]) for r in kept}
    if section_chunks != len(sections):
        raise SystemExit(f"FAIL: a section group lost or gained its section chunk")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_chunks": len(kept),
        "section_chunks": section_chunks,
        "subsection_chunks": subsection_chunks,
        "entry_into_force_chunks": 0,
        "source": str(args.input_jsonl),
        "dropped_duplicate_subsection_chunks": dropped,
        "laws": len(laws),
    }
    stats_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"input_rows": len(rows), "output_rows": len(kept), **stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
