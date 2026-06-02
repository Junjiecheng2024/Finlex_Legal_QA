#!/usr/bin/env python3
"""Build a calibrated retrieval-aware SFT dataset with stronger refusal supervision."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = REPO_ROOT / "scripts" / "rag"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

from finlex_hybrid_retriever import FinlexHybridRetriever, TEMPORAL_HEADINGS, infer_query_route


DEFAULT_INPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_stratified.jsonl"
)
DEFAULT_CHUNKS = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_rag_chunks_v2.jsonl"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8_20k_rag_sft.jsonl"
)

SECTION_RE = re.compile(r"(\d{1,3})\s*§")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--allowed-chunk-splits", nargs="*", default=["train"])
    parser.add_argument("--refusal-oversample-factor", type=int, default=2)
    parser.add_argument("--add-temporal-insufficient", action="store_true")
    parser.add_argument("--oracle-mode", choices=["none", "conditional"], default="conditional")
    return parser.parse_args()


def load_records(path: Path, max_samples: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def section_num_from_text(text: str) -> str | None:
    match = SECTION_RE.search(text or "")
    return match.group(1) if match else None


def row_section_num(row: dict) -> str | None:
    return section_num_from_text(row.get("section_num", "") or row.get("citation", "") or row.get("full_citation", ""))


def is_temporal_chunk(row: dict) -> bool:
    heading = (row.get("section_heading") or "").lower()
    citation = (row.get("citation") or "").lower()
    return (
        row.get("chunk_kind") == "entry_into_force"
        or any(term in heading for term in TEMPORAL_HEADINGS)
        or any(term in citation for term in TEMPORAL_HEADINGS)
        or bool((row.get("entry_into_force_text") or "").strip())
    )


def is_same_source_section(row: dict, record: dict) -> bool:
    source_doc = record.get("source_doc_number")
    source_sec = section_num_from_text(record.get("source_local_citation", ""))
    if not source_doc or not source_sec:
        return False
    return row.get("doc_number") == source_doc and row_section_num(row) == source_sec


def dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        chunk_id = row.get("chunk_id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        out.append(row)
    return out


def build_context(retrieved_rows: list[dict]) -> str:
    blocks = []
    for idx, row in enumerate(retrieved_rows, start=1):
        lines = [f"[Lähde {idx}] {row.get('full_citation') or row.get('citation')}"]
        if row.get("chunk_kind"):
            lines.append(f"Tyyppi: {row['chunk_kind']}")
        lines.append((row.get("chunk_text") or "").strip())
        entry = (row.get("entry_into_force_text") or "").strip()
        if entry and row.get("chunk_kind") != "entry_into_force":
            lines.append(f"Voimaantulo tai siirtymäsäännös: {entry}")
        blocks.append("\n".join(part for part in lines if part))
    return "\n\n".join(blocks)


def route_label(record: dict) -> str:
    question = (record.get("prompt") or "").strip()
    inferred = infer_query_route(question)
    question_type = record.get("question_type")
    answerability = record.get("answerability")

    if answerability == "insufficient_evidence" or question_type == "answerability_refusal":
        if inferred == "temporal_sensitivity":
            return "temporal_insufficient"
        return "answerability_refusal"
    if question_type == "multi_turn_follow_up":
        return inferred
    if question_type in {
        "fact_definition",
        "grounded_answer",
        "scenario_application",
        "statute_localization",
        "temporal_sensitivity",
    }:
        return question_type
    return inferred


def retrieval_route(label: str, question: str) -> str:
    if label == "temporal_insufficient":
        return "temporal_sensitivity"
    if label == "answerability_refusal":
        inferred = infer_query_route(question)
        if inferred == "statute_localization":
            return "statute_localization"
        if inferred == "temporal_sensitivity":
            return "temporal_sensitivity"
        if inferred == "scenario_application":
            return "scenario_application"
        return "grounded_answer"
    return label


def route_instruction(label: str) -> str:
    common = (
        "Vastaa suomeksi. Arvioi ensin riittävätkö annetut lähteet luotettavaan vastaukseen. "
        "Jos lähteet eivät riitä, sano se nimenomaisesti, kuvaa lyhyesti mikä tieto puuttuu, "
        "äläkä käytä ulkopuolista tietoa tai tee oletuksia."
    )
    if label == "statute_localization":
        return (
            common
            + " Jos lähteet riittävät, anna ensisijaisesti tarkka laki sekä pykälä tai momentti ja pidä vastaus lyhyenä."
        )
    if label == "temporal_sensitivity":
        return (
            common
            + " Käsittele vain lähteissä nimenomaisesti näkyviä voimaantulo-, siirtymä-, määräaika- tai muita ajallisia ehtoja. "
            + "Älä päättele voimassaoloa pelkästä lain numerosta, päivämäärästä tai yleisestä taustatiedosta."
        )
    if label == "temporal_insufficient":
        return (
            common
            + " Tämä on ajallisesti herkkä kysymys. Jos lähteissä ei nimenomaisesti näy voimaantuloa, siirtymäsäännöstä, "
            + "määräajan alkua tai loppua, vastaa että annettu aineisto ei riitä."
        )
    if label == "scenario_application":
        return (
            common
            + " Jos lähteet riittävät, anna johtopäätös ensin ja sen jälkeen vain olennaiset ehdot, rajoitukset tai poikkeukset."
        )
    if label == "fact_definition":
        return common + " Jos lähteet riittävät, vastaa lyhyesti ja määritelmäkeskeisesti."
    if label == "answerability_refusal":
        return common + " Tässä erityisesti tärkeää on kalibroitu kieltäytyminen silloin, kun lähteet eivät ratkaise kysymystä."
    return common + " Jos lähteet riittävät, vastaa lyhyesti ja juridisesti täsmällisesti."


def temporal_insufficient_answer() -> str:
    return (
        "Annetut lähteet eivät riitä luotettavaan vastaukseen. "
        "Kysymys edellyttää nimenomaista tietoa voimassaolosta, voimaantulosta, siirtymäsäännöksestä "
        "tai määräajan täsmällisestä alkamisesta tai päättymisestä, mutta sitä ei annetuista lähteistä käy ilmi. "
        "Asiaa ei voi ratkaista luotettavasti ilman kyseistä ajallista sääntelyä."
    )


def build_prompt(question: str, retrieved_rows: list[dict]) -> str:
    return build_context(retrieved_rows) + "\n\nKysymys: " + question.strip()


def conditional_oracle(
    retriever: FinlexHybridRetriever,
    record: dict,
    label: str,
    retrieved_rows: list[dict],
    top_k: int,
) -> tuple[list[dict], bool]:
    if record.get("answerability") != "answerable":
        return retrieved_rows, False
    if label in {"answerability_refusal", "temporal_insufficient", "temporal_sensitivity"}:
        return retrieved_rows, False
    source_doc = record.get("source_doc_number")
    source_sec = section_num_from_text(record.get("source_local_citation", ""))
    if not source_doc or not source_sec:
        return retrieved_rows, False
    if any(is_same_source_section(row, record) for row in retrieved_rows):
        return retrieved_rows, False
    forced = retriever.force_section_chunk(source_doc, source_sec)
    if not forced:
        return retrieved_rows, False
    rows = dedupe_rows([forced] + retrieved_rows)
    return rows[:top_k], True


def fill_same_law_non_temporal(
    retriever: FinlexHybridRetriever,
    record: dict,
    current_rows: list[dict],
    top_k: int,
) -> list[dict]:
    doc = record.get("source_doc_number")
    if not doc:
        return current_rows
    existing = {row.get("chunk_id") for row in current_rows}
    sec = section_num_from_text(record.get("source_local_citation", ""))
    for doc_idx in retriever.docs_by_law.get(doc, []):
        row = retriever.rows[doc_idx]
        if row.get("chunk_id") in existing:
            continue
        if is_temporal_chunk(row):
            continue
        if sec and row_section_num(row) == sec:
            continue
        current_rows.append(row)
        existing.add(row.get("chunk_id"))
        if len(current_rows) >= top_k:
            break
    return current_rows


def build_refusal_context(
    retriever: FinlexHybridRetriever,
    record: dict,
    route: str,
    top_k: int,
) -> list[dict]:
    question = (record.get("prompt") or "").strip()
    retrieved = retriever.retrieve(
        question,
        top_k=max(top_k * 3, 12),
        route=route,
        force_doc_number=record.get("source_doc_number"),
    )
    rows = [hit.row for hit in retrieved]

    if route == "temporal_sensitivity":
        filtered = [row for row in rows if not is_temporal_chunk(row)]
        filtered = fill_same_law_non_temporal(retriever, record, filtered, top_k)
        rows = filtered

    rows = dedupe_rows(rows)
    return rows[:top_k]


def build_temporal_insufficient_variant(
    retriever: FinlexHybridRetriever,
    record: dict,
    top_k: int,
) -> dict | None:
    if record.get("question_type") != "temporal_sensitivity":
        return None
    if record.get("answerability") != "answerable":
        return None

    question = (record.get("prompt") or "").strip()
    retrieved = retriever.retrieve(
        question,
        top_k=max(top_k * 3, 12),
        route="temporal_sensitivity",
        force_doc_number=record.get("source_doc_number"),
    )

    filtered = []
    for hit in retrieved:
        row = hit.row
        if is_same_source_section(row, record):
            continue
        if is_temporal_chunk(row):
            continue
        filtered.append(row)

    filtered = fill_same_law_non_temporal(retriever, record, filtered, top_k)
    filtered = dedupe_rows(filtered)[:top_k]
    if len(filtered) < 2:
        return None

    out_record = copy.deepcopy(record)
    out_record["id"] = f"{record['id']}_rag_temporal_insufficient"
    out_record["instruction"] = route_instruction("temporal_insufficient")
    out_record["prompt"] = build_prompt(question, filtered)
    out_record["answer"] = temporal_insufficient_answer()
    out_record["answerability"] = "insufficient_evidence"
    out_record["rag_sft_variant"] = "temporal_insufficient_synthetic"
    out_record["retrieval_route"] = "temporal_sensitivity"
    out_record["retrieval_label"] = "temporal_insufficient"
    out_record["retrieval_top_k"] = top_k
    out_record["oracle_inserted"] = False
    out_record["retrieved_chunks"] = [
        {
            "chunk_id": row.get("chunk_id"),
            "chunk_kind": row.get("chunk_kind"),
            "doc_number": row.get("doc_number"),
            "full_citation": row.get("full_citation"),
        }
        for row in filtered
    ]
    return out_record


def materialize_record(
    retriever: FinlexHybridRetriever,
    record: dict,
    top_k: int,
    oracle_mode: str,
) -> tuple[dict, bool]:
    question = (record.get("prompt") or "").strip()
    label = route_label(record)
    route = retrieval_route(label, question)

    if record.get("answerability") == "insufficient_evidence":
        retrieved_rows = build_refusal_context(retriever, record, route, top_k)
        oracle_inserted = False
    else:
        retrieved = retriever.retrieve(
            question,
            top_k=top_k,
            route=route,
            force_doc_number=record.get("source_doc_number"),
        )
        retrieved_rows = [hit.row for hit in retrieved]
        oracle_inserted = False
        if oracle_mode == "conditional":
            retrieved_rows, oracle_inserted = conditional_oracle(retriever, record, label, retrieved_rows, top_k)

    out_record = copy.deepcopy(record)
    out_record["instruction"] = route_instruction(label)
    out_record["prompt"] = build_prompt(question, retrieved_rows)
    out_record["retrieval_route"] = route
    out_record["retrieval_label"] = label
    out_record["retrieval_top_k"] = top_k
    out_record["oracle_inserted"] = oracle_inserted
    out_record["retrieved_chunks"] = [
        {
            "chunk_id": row.get("chunk_id"),
            "chunk_kind": row.get("chunk_kind"),
            "doc_number": row.get("doc_number"),
            "full_citation": row.get("full_citation"),
        }
        for row in retrieved_rows
    ]
    return out_record, oracle_inserted


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_stats.json")

    retriever = FinlexHybridRetriever.from_jsonl(
        args.chunks_jsonl,
        allowed_splits=set(args.allowed_chunk_splits) if args.allowed_chunk_splits else None,
    )
    records = load_records(args.input_jsonl, args.max_samples)

    rows_out: list[dict] = []
    oracle_hits = 0
    retrieval_labels: dict[str, int] = {}
    retrieval_routes: dict[str, int] = {}
    base_rows = 0
    refusal_rows = 0
    refusal_upsampled = 0
    temporal_synthetic = 0

    for record in records:
        materialized, oracle_inserted = materialize_record(retriever, record, args.top_k, args.oracle_mode)
        rows_out.append(materialized)
        base_rows += 1
        retrieval_labels[materialized["retrieval_label"]] = retrieval_labels.get(materialized["retrieval_label"], 0) + 1
        retrieval_routes[materialized["retrieval_route"]] = retrieval_routes.get(materialized["retrieval_route"], 0) + 1
        oracle_hits += int(oracle_inserted)

        if record.get("answerability") == "insufficient_evidence":
            refusal_rows += 1
            for copy_idx in range(1, max(args.refusal_oversample_factor, 1)):
                dup = copy.deepcopy(materialized)
                dup["id"] = f"{materialized['id']}_rag_refusal_dup{copy_idx}"
                dup["rag_sft_variant"] = "refusal_upsample"
                rows_out.append(dup)
                refusal_upsampled += 1
                retrieval_labels[dup["retrieval_label"]] = retrieval_labels.get(dup["retrieval_label"], 0) + 1
                retrieval_routes[dup["retrieval_route"]] = retrieval_routes.get(dup["retrieval_route"], 0) + 1

        if args.add_temporal_insufficient:
            synthetic = build_temporal_insufficient_variant(retriever, record, args.top_k)
            if synthetic is not None:
                rows_out.append(synthetic)
                temporal_synthetic += 1
                retrieval_labels[synthetic["retrieval_label"]] = retrieval_labels.get(synthetic["retrieval_label"], 0) + 1
                retrieval_routes[synthetic["retrieval_route"]] = retrieval_routes.get(synthetic["retrieval_route"], 0) + 1

    write_jsonl(args.output_jsonl, rows_out)

    stats = {
        "input_jsonl": str(args.input_jsonl),
        "chunks_jsonl": str(args.chunks_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "rows_total": len(rows_out),
        "rows_base": base_rows,
        "top_k": args.top_k,
        "allowed_chunk_splits": args.allowed_chunk_splits,
        "oracle_mode": args.oracle_mode,
        "oracle_insertions": oracle_hits,
        "refusal_rows_base": refusal_rows,
        "refusal_oversample_factor": args.refusal_oversample_factor,
        "refusal_upsampled_rows_added": refusal_upsampled,
        "temporal_insufficient_rows_added": temporal_synthetic,
        "retrieval_label_distribution": retrieval_labels,
        "retrieval_route_distribution": retrieval_routes,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output_jsonl": str(args.output_jsonl),
                "stats_json": str(stats_path),
                "rows_total": len(rows_out),
                "oracle_insertions": oracle_hits,
                "temporal_insufficient_rows_added": temporal_synthetic,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
