#!/usr/bin/env python3
"""Unified Finlex-Instruct cleaning pipeline.

This script replaces the older staged cleaners:

- clean_finlex_instruct_teacher_dataset.py
- clean_finlex_instruct_teacher_dataset_enhanced.py
- clean_finlex_instruct_teacher_dataset_v3.py
- repair_finlex_statute_localization_citations_v4.py
- repair_finlex_content_citations_v5.py
- clean_finlex_instruct_teacher_dataset_v6.py
- clean_finlex_instruct_teacher_dataset_v7.py
- clean_finlex_instruct_teacher_dataset_v8.py

It supports two workflows:

1. ``accepted_teacher``:
   Early deterministic cleanup for raw accepted teacher output.
2. ``merged_final``:
   Full late-stage cleanup that reproduces the final merged dataset behavior.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_chunks_v0.jsonl"
DEFAULT_PARSED = REPO_ROOT / "data_processed" / "finlex_parsed" / "finlex_statutes_fi.jsonl"

DEFAULT_ACCEPTED_INPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_generated.jsonl"
)
DEFAULT_ACCEPTED_OUTPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_cleaned.jsonl"
)

DEFAULT_MERGED_INPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_v8.jsonl"
)
DEFAULT_MERGED_OUTPUT = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_merged_balancefill_cleaned_final.jsonl"
)

CURRENT_VALIDITY_QUESTION_RE = re.compile(
    r"(voimassa nyt|voimassa tällä hetkellä|vielä voimassa|voimassa nykytilanteessa|nykytilanteessa)",
    re.IGNORECASE,
)
CURRENT_VALIDITY_AFFIRM_RE = re.compile(
    r"(on edelleen voimassa|on yhä voimassa|säännös on voimassa|laki on voimassa|on voimassa)",
    re.IGNORECASE,
)
EXPLICIT_REFUSAL_RE = re.compile(
    r"^Annettu lakiteksti ei yksin riitä luotettavaan vastaukseen\.",
    re.IGNORECASE,
)
TEMPORAL_PROMPT_RE = re.compile(
    r"(voimassa|voimaantul|tuli voimaan|tulivat voimaan|astui voimaan|astunut voimaan|nykyään|edelleen|milloin.*voimaan|ennen kuin .* voimaan)",
    re.IGNORECASE,
)
TEMPORAL_ANSWER_CLAIM_RE = re.compile(
    r"(voimassa|voimaantul|tuli voimaan|tulivat voimaan|astui voimaan|astunut voimaan|ol[eiu]t voimassa|voimaan tulleen lain|antopäivästä lähtien|nykyistä voimassa olevaa|voimaantulon jälkeen)",
    re.IGNORECASE,
)
TEMPORAL_TAIL_RE = re.compile(
    r"(?:\s+)?Säännös on voimassa lain voimaantulosta .*? alkaen\.$"
)

DANGLING_LOCALIZATION_PROMPTS = {
    "Onko tälle asialle oma pykälä tai momentti?",
    "Missä kohdassa säädetään tästä nimenomaisesti?",
    "Mihin lainkohtaan pitäisi katsoa ensin?",
}

BASE_TYPO_FIXES = {
    "Saaanko": "Saanko",
}

MANUAL_DROP_RULES = {
    "train_housing_fact_definition_supp_0061_v03": "citation_overreach_from_manual_review",
    "train_housing_grounded_answer_supp_0064_v08": "citation_mismatch_from_manual_review",
    "train_housing_scenario_application_supp_0016_v06": "near_duplicate_from_manual_review",
}

TARGET_CONTENT_QTYPES = {"fact_definition", "grounded_answer", "scenario_application"}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
LOCATION_CUE_RE = re.compile(r"(\d+/\d+|\d+\s*§|pykäl|mom\.|momentti|momentissa|luku|luvussa)", re.IGNORECASE)
LOCATION_VERB_RE = re.compile(
    r"(säädet|löytyy|löytyvät|löydy|määritell|määritel|asia löytyy|asia on säädetty|asiasta säädetään)",
    re.IGNORECASE,
)
LOCALIZATION_EXPLANATION_RE = re.compile(
    r",\s*(jossa|joka|jonka|jonka mukaan|jossa säädetään|jossa määritellään|jossa luetellaan|mikä|määrittelee|määritellään|luetellaan)",
    re.IGNORECASE,
)

V6_TEXT_REPLACEMENTS = [
    ("rekisteröityty", "rekisteröity", "prompt_typo::rekisteröityty"),
    ("leskeneläketta", "leskeneläkettä", "answer_typo::leskeneläketta"),
    ("vuokrataloja tai vuokrataloja", "vuokrataloja", "answer_typo::vuokrataloja_tai_vuokrataloja"),
    ("säädetty laista", "säädetty laissa", "answer_typo::säädetty_laista"),
]

V7_TYPO_REPLACEMENTS = [
    (
        re.compile(r"\btyösuhte\b"),
        "työsuhde",
        "token_fix::tyosuhte",
    ),
]
V7_STRING_REPLACEMENTS = [
    (
        "tiedon lähde ja merkinnyt henkilö",
        "tiedon lähde ja merkinnän tehnyt henkilö",
        "phrase_fix::tiedon_lahde_merkinnyt_henkilo",
    ),
    (
        "tietolähde ja merkinnyt henkilö",
        "tietolähde ja merkinnän tehnyt henkilö",
        "phrase_fix::tietolahde_merkinnyt_henkilo",
    ),
]
V7_OVERREACH_SENTENCE_REPLACEMENTS = [
    (
        " Säännös koskee tilanteita, joissa tukea on myönnetty aiemmin tai samanaikaisesti muun lain nojalla.",
        "",
        "answer_trim::valtiontuki_scope_sentence",
    ),
    (
        " Tämä määritelmä on voimassa riippumatta siitä, onko kyseessä suomalainen vai ulkomainen luotonvälittäjä.",
        "",
        "answer_trim::luotonantajan_asiamies_scope_sentence",
    ),
    (
        " Määritelmä on voimassa riippumatta siitä, onko kyseessä suomalainen vai ulkomainen luotonvälittäjä.",
        "",
        "answer_trim::luotonantajan_asiamies_scope_sentence_variant",
    ),
    (
        " Määritelmä perustuu suoraan lain 2 §:n neljänteen momenttiin.",
        "",
        "answer_trim::luotonantajan_asiamies_meta_sentence",
    ),
    (
        " Tämä tarkoittaa, että henkilöstön on noudatettava alueen antamia ohjeita ja toimia työsopimuslain tarkoittamalla tavalla tai muun sopimuksen perusteella alueen alaisuudessa.",
        "",
        "answer_trim::hyvinvointialue_tyovoima_explanation",
    ),
]

RELABEL_TO_FACT_DEFINITION_IDS = {
    "train_employment_temporal_sensitivity_10271_v02",
}

V8_ANSWER_TRIMS = [
    (
        " Muuhun oikaisuvaatimuksesta annettuun päätökseen saa kuitenkin hakea muutosta valittamalla hallintolainkäyttölain mukaisesti.",
        "",
        "answer_trim::oikaisuvaatimus_other_appeal_sentence",
    ),
    (
        " Lisäksi vuokralaisen valintaa tai hyväksymistä koskevaan päätökseen ei saa hakea valittamalla muutosta.",
        "",
        "answer_trim::oikaisuvaatimus_vuokralainen_sentence_variant1",
    ),
    (
        " Poikkeuksena on myös se, että vuokralaisen valintaa tai hyväksymistä koskevaan päätökseen ei saa hakea muutosta valittamalla.",
        "",
        "answer_trim::oikaisuvaatimus_vuokralainen_sentence_variant2",
    ),
    (
        " Vuokralaisen valintaa tai hyväksymistä koskevaan päätökseen ei myöskään saa hakea valittamalla muutosta.",
        "",
        "answer_trim::oikaisuvaatimus_vuokralainen_sentence_variant3",
    ),
    (
        " Poikkeuksena on myös se, että vuokralaisen valintaa tai hyväksymistä koskevaan päätökseen ei saa hakea valittamalla muutosta.",
        "",
        "answer_trim::oikaisuvaatimus_vuokralainen_sentence_variant4",
    ),
    (
        " Tämä estää saman hankkeen rahoittamisen useammalla valtion tuella.",
        "",
        "answer_trim::valtiontuki_summary_sentence",
    ),
    (
        " Valtiokonttorilla on kuitenkin yleensä oikeus periä korvaus takaisin korkoineen, ellei poikkeusperusteita ole.",
        "",
        "answer_trim::valtiokonttori_recovery_sentence",
    ),
    (
        " Tämä vaatimus on osa laajempaa velvoitetta merkitä asiakirjaan myös muun muassa luovutetut tiedot, vastaanottaja ja käyttötarkoitus.",
        "",
        "answer_trim::asiakasasiakirja_extra_sentence",
    ),
    (
        " Ilman näitä merkintöjä luovutus ei täytä lain asettamia dokumentointivaatimuksia.",
        "",
        "answer_trim::asiakasasiakirja_documentation_sentence",
    ),
    (
        " Luotettavuuden arvioimiseksi voidaan selvittää tiettyjä seikkoja myös kyseiseen henkilöön kytkeytyvistä yrityksistä.",
        "",
        "answer_trim::luotettavuus_linked_companies_sentence",
    ),
    (
        " Tämä määritelmä erottaa luotonantajan asiamiehen muista luotonvälittäjistä toimintatavan perusteella.",
        "",
        "answer_trim::luotonantajan_asiamies_extra_sentence",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["accepted_teacher", "merged_final"],
        default="merged_final",
        help="Cleaning workflow to run.",
    )
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--parsed-jsonl", type=Path, default=DEFAULT_PARSED)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--stats-json", type=Path)
    parser.add_argument("--dropped-jsonl", type=Path)
    parser.add_argument(
        "--min-donor-count",
        type=int,
        default=2,
        help="Minimum number of donor rows required for consensus citation repair.",
    )
    parser.add_argument(
        "--disable-standard-dedupe",
        action="store_true",
        help="Skip exact normalized prompt dedupe for standard samples.",
    )
    parser.add_argument(
        "--disable-multi-turn-dedupe",
        action="store_true",
        help="Skip exact normalized prompt dedupe for multi-turn samples.",
    )
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if args.mode == "accepted_teacher":
        input_jsonl = args.input_jsonl or DEFAULT_ACCEPTED_INPUT
        output_jsonl = args.output_jsonl or DEFAULT_ACCEPTED_OUTPUT
    else:
        input_jsonl = args.input_jsonl or DEFAULT_MERGED_INPUT
        output_jsonl = args.output_jsonl or DEFAULT_MERGED_OUTPUT

    stats_json = args.stats_json or output_jsonl.with_name(output_jsonl.stem + "_stats.json")
    dropped_jsonl = args.dropped_jsonl or output_jsonl.with_name(output_jsonl.stem + "_dropped.jsonl")
    return input_jsonl, output_jsonl, stats_json, dropped_jsonl


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def normalized(text: str) -> str:
    return normalize_ws((text or "").lower())


def citation_has_structure(citation: str) -> bool:
    lowered = (citation or "").lower()
    return " mom." in lowered or lowered.endswith(" momentti") or " kohta" in lowered


def is_section_level_only(citations: list[str]) -> bool:
    if len(citations) != 1:
        return False
    return not citation_has_structure(citations[0])


def unique_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def load_chunks(path: Path) -> dict[str, dict]:
    chunks = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            chunks[row["chunk_id"]] = row
    return chunks


def apply_base_typo_fixes(text: str, stats: Counter) -> str:
    updated = text or ""
    for old, new in BASE_TYPO_FIXES.items():
        count = updated.count(old)
        if count:
            updated = updated.replace(old, new)
            stats["rewritten::base_typo_replacements"] += count
    return updated


def normalize_citation(citation: str) -> tuple[str, bool]:
    text = normalize_ws(citation)
    match = re.match(r"^(?P<title>[^\d].*?)\s+(?P<doc>\d+/\d+),\s*(?P<rest>.+)$", text)
    if match:
        normalized_text = f"{match.group('doc')} {match.group('title')}, {match.group('rest')}"
        return normalized_text, normalized_text != text
    return text, text != (citation or "")


def build_section_level_citation(row: dict) -> str | None:
    doc_number = normalize_ws(row.get("source_doc_number", ""))
    doc_title = normalize_ws(row.get("source_doc_title", ""))
    local_citation = normalize_ws(row.get("source_local_citation", ""))
    if not (doc_number and doc_title and local_citation):
        return None
    return f"{doc_number} {doc_title}, {local_citation}"


def section_local_citation(section: dict) -> str:
    prefix = " ".join(
        normalize_ws(node.get("num", ""))
        for node in section.get("path", [])
        if normalize_ws(node.get("num", ""))
    ).strip()
    section_num = normalize_ws(section.get("num", ""))
    return " ".join(part for part in [prefix, section_num] if part).strip()


def load_actual_moment_counts(path: Path) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for section in row.get("sections", []):
                local_citation = section_local_citation(section)
                actual_count = section.get("subsection_count") or section.get("paragraph_count") or 0
                counts[(row["doc_number"], local_citation)] = int(actual_count)
    return counts


def sync_messages(
    row: dict,
    *,
    original_prompt: str | None = None,
    original_answer: str | None = None,
    apply_surface_to_all: bool = False,
) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return

    if apply_surface_to_all:
        for message in messages:
            content = message.get("content", "")
            content = apply_v6_prompt_replacements(content, Counter())
            content = apply_v6_answer_replacements(content, Counter())
            content = apply_v7_surface_replacements(content, Counter())
            message["content"] = content

    if row.get("dialogue_turns", 1) <= 1:
        user_synced = False
        assistant_synced = False
        for message in messages:
            if message.get("role") == "user" and not user_synced:
                message["content"] = row.get("prompt", "")
                user_synced = True
            elif message.get("role") == "assistant" and not assistant_synced:
                message["content"] = row.get("answer", "")
                assistant_synced = True
        return

    last_user_index = None
    last_assistant_index = None
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
        elif message.get("role") == "assistant":
            last_assistant_index = index

    if last_user_index is not None:
        if original_prompt is None or messages[last_user_index].get("content", "") == original_prompt:
            messages[last_user_index]["content"] = row.get("prompt", "")
    if last_assistant_index is not None:
        if original_answer is None or messages[last_assistant_index].get("content", "") == original_answer:
            messages[last_assistant_index]["content"] = row.get("answer", "")


def clean_row_base(row: dict, stats: Counter) -> dict:
    cleaned = copy.deepcopy(row)
    for field in ("prompt", "answer", "instruction", "source_citation", "source_local_citation"):
        if field in cleaned and isinstance(cleaned[field], str):
            cleaned[field] = apply_base_typo_fixes(cleaned[field], stats)

    if isinstance(cleaned.get("messages"), list):
        for message in cleaned["messages"]:
            message["content"] = apply_base_typo_fixes(message.get("content", ""), stats)

    normalized_citations = []
    for citation in cleaned.get("gold_citations", []):
        normalized_text, changed = normalize_citation(citation)
        if changed:
            stats["rewritten::citation_normalized_items"] += 1
        normalized_citations.append(normalized_text)
    cleaned["gold_citations"] = unique_preserve_order(normalized_citations)

    if cleaned.get("negative_sample"):
        section_citation = build_section_level_citation(cleaned)
        if section_citation and cleaned["gold_citations"] != [section_citation]:
            cleaned["gold_citations"] = [section_citation]
            stats["rewritten::negative_citations_collapsed_to_section_level"] += 1

    for field in ("source_citation", "source_local_citation"):
        if field in cleaned and isinstance(cleaned[field], str) and cleaned[field].strip():
            normalized_text, changed = normalize_citation(cleaned[field])
            if changed:
                stats[f"rewritten::{field}_normalized"] += 1
            cleaned[field] = normalized_text

    return cleaned


def should_drop_temporal_current_validity(row: dict) -> bool:
    if row.get("question_type") != "temporal_sensitivity":
        return False
    prompt = row.get("prompt", "")
    answer = row.get("answer", "")
    if not CURRENT_VALIDITY_QUESTION_RE.search(prompt):
        return False
    if EXPLICIT_REFUSAL_RE.search(answer):
        return False
    return bool(CURRENT_VALIDITY_AFFIRM_RE.search(answer))


def should_drop_dangling_localization(row: dict) -> bool:
    if row.get("question_type") != "statute_localization":
        return False
    prompt = normalize_ws(row.get("prompt", ""))
    return prompt in DANGLING_LOCALIZATION_PROMPTS


def should_drop_temporal_grounding_risk(row: dict, chunks: dict[str, dict]) -> bool:
    if row.get("question_type") != "temporal_sensitivity":
        return False
    prompt = row.get("prompt", "")
    answer = row.get("answer", "")
    if not TEMPORAL_PROMPT_RE.search(prompt):
        return False
    if EXPLICIT_REFUSAL_RE.search(answer):
        return False
    if not TEMPORAL_ANSWER_CLAIM_RE.search(answer):
        return False

    chunk = chunks.get(row.get("source_chunk_id"))
    if chunk is None:
        return False

    return not bool(normalize_ws(chunk.get("entry_into_force_text", "")))


def make_drop_payload(row: dict, reason: str, keeper_id: str | None = None) -> dict:
    payload = {
        "id": row.get("id"),
        "reason": reason,
        "domain": row.get("domain"),
        "question_type": row.get("question_type"),
        "request_kind": row.get("request_kind", "standard"),
        "source_citation": row.get("source_citation", ""),
        "prompt": row.get("prompt", ""),
        "answer": row.get("answer", ""),
        "gold_citations": row.get("gold_citations", []),
    }
    if keeper_id:
        payload["keeper_id"] = keeper_id
    return payload


def core_clean_rows(rows: list[dict], chunks: dict[str, dict], stats: Counter, dropped_rows: list[dict]) -> list[dict]:
    cleaned_rows: list[dict] = []
    for row in rows:
        if should_drop_temporal_current_validity(row):
            stats["dropped::temporal_current_validity_requires_refusal"] += 1
            dropped_rows.append(make_drop_payload(row, "temporal_current_validity_requires_refusal"))
            continue
        if should_drop_dangling_localization(row):
            stats["dropped::dangling_statute_localization_prompt"] += 1
            dropped_rows.append(make_drop_payload(row, "dangling_statute_localization_prompt"))
            continue
        if should_drop_temporal_grounding_risk(row, chunks):
            stats["dropped::temporal_grounding_risk_without_entry_into_force_text"] += 1
            dropped_rows.append(
                make_drop_payload(row, "temporal_grounding_risk_without_entry_into_force_text")
            )
            continue
        cleaned_rows.append(clean_row_base(row, stats))
    return cleaned_rows


def prompt_group_key(row: dict) -> tuple[str, str, str, str]:
    return (
        row.get("domain", ""),
        row.get("question_type", ""),
        row.get("source_citation", ""),
        normalized(row.get("prompt", "")),
    )


def keeper_score_standard(row: dict) -> tuple[int, int, int, str]:
    citations = row.get("gold_citations", [])
    has_structured_citation = any(citation_has_structure(citation) for citation in citations)
    is_supplement = "_supp_" in row.get("id", "")
    return (
        0 if has_structured_citation else 1,
        len(citations),
        1 if is_supplement else 0,
        row.get("id", ""),
    )


def manual_drop_and_standard_dedupe(
    rows: list[dict],
    stats: Counter,
    dropped_rows: list[dict],
    *,
    disable_standard_dedupe: bool,
) -> list[dict]:
    surviving_rows = []
    for row in rows:
        reason = MANUAL_DROP_RULES.get(row.get("id", ""))
        if reason:
            stats[f"dropped::{reason}"] += 1
            dropped_rows.append(make_drop_payload(row, reason))
            continue
        surviving_rows.append(row)

    if disable_standard_dedupe:
        return surviving_rows

    prompt_groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in surviving_rows:
        if row.get("request_kind", "standard") == "standard":
            prompt_groups[prompt_group_key(row)].append(row)

    keeper_ids: set[str] = set()
    for items in prompt_groups.values():
        if len(items) == 1:
            keeper_ids.add(items[0]["id"])
            continue
        stats["standard_dedupe_clusters"] += 1
        keeper = min(items, key=keeper_score_standard)
        keeper_ids.add(keeper["id"])
        for row in items:
            if row["id"] == keeper["id"]:
                continue
            stats["dropped::exact_normalized_prompt_duplicate"] += 1
            dropped_rows.append(
                make_drop_payload(
                    row,
                    "exact_normalized_prompt_duplicate",
                    keeper_id=keeper["id"],
                )
            )

    final_rows = []
    for row in surviving_rows:
        if row.get("request_kind", "standard") != "standard" or row["id"] in keeper_ids:
            final_rows.append(row)
    return final_rows


def trim_temporal_tail(row: dict) -> tuple[dict, bool]:
    updated = copy.deepcopy(row)
    answer = updated.get("answer", "")
    new_answer = TEMPORAL_TAIL_RE.sub("", answer).strip()
    if new_answer == answer:
        return updated, False
    updated["answer"] = new_answer
    sync_messages(updated, original_answer=answer)
    return updated, True


def is_multi_turn(row: dict) -> bool:
    return (
        row.get("request_kind") == "multi_turn"
        or row.get("question_type") == "multi_turn_follow_up"
        or row.get("dialogue_turns", 1) > 1
    )


def keeper_score_multi_turn(row: dict) -> tuple[int, int, str]:
    citations = row.get("gold_citations", [])
    has_structured_citation = any(citation_has_structure(citation) for citation in citations)
    return (
        0 if has_structured_citation else 1,
        len(citations),
        row.get("id", ""),
    )


def temporal_tail_and_multi_turn_dedupe(
    rows: list[dict],
    stats: Counter,
    dropped_rows: list[dict],
    *,
    disable_multi_turn_dedupe: bool,
) -> list[dict]:
    rewritten_rows = []
    for row in rows:
        if row.get("question_type") == "temporal_sensitivity":
            updated, changed = trim_temporal_tail(row)
            if changed:
                stats["rewritten::temporal_tail_removed"] += 1
            rewritten_rows.append(updated)
        else:
            rewritten_rows.append(row)

    if disable_multi_turn_dedupe:
        return rewritten_rows

    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in rewritten_rows:
        if is_multi_turn(row):
            groups[prompt_group_key(row)].append(row)

    keeper_ids: set[str] = set()
    for items in groups.values():
        if len(items) == 1:
            keeper_ids.add(items[0]["id"])
            continue
        stats["multi_turn_dedupe_clusters"] += 1
        keeper = min(items, key=keeper_score_multi_turn)
        keeper_ids.add(keeper["id"])
        for row in items:
            if row["id"] == keeper["id"]:
                continue
            stats["dropped::exact_normalized_prompt_duplicate_multi_turn"] += 1
            dropped_rows.append(
                make_drop_payload(
                    row,
                    "exact_normalized_prompt_duplicate_multi_turn",
                    keeper_id=keeper["id"],
                )
            )

    final_rows = []
    for row in rewritten_rows:
        if not is_multi_turn(row) or row["id"] in keeper_ids:
            final_rows.append(row)
    return final_rows


def repair_statute_localization_citations(
    rows: list[dict],
    actual_moment_counts: dict[tuple[str, str], int],
    stats: Counter,
) -> list[dict]:
    output_rows = []
    for row in rows:
        updated = copy.deepcopy(row)
        actual_moment_count = actual_moment_counts.get(
            (row.get("source_doc_number", ""), row.get("source_local_citation", "")),
            0,
        )
        should_repair = (
            row.get("question_type") == "statute_localization"
            and not row.get("negative_sample")
            and is_section_level_only(row.get("gold_citations", []))
            and actual_moment_count > 1
        )
        if should_repair:
            base = build_section_level_citation(row)
            if base:
                updated["gold_citations"] = [
                    f"{base} {moment_index} mom."
                    for moment_index in range(1, actual_moment_count + 1)
                ]
                stats["rewritten::statute_localization_citations_expanded_to_all_moments"] += 1
        output_rows.append(updated)
    return output_rows


def content_group_key(row: dict) -> tuple[str, str, str]:
    return (
        row.get("domain", ""),
        row.get("question_type", ""),
        row.get("source_citation", ""),
    )


def repair_content_citations(rows: list[dict], stats: Counter, *, min_donor_count: int) -> list[dict]:
    grouped_rows: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("question_type") in TARGET_CONTENT_QTYPES and not row.get("negative_sample"):
            grouped_rows[content_group_key(row)].append(row)

    consensus_by_group: dict[tuple[str, str, str], list[str]] = {}
    for key, items in grouped_rows.items():
        donor_counter: Counter[tuple[str, ...]] = Counter()
        target_rows = 0
        for row in items:
            citations = row.get("gold_citations", [])
            if is_section_level_only(citations):
                target_rows += 1
            elif citations and any(citation_has_structure(citation) for citation in citations):
                donor_counter[tuple(citations)] += 1
        if target_rows == 0 or len(donor_counter) != 1:
            continue
        citation_tuple, donor_count = next(iter(donor_counter.items()))
        if donor_count < min_donor_count:
            continue
        consensus_by_group[key] = list(citation_tuple)

    output_rows = []
    for row in rows:
        updated = copy.deepcopy(row)
        key = content_group_key(row)
        if (
            row.get("question_type") in TARGET_CONTENT_QTYPES
            and not row.get("negative_sample")
            and is_section_level_only(row.get("gold_citations", []))
            and key in consensus_by_group
        ):
            updated["gold_citations"] = consensus_by_group[key]
            stats[f"rewritten::content_citations_repaired::{row.get('question_type', '')}"] += 1
        output_rows.append(updated)
    return output_rows


def apply_v6_prompt_replacements(text: str, stats: Counter) -> str:
    updated = text or ""
    for old, new, stat_key in V6_TEXT_REPLACEMENTS:
        if old == "rekisteröityty" and old in updated:
            updated = updated.replace(old, new)
            stats[f"rewritten::{stat_key}"] += 1
    return updated


def apply_v6_answer_replacements(text: str, stats: Counter) -> str:
    updated = text or ""
    for old, new, stat_key in V6_TEXT_REPLACEMENTS:
        if old != "rekisteröityty" and old in updated:
            updated = updated.replace(old, new)
            stats[f"rewritten::{stat_key}"] += 1
    return updated


def sentence_score(sentence: str) -> tuple[int, int]:
    score = 0
    if LOCATION_CUE_RE.search(sentence):
        score += 10
    if LOCATION_VERB_RE.search(sentence):
        score += 20
    if "laissa" in sentence.lower() or re.search(r"\(\d+/\d+\)", sentence):
        score += 5
    return (score, len(sentence))


def shorten_statute_localization_answer(answer: str, stats: Counter) -> str:
    text = normalize_ws(answer)
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
    if len(sentences) <= 1:
        return text

    first_sentence = sentences[0]
    if LOCATION_CUE_RE.search(first_sentence):
        shortened = first_sentence
        best_index = 0
    else:
        best_index = 0
        best_score = (-1, -1)
        for index, sentence in enumerate(sentences):
            score = sentence_score(sentence)
            if score > best_score:
                best_score = score
                best_index = index
        shortened = sentences[best_index]

    if shortened != text:
        stats["rewritten::statute_localization_shortened"] += 1
        if best_index == 0:
            stats["rewritten::statute_localization_shortened::selected_first_sentence"] += 1
        else:
            stats["rewritten::statute_localization_shortened::selected_later_sentence"] += 1
    return shortened


def surface_clean_v6(rows: list[dict], stats: Counter) -> list[dict]:
    output_rows = []
    for row in rows:
        updated = copy.deepcopy(row)
        original_prompt = updated.get("prompt", "")
        original_answer = updated.get("answer", "")

        updated["prompt"] = apply_v6_prompt_replacements(original_prompt, stats)
        updated["answer"] = apply_v6_answer_replacements(original_answer, stats)

        if updated.get("question_type") == "statute_localization":
            updated["answer"] = shorten_statute_localization_answer(updated.get("answer", ""), stats)

        if updated.get("prompt", "") != original_prompt or updated.get("answer", "") != original_answer:
            sync_messages(
                updated,
                original_prompt=original_prompt,
                original_answer=original_answer,
                apply_surface_to_all=True,
            )
        output_rows.append(updated)
    return output_rows


def apply_v7_surface_replacements(text: str, stats: Counter) -> str:
    updated = text or ""
    for pattern, replacement, stat_key in V7_TYPO_REPLACEMENTS:
        updated, count = pattern.subn(replacement, updated)
        if count:
            stats[f"rewritten::{stat_key}"] += count
    for old, new, stat_key in V7_STRING_REPLACEMENTS:
        count = updated.count(old)
        if count:
            updated = updated.replace(old, new)
            stats[f"rewritten::{stat_key}"] += count
    return updated


def apply_overreach_trims_v7(text: str, stats: Counter) -> str:
    updated = text or ""
    for old, new, stat_key in V7_OVERREACH_SENTENCE_REPLACEMENTS:
        count = updated.count(old)
        if count:
            updated = updated.replace(old, new)
            stats[f"rewritten::{stat_key}"] += count
    return normalize_ws(updated)


def concise_localization_answer(row: dict) -> str:
    citation = build_section_level_citation(row)
    if not citation:
        return normalize_ws(row.get("answer", ""))
    templates = [
        "Asia löytyy kohdasta {citation}.",
        "Katso kohta {citation}.",
        "Säännös löytyy kohdasta {citation}.",
        "Tämä löytyy kohdasta {citation}.",
    ]
    template_index = sum(ord(char) for char in (row.get("id", "") or "")) % len(templates)
    return templates[template_index].format(citation=citation)


def targeted_clean_v7(rows: list[dict], stats: Counter) -> list[dict]:
    output_rows = []
    for row in rows:
        updated = copy.deepcopy(row)
        original_prompt = updated.get("prompt", "")
        original_answer = updated.get("answer", "")

        updated["prompt"] = apply_v7_surface_replacements(original_prompt, stats)
        updated["answer"] = apply_v7_surface_replacements(original_answer, stats)
        updated["answer"] = apply_overreach_trims_v7(updated["answer"], stats)

        if (
            updated.get("question_type") == "statute_localization"
            and LOCALIZATION_EXPLANATION_RE.search(updated.get("answer", ""))
            and updated.get("source_doc_number")
            and updated.get("source_doc_title")
            and updated.get("source_local_citation")
        ):
            updated["answer"] = concise_localization_answer(updated)
            stats["rewritten::statute_localization_concise_rewrite"] += 1

        if updated.get("prompt", "") != original_prompt or updated.get("answer", "") != original_answer:
            sync_messages(
                updated,
                original_prompt=original_prompt,
                original_answer=original_answer,
                apply_surface_to_all=True,
            )
        output_rows.append(updated)
    return output_rows


def apply_answer_trims_v8(answer: str, stats: Counter) -> str:
    updated = answer or ""
    for old, new, stat_key in V8_ANSWER_TRIMS:
        count = updated.count(old)
        if count:
            updated = updated.replace(old, new)
            stats[f"rewritten::{stat_key}"] += count
    return normalize_ws(updated)


def maybe_trim_oikaisuvaatimus_citations(row: dict, stats: Counter) -> None:
    prompt = row.get("prompt", "")
    answer = row.get("answer", "")
    citations = row.get("gold_citations", [])
    if (
        row.get("source_doc_number") == "604/2001"
        and "8 §:n nojalla" in prompt
        and answer.startswith("Ei,")
        and "Muuhun oikaisuvaatimuksesta annettuun päätökseen" not in answer
        and "Vuokralaisen valintaa" not in answer
        and "Poikkeuksena on myös se" not in answer
        and len(citations) >= 1
    ):
        row["gold_citations"] = [citations[0]]
        stats["rewritten::oikaisuvaatimus_citations_trimmed_to_main_moment"] += 1


def should_drop_temporal_comparison(row: dict) -> bool:
    if row.get("question_type") != "temporal_sensitivity":
        return False
    prompt = (row.get("prompt") or "").lower()
    return "ennen vai jälkeen" in prompt or "suhteessa lakiin" in prompt


def should_collapse_localization_citations(row: dict) -> bool:
    if row.get("question_type") != "statute_localization":
        return False
    citations = row.get("gold_citations", [])
    if len(citations) <= 1:
        return False
    answer = (row.get("answer") or "").lower()
    if "mom." in answer or "moment" in answer or "kohta" in answer:
        return False
    return build_section_level_citation(row) is not None


def targeted_clean_v8(rows: list[dict], stats: Counter, dropped_rows: list[dict]) -> list[dict]:
    output_rows = []
    for row in rows:
        if should_drop_temporal_comparison(row):
            stats["dropped::temporal_law_change_comparison_unreliably_answered"] += 1
            dropped_rows.append(
                make_drop_payload(row, "temporal_law_change_comparison_unreliably_answered")
            )
            continue

        updated = copy.deepcopy(row)
        original_prompt = updated.get("prompt", "")
        original_answer = updated.get("answer", "")

        updated["answer"] = apply_answer_trims_v8(updated.get("answer", ""), stats)

        if updated.get("id") in RELABEL_TO_FACT_DEFINITION_IDS:
            updated["question_type"] = "fact_definition"
            updated["base_question_type"] = "fact_definition"
            updated["instruction"] = "Vastaa suomeksi lyhyesti."
            stats["rewritten::temporal_relabel_to_fact_definition"] += 1

        if should_collapse_localization_citations(updated):
            section_citation = build_section_level_citation(updated)
            if section_citation:
                updated["gold_citations"] = [section_citation]
                stats["rewritten::statute_localization_citations_collapsed_to_section_level"] += 1

        maybe_trim_oikaisuvaatimus_citations(updated, stats)

        if updated.get("prompt", "") != original_prompt or updated.get("answer", "") != original_answer:
            sync_messages(updated, original_prompt=original_prompt, original_answer=original_answer)
        output_rows.append(updated)
    return output_rows


def summarize_changes(before_rows: list[dict], after_rows: list[dict], stats: Counter) -> None:
    before_by_id = {row.get("id"): row for row in before_rows if row.get("id")}
    for row in after_rows:
        row_id = row.get("id")
        original = before_by_id.get(row_id)
        if original is None:
            continue
        changed = False
        for field in ("prompt", "answer", "question_type", "base_question_type", "instruction", "gold_citations"):
            if row.get(field) != original.get(field):
                stats[f"rows_changed::{field}"] += 1
                changed = True
        if changed:
            stats["rows_changed_total"] += 1


def build_summary(
    *,
    args: argparse.Namespace,
    input_jsonl: Path,
    output_jsonl: Path,
    dropped_jsonl: Path,
    input_rows: int,
    output_rows: list[dict],
    dropped_rows: list[dict],
    stats: Counter,
) -> dict:
    by_domain = Counter(row.get("domain", "") for row in output_rows)
    by_question_type = Counter(row.get("question_type", "") for row in output_rows)
    by_request_kind = Counter(row.get("request_kind", "standard") for row in output_rows)

    return {
        "mode": args.mode,
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(output_jsonl),
        "dropped_jsonl": str(dropped_jsonl),
        "parsed_jsonl": str(args.parsed_jsonl),
        "chunks_jsonl": str(args.chunks_jsonl),
        "input_rows": input_rows,
        "output_rows": len(output_rows),
        "dropped_rows": len(dropped_rows),
        "min_donor_count": args.min_donor_count,
        "standard_dedupe_enabled": not args.disable_standard_dedupe,
        "multi_turn_dedupe_enabled": not args.disable_multi_turn_dedupe,
        "rows_changed_total": stats["rows_changed_total"],
        "rows_changed": {
            key.removeprefix("rows_changed::"): value
            for key, value in sorted(stats.items())
            if key.startswith("rows_changed::")
        },
        "drop_reasons": {
            key.removeprefix("dropped::"): value
            for key, value in sorted(stats.items())
            if key.startswith("dropped::")
        },
        "rewrites": {
            key.removeprefix("rewritten::"): value
            for key, value in sorted(stats.items())
            if key.startswith("rewritten::")
        },
        "output_by_domain": dict(sorted(by_domain.items())),
        "output_by_question_type": dict(sorted(by_question_type.items())),
        "output_by_request_kind": dict(sorted(by_request_kind.items())),
    }


def run_accepted_teacher(
    rows: list[dict],
    args: argparse.Namespace,
    stats: Counter,
    dropped_rows: list[dict],
) -> list[dict]:
    chunks = load_chunks(args.chunks_jsonl)
    return core_clean_rows(rows, chunks, stats, dropped_rows)


def run_merged_final(
    rows: list[dict],
    args: argparse.Namespace,
    stats: Counter,
    dropped_rows: list[dict],
) -> list[dict]:
    chunks = load_chunks(args.chunks_jsonl)
    actual_moment_counts = load_actual_moment_counts(args.parsed_jsonl)

    current_rows = core_clean_rows(rows, chunks, stats, dropped_rows)
    current_rows = manual_drop_and_standard_dedupe(
        current_rows,
        stats,
        dropped_rows,
        disable_standard_dedupe=args.disable_standard_dedupe,
    )
    current_rows = temporal_tail_and_multi_turn_dedupe(
        current_rows,
        stats,
        dropped_rows,
        disable_multi_turn_dedupe=args.disable_multi_turn_dedupe,
    )
    current_rows = repair_statute_localization_citations(current_rows, actual_moment_counts, stats)
    current_rows = repair_content_citations(
        current_rows,
        stats,
        min_donor_count=args.min_donor_count,
    )
    current_rows = surface_clean_v6(current_rows, stats)
    current_rows = targeted_clean_v7(current_rows, stats)
    current_rows = targeted_clean_v8(current_rows, stats, dropped_rows)
    return current_rows


def main() -> None:
    args = parse_args()
    input_jsonl, output_jsonl, stats_json, dropped_jsonl = resolve_paths(args)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(input_jsonl)
    input_rows = len(rows)
    stats: Counter = Counter()
    dropped_rows: list[dict] = []

    if args.mode == "accepted_teacher":
        output_rows = run_accepted_teacher(rows, args, stats, dropped_rows)
    else:
        output_rows = run_merged_final(rows, args, stats, dropped_rows)

    summarize_changes(rows, output_rows, stats)

    summary = build_summary(
        args=args,
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        dropped_jsonl=dropped_jsonl,
        input_rows=input_rows,
        output_rows=output_rows,
        dropped_rows=dropped_rows,
        stats=stats,
    )

    write_jsonl(output_jsonl, output_rows)
    write_jsonl(dropped_jsonl, dropped_rows)
    stats_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
