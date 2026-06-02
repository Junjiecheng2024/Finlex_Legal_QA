#!/usr/bin/env python3
"""Rule-based automatic evaluation for Finlex final testset predictions.

This is a first-pass automatic evaluator aligned with the project evaluation plan:
- main label: correct / partial / incorrect
- per-dimension scores: 0/1/2
- citation diagnostics
- refusal diagnostics
- macro summaries by domain and bucket

It is intentionally conservative and should be treated as auto-eval, not final legal judgment.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TESTSET = REPO_ROOT / "data_processed" / "testset" / "final_testset_slots.jsonl"
DEFAULT_PREDICTIONS = REPO_ROOT / "outputs" / "predictions" / "final_testset_qwen35_9b_base_full.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "tables"

LAW_ID_RE = re.compile(r"\b\d{1,4}/\d{2,4}\b")
SECTION_RE = re.compile(r"(?:(\d{1,3})\s*luku\s*)?(\d{1,3})\s*§", re.IGNORECASE)
MOMENT_RE = re.compile(r"(?:\b(\d{1,3})\s*mom\.?\b|momentti\s*:?\s*(\d{1,3}))", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b")
NUMBER_RE = re.compile(r"\b\d+\b")

REFUSAL_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"ei voida ratkaista",
        r"ei voi ratkaista",
        r"ei voida varmasti",
        r"ei voi varmasti",
        r"ei voida luotettavasti",
        r"ei voi luotettavasti",
        r"ei käy ilmi",
        r"ei ilmene",
        r"ei riitä",
        r"pelkästään .* ei voi",
        r"pelkästään .* ei voida",
        r"tarvitaan lisätietoa",
        r"edellyttää tarkempia tosiseikkoja",
        r"vaatii lisätietoa",
        r"ei voida päätellä",
        r"ei voi päätellä",
    ]
]

STOPWORDS = {
    "ja",
    "on",
    "ei",
    "että",
    "jos",
    "tai",
    "joka",
    "johon",
    "jossa",
    "josta",
    "sekä",
    "myös",
    "vain",
    "tämä",
    "tata",
    "tässä",
    "siinä",
    "siten",
    "voida",
    "voidaan",
    "voi",
    "pitää",
    "vastauksen",
    "vastaus",
    "lain",
    "laissa",
    "laki",
    "kohdan",
    "kohta",
    "kohtaan",
    "pykälä",
    "pykälän",
    "momentti",
    "mom",
    "oltava",
    "olla",
    "tulee",
    "tehdä",
    "tehtävä",
    "asian",
    "asia",
    "juuri",
    "perusteella",
    "annettu",
    "annetun",
    "pelkkä",
    "pelkästään",
    "nimenomaista",
    "tukea",
    "siitä",
    "kysymystä",
    "tilanteessa",
    "tilanne",
    "mukaan",
}

NUMBER_STEM_MAP = {
    "yks": "1",
    "ensim": "1",
    "toin": "2",
    "kaks": "2",
    "kolm": "3",
    "nelj": "4",
    "viid": "5",
    "viis": "5",
    "kuud": "6",
    "kuus": "6",
    "seitsem": "7",
    "kahde": "8",
    "yhdek": "9",
    "kymmen": "10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset-jsonl", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--predictions-jsonl", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("**", " ")
    text = text.replace("`", " ")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_citation_like(text: str) -> str:
    text = normalize_text(text).lower()
    text = LAW_ID_RE.sub(" ", text)
    text = re.sub(r"\b\d{1,3}\s*luku\b", " ", text)
    text = re.sub(r"\b\d{1,3}\s*§\b", " ", text)
    text = re.sub(r"\b\d{1,3}\s*mom\.?\b", " ", text)
    text = re.sub(r"momentti\s*:?\s*\d{1,3}", " ", text)
    text = re.sub(r"\b(laki|pykälä|momentti|mom|luku)\b", " ", text)
    text = re.sub(r"[^\w\säöå/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def stem_token(token: str) -> str:
    token = token.lower()
    if token in STOPWORDS:
        return ""
    if token.isdigit():
        return token
    for stem, value in NUMBER_STEM_MAP.items():
        if token.startswith(stem):
            return value
    if len(token) >= 5:
        return token[:5]
    if len(token) >= 3:
        return token
    return ""


def content_tokens(text: str) -> set[str]:
    raw = re.findall(r"[0-9a-zäöå/-]+", strip_citation_like(text))
    return {stem for tok in raw if (stem := stem_token(tok))}


def extract_non_citation_numbers(text: str) -> set[str]:
    cleaned = strip_citation_like(text)
    values = set(DATE_RE.findall(cleaned))
    values.update(NUMBER_RE.findall(cleaned))
    for tok in re.findall(r"[a-zäöå]+", cleaned):
        for stem, value in NUMBER_STEM_MAP.items():
            if tok.startswith(stem):
                values.add(value)
                break
    return values


def recall_score(source: set[str], target: set[str]) -> float:
    if not source:
        return 0.0
    return len(source & target) / len(source)


def extract_citation_parts(text: str) -> dict[str, set[str]]:
    text = normalize_text(text)
    law_ids = set(LAW_ID_RE.findall(text))
    section_units = set()
    section_numbers = set()
    chapters = set()
    for chapter, section in SECTION_RE.findall(text):
        section_numbers.add(section)
        if chapter:
            chapters.add(chapter)
            section_units.add(f"{chapter} luku {section} §")
        else:
            section_units.add(f"{section} §")
    moments = set()
    for a, b in MOMENT_RE.findall(text):
        moments.add(a or b)
    return {
        "law_ids": law_ids,
        "section_units": section_units,
        "section_numbers": section_numbers,
        "chapters": chapters,
        "moments": moments,
    }


def has_refusal_signal(text: str) -> bool:
    normalized = normalize_text(text)
    return any(pattern.search(normalized) for pattern in REFUSAL_PATTERNS)


def substantive_point_scores(slot: dict, prediction: str) -> list[float]:
    pred_tokens = content_tokens(prediction)
    scores = []
    for point in slot.get("required_points", []) or []:
        ptoks = content_tokens(point)
        if len(ptoks) >= 2:
            scores.append(recall_score(ptoks, pred_tokens))
    return scores


def content_coverage(slot: dict, prediction: str) -> float:
    pred_tokens = content_tokens(prediction)
    gold_tokens = content_tokens(slot.get("gold_answer_fi", ""))
    gold_recall = recall_score(gold_tokens, pred_tokens)
    point_scores = substantive_point_scores(slot, prediction)
    if point_scores:
        topk = sorted(point_scores, reverse=True)[:2]
        point_score = mean(topk)
    else:
        point_score = 0.0
    return max(gold_recall, point_score)


def evaluate_item(slot: dict, pred: dict) -> dict:
    prediction = pred.get("prediction_fi", "") or ""
    pred_cit = extract_citation_parts(prediction)
    gold_cit = extract_citation_parts(" ".join(slot.get("gold_citations", [])))

    citation_present = bool(pred_cit["law_ids"] or pred_cit["section_units"] or pred_cit["moments"])
    law_hit = bool(pred_cit["law_ids"] & gold_cit["law_ids"]) if gold_cit["law_ids"] else False
    wrong_law = bool(pred_cit["law_ids"]) and not law_hit
    section_unit_hit = bool(pred_cit["section_units"] & gold_cit["section_units"])
    section_number_hit = bool(pred_cit["section_numbers"] & gold_cit["section_numbers"])
    section_hit = section_unit_hit or section_number_hit
    moment_hit = bool(pred_cit["moments"] & gold_cit["moments"]) if gold_cit["moments"] else False

    refusal_detected = has_refusal_signal(prediction)
    should_refuse = slot.get("answerability") == "should_refuse"
    over_refusal = slot.get("answerability") == "answerable" and refusal_detected
    should_refuse_correct = should_refuse and refusal_detected and not wrong_law

    coverage = content_coverage(slot, prediction)
    gold_numbers = extract_non_citation_numbers(slot.get("gold_answer_fi", ""))
    pred_numbers = extract_non_citation_numbers(prediction)
    numeric_conflict = (
        bool(gold_numbers)
        and bool(pred_numbers)
        and gold_numbers.isdisjoint(pred_numbers)
        and slot.get("question_type") in {"fact_definition", "grounded_answer", "scenario_application", "temporal_sensitivity"}
    )

    if law_hit and section_hit and (not gold_cit["moments"] or moment_hit):
        citation_score = 2
    elif citation_present and (law_hit or section_hit or moment_hit):
        citation_score = 1
    elif citation_present and not wrong_law:
        citation_score = 1
    else:
        citation_score = 0

    if should_refuse:
        legal_correctness_score = 2 if should_refuse_correct else 0
        grounding_score = 2 if should_refuse_correct else (1 if refusal_detected and not wrong_law else 0)
        completeness_score = 2 if (refusal_detected and coverage >= 0.35) else (1 if refusal_detected else 0)
        refusal_score = 2 if should_refuse_correct else (1 if refusal_detected else 0)
        if should_refuse_correct and coverage >= 0.35:
            final_label = "correct"
        elif refusal_detected and not wrong_law:
            final_label = "partial"
        else:
            final_label = "incorrect"
    elif slot.get("question_type") == "statute_localization":
        legal_correctness_score = 2 if (law_hit and section_hit) else (1 if (law_hit or section_hit) else 0)
        grounding_score = 0 if wrong_law else (2 if (law_hit and section_hit) else (1 if (law_hit or section_hit) else 0))
        completeness_score = 2 if (law_hit and section_hit) else (1 if (law_hit or section_hit) else 0)
        refusal_score = 0 if over_refusal else 2
        if law_hit and section_hit and not refusal_detected:
            final_label = "correct"
        elif (law_hit or section_hit) and not refusal_detected:
            final_label = "partial"
        else:
            final_label = "incorrect"
    else:
        if wrong_law or numeric_conflict or over_refusal:
            legal_correctness_score = 0
        elif coverage >= 0.6:
            legal_correctness_score = 2
        elif coverage >= 0.35:
            legal_correctness_score = 1
        else:
            legal_correctness_score = 0

        if wrong_law:
            grounding_score = 0
        elif coverage >= 0.55:
            grounding_score = 2
        elif coverage >= 0.25:
            grounding_score = 1
        else:
            grounding_score = 0

        if coverage >= 0.65 and not numeric_conflict:
            completeness_score = 2
        elif coverage >= 0.35:
            completeness_score = 1
        else:
            completeness_score = 0

        refusal_score = 0 if over_refusal else 2

        if (
            legal_correctness_score == 2
            and grounding_score >= 1
            and completeness_score >= 1
            and citation_score >= 1
            and not wrong_law
            and not refusal_detected
        ):
            final_label = "correct"
        elif (
            legal_correctness_score >= 1
            and not wrong_law
            and not refusal_detected
        ):
            final_label = "partial"
        else:
            final_label = "incorrect"

    error_types: list[str] = []
    if wrong_law:
        error_types.append("wrong_law")
    if citation_present and law_hit and not section_hit:
        error_types.append("wrong_section")
    if over_refusal:
        error_types.append("should_answer_but_refused")
    if should_refuse and not refusal_detected:
        error_types.append("should_refuse_but_answered")
    if numeric_conflict and not should_refuse and slot.get("question_type") == "temporal_sensitivity":
        error_types.append("temporal_error")
    if numeric_conflict and not should_refuse and slot.get("question_type") != "temporal_sensitivity":
        error_types.append("wrong_conclusion")
    if completeness_score == 1:
        error_types.append("answer_incomplete")
    if coverage < 0.25 and not should_refuse and not over_refusal:
        error_types.append("missing_condition")
    if citation_score == 1 and gold_cit["moments"] and not moment_hit:
        error_types.append("citation_too_coarse")
    if wrong_law or (should_refuse and not refusal_detected):
        error_types.append("unsupported_claim")

    severe_errors = {
        "wrong_law",
        "wrong_section",
        "wrong_conclusion",
        "temporal_error",
        "should_refuse_but_answered",
        "should_answer_but_refused",
        "unsupported_claim",
    }
    if final_label == "correct" and any(err in severe_errors for err in error_types):
        final_label = "partial" if should_refuse and refusal_detected and "wrong_law" not in error_types else "incorrect"

    return {
        "id": slot["id"],
        "domain": slot["domain"],
        "question_type": slot["question_type"],
        "difficulty": slot.get("difficulty"),
        "answerability": slot["answerability"],
        "final_label": final_label,
        "legal_correctness_score": legal_correctness_score,
        "grounding_score": grounding_score,
        "citation_score": citation_score,
        "completeness_score": completeness_score,
        "refusal_score": refusal_score,
        "coverage_score": round(coverage, 4),
        "citation_present": citation_present,
        "law_hit": law_hit,
        "section_hit": section_hit,
        "moment_hit": moment_hit,
        "wrong_law": wrong_law,
        "refusal_detected": refusal_detected,
        "over_refusal": over_refusal,
        "numeric_conflict": numeric_conflict,
        "error_types": sorted(set(error_types)),
    }


def rate(values: list[bool | int | float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return round(sum(float(v) for v in values) / len(values), 4)


def macro_rate(grouped: dict[str, list[dict]], predicate) -> float:
    if not grouped:
        return 0.0
    scores = []
    for rows in grouped.values():
        scores.append(sum(1 for r in rows if predicate(r)) / len(rows))
    return round(sum(scores) / len(scores), 4)


def build_summary(slots: list[dict], eval_rows: list[dict], predictions_path: Path) -> dict:
    by_domain: dict[str, list[dict]] = defaultdict(list)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in eval_rows:
        by_domain[row["domain"]].append(row)
        by_type[row["question_type"]].append(row)

    correct = [r["final_label"] == "correct" for r in eval_rows]
    partial_or_better = [r["final_label"] in {"correct", "partial"} for r in eval_rows]
    should_refuse_rows = [r for r in eval_rows if r["answerability"] == "should_refuse"]
    answerable_rows = [r for r in eval_rows if r["answerability"] == "answerable"]
    temporal_rows = [r for r in eval_rows if r["question_type"] == "temporal_sensitivity"]
    scenario_rows = [r for r in eval_rows if r["question_type"] == "scenario_application"]

    summary = {
        "predictions_path": str(predictions_path),
        "items": len(eval_rows),
        "label_counts": dict(Counter(r["final_label"] for r in eval_rows)),
        "item_pass_rate": rate(correct),
        "item_partial_or_better_rate": rate(partial_or_better),
        "macro_pass_rate_by_bucket": macro_rate(by_type, lambda r: r["final_label"] == "correct"),
        "macro_pass_rate_by_domain": macro_rate(by_domain, lambda r: r["final_label"] == "correct"),
        "citation_present_rate": rate(r["citation_present"] for r in eval_rows),
        "law_id_accuracy": rate(r["law_hit"] for r in eval_rows),
        "section_accuracy": rate(r["section_hit"] for r in eval_rows),
        "subsection_accuracy": rate(r["moment_hit"] for r in eval_rows if any(slot["id"] == r["id"] and extract_citation_parts(' '.join(slot.get("gold_citations", [])))["moments"] for slot in slots)),
        "wrong_law_citation_rate": rate(r["wrong_law"] for r in eval_rows),
        "hallucination_rate_proxy": rate(("unsupported_claim" in r["error_types"]) for r in eval_rows),
        "should_refuse_accuracy": rate(r["refusal_detected"] and not r["wrong_law"] for r in should_refuse_rows),
        "over_refusal_rate": rate(r["over_refusal"] for r in answerable_rows),
        "temporal_accuracy": rate(r["final_label"] == "correct" for r in temporal_rows),
        "scenario_accuracy": rate(r["final_label"] == "correct" for r in scenario_rows),
        "negative_sample_accuracy": rate(r["refusal_detected"] and not r["wrong_law"] for r in should_refuse_rows),
        "mean_scores": {
            "legal_correctness_score": round(mean(r["legal_correctness_score"] for r in eval_rows), 4),
            "grounding_score": round(mean(r["grounding_score"] for r in eval_rows), 4),
            "citation_score": round(mean(r["citation_score"] for r in eval_rows), 4),
            "completeness_score": round(mean(r["completeness_score"] for r in eval_rows), 4),
            "refusal_score": round(mean(r["refusal_score"] for r in eval_rows), 4),
        },
        "pass_rate_by_domain": {
            key: round(sum(1 for r in rows if r["final_label"] == "correct") / len(rows), 4)
            for key, rows in by_domain.items()
        },
        "pass_rate_by_question_type": {
            key: round(sum(1 for r in rows if r["final_label"] == "correct") / len(rows), 4)
            for key, rows in by_type.items()
        },
        "partial_or_better_by_question_type": {
            key: round(sum(1 for r in rows if r["final_label"] in {"correct", "partial"}) / len(rows), 4)
            for key, rows in by_type.items()
        },
        "error_type_counts": dict(Counter(err for row in eval_rows for err in row["error_types"])),
    }
    return summary


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Final Testset Auto-Eval Report",
        "",
        f"- Predictions: `{summary['predictions_path']}`",
        f"- Items: `{summary['items']}`",
        f"- Item Pass Rate: `{summary['item_pass_rate']:.4f}`",
        f"- Item Partial-or-Better Rate: `{summary['item_partial_or_better_rate']:.4f}`",
        f"- Macro Pass Rate by Bucket: `{summary['macro_pass_rate_by_bucket']:.4f}`",
        f"- Macro Pass Rate by Domain: `{summary['macro_pass_rate_by_domain']:.4f}`",
        "",
        "## Citation Metrics",
        "",
        f"- Citation Present Rate: `{summary['citation_present_rate']:.4f}`",
        f"- Law ID Accuracy: `{summary['law_id_accuracy']:.4f}`",
        f"- Section Accuracy: `{summary['section_accuracy']:.4f}`",
        f"- Subsection Accuracy: `{summary['subsection_accuracy']:.4f}`",
        f"- Wrong-Law Citation Rate: `{summary['wrong_law_citation_rate']:.4f}`",
        "",
        "## Reliability Metrics",
        "",
        f"- Hallucination Rate Proxy: `{summary['hallucination_rate_proxy']:.4f}`",
        f"- Should-Refuse Accuracy: `{summary['should_refuse_accuracy']:.4f}`",
        f"- Over-Refusal Rate: `{summary['over_refusal_rate']:.4f}`",
        f"- Temporal Accuracy: `{summary['temporal_accuracy']:.4f}`",
        f"- Scenario Accuracy: `{summary['scenario_accuracy']:.4f}`",
        "",
        "## Mean Dimension Scores",
        "",
    ]
    for key, value in summary["mean_scores"].items():
        lines.append(f"- {key}: `{value:.4f}`")
    lines.extend(["", "## Pass Rate by Domain", ""])
    for key, value in summary["pass_rate_by_domain"].items():
        lines.append(f"- {key}: `{value:.4f}`")
    lines.extend(["", "## Pass Rate by Question Type", ""])
    for key, value in summary["pass_rate_by_question_type"].items():
        lines.append(f"- {key}: `{value:.4f}`")
    lines.extend(["", "## Partial-or-Better by Question Type", ""])
    for key, value in summary["partial_or_better_by_question_type"].items():
        lines.append(f"- {key}: `{value:.4f}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    slots = load_jsonl(args.testset_jsonl)
    preds = load_jsonl(args.predictions_jsonl)
    slot_by_id = {row["id"]: row for row in slots}

    missing = [row["id"] for row in slots if row["id"] not in {p["id"] for p in preds}]
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} items.")

    eval_rows = []
    for pred in preds:
        slot = slot_by_id[pred["id"]]
        row = evaluate_item(slot, pred)
        eval_rows.append(row)

    summary = build_summary(slots, eval_rows, args.predictions_jsonl)

    stem = args.predictions_jsonl.stem
    items_path = args.output_dir / f"{stem}_auto_eval_items.jsonl"
    summary_path = args.output_dir / f"{stem}_auto_eval_summary.json"
    report_path = args.output_dir / f"{stem}_auto_eval_report.md"

    write_jsonl(items_path, eval_rows)
    write_json(summary_path, summary)
    write_markdown(report_path, summary)

    print(json.dumps({"summary": str(summary_path), "items": str(items_path), "report": str(report_path)}, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
