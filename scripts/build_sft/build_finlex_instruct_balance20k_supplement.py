#!/usr/bin/env python3
"""Build supplement requests to balance the Finlex-Instruct train pool toward 20k."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from generate_finlex_instruct_v1_teacher import (
    DEFAULT_CHUNKS,
    DEFAULT_OUTPUT_DIR,
    TASK_SPECS,
    build_request_record,
    load_chunks,
    normalize_ws,
    question_style_hint,
    render_presented_text,
    round_robin_pick,
    write_jsonl,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE_JSONL = (
    REPO_ROOT
    / "data_processed"
    / "finlex_sft"
    / "finlex_instruct_v1_teacher_train20k_train_cleaned_v3.jsonl"
)
STANDARD_TASKS = (
    "fact_definition",
    "statute_localization",
    "grounded_answer",
    "scenario_application",
    "temporal_sensitivity",
)
SUPPLEMENT_DOMAINS = ("housing", "welfare")

SAFE_TEMPORAL_STYLES = (
    "Kysy määräajasta, kestosta tai siitä, mihin ajankohtaan mennessä jokin pitää tehdä.",
    "Kysy, muuttuuko sääntö sen mukaan tapahtuuko asia ennen vai jälkeen tekstissä kuvatun ajallisen ehdon.",
    "Kysy, milloin oikeus, velvollisuus tai seuraus alkaa, päättyy tai syntyy, jos tämä käy suoraan ilmi tekstistä.",
    "Kysy siirtymäsäännöksen, odotusajan tai toimikauden pituudesta vain jos se näkyy nimenomaisesti tekstissä.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-jsonl", type=Path, default=DEFAULT_CORE_JSONL)
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-prefix",
        default="finlex_instruct_v1_teacher_train20k_balancefill",
    )
    parser.add_argument("--split", choices=["train"], default="train")
    parser.add_argument("--train-target-total", type=int, default=20000)
    parser.add_argument("--buffer-factor", type=float, default=1.25)
    parser.add_argument("--min-chars", type=int, default=220)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def largest_remainder_allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    if total <= 0:
        return {key: 0 for key in weights}
    raw = {key: total * weight for key, weight in weights.items()}
    allocated = {key: math.floor(value) for key, value in raw.items()}
    remainder = total - sum(allocated.values())
    if remainder > 0:
        order = sorted(weights, key=lambda key: (raw[key] - allocated[key], weights[key]), reverse=True)
        for key in order[:remainder]:
            allocated[key] += 1
    return allocated


def standard_distribution_from_employment(core_rows: list[dict]) -> dict[str, float]:
    counts = Counter()
    for row in core_rows:
        if row["domain"] != "employment":
            continue
        if row.get("request_kind") != "standard":
            continue
        question_type = row["question_type"]
        if question_type in STANDARD_TASKS:
            counts[question_type] += 1
    total = sum(counts.values())
    return {task: counts[task] / total for task in STANDARD_TASKS}


def current_counts(core_rows: list[dict]) -> tuple[Counter, defaultdict[str, Counter], defaultdict[str, Counter]]:
    by_domain = Counter()
    by_domain_kind: defaultdict[str, Counter] = defaultdict(Counter)
    by_domain_question: defaultdict[str, Counter] = defaultdict(Counter)
    for row in core_rows:
        domain = row["domain"]
        by_domain[domain] += 1
        by_domain_kind[domain][row.get("request_kind", "standard")] += 1
        by_domain_question[domain][row["question_type"]] += 1
    return by_domain, by_domain_kind, by_domain_question


def target_task_totals(
    *,
    domain_target_total: int,
    current_kind_counts: Counter,
    employment_distribution: dict[str, float],
) -> dict[str, int]:
    target_standard_total = domain_target_total - current_kind_counts["negative"] - current_kind_counts["multi_turn"]
    return largest_remainder_allocate(target_standard_total, employment_distribution)


def supplement_deficits(
    *,
    core_rows: list[dict],
    train_target_total: int,
) -> tuple[dict[str, int], dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    by_domain, by_domain_kind, by_domain_question = current_counts(core_rows)
    target_per_domain = math.ceil(train_target_total / 3)
    employment_distribution = standard_distribution_from_employment(core_rows)

    domain_total_deficit = {}
    task_target_totals: dict[str, dict[str, int]] = {}
    task_deficits: dict[str, dict[str, int]] = {}
    for domain in SUPPLEMENT_DOMAINS:
        domain_total_deficit[domain] = max(0, target_per_domain - by_domain[domain])
        task_target_totals[domain] = target_task_totals(
            domain_target_total=target_per_domain,
            current_kind_counts=by_domain_kind[domain],
            employment_distribution=employment_distribution,
        )
        task_deficits[domain] = {}
        for task in STANDARD_TASKS:
            task_deficits[domain][task] = max(
                0,
                task_target_totals[domain][task] - by_domain_question[domain][task],
            )
    return domain_total_deficit, task_target_totals, task_deficits


def temporal_candidate(chunk: dict) -> bool:
    text = " ".join(
        [
            chunk.get("chunk_text", ""),
            chunk.get("section_heading", ""),
            chunk.get("heading_path", ""),
            chunk.get("source_local_citation", ""),
        ]
    ).lower()
    patterns = (
        r"\bvoimaantul",
        r"\bsiirtymäsäänn",
        r"\bmääräaika",
        r"\bviimeistään\b",
        r"\bviipymättä\b",
        r"\bkuluessa\b",
        r"\balkaen\b",
        r"\bennen\b",
        r"\bjälkeen\b",
        r"\btoimikausi",
        r"\bodotusaika",
        r"\bvähintään\b",
        r"\benintään\b",
        r"\b\d+\s*(päiv|päivän|kuukau|vuode|vuoden|vuotta|vuorokauden|vuorokautta)",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def safe_temporal_prompt(chunk: dict, request_id: str, variant_index: int, variant_total: int) -> str:
    presented_text, moment_count = render_presented_text(chunk)
    style_hint = SAFE_TEMPORAL_STYLES[(variant_index - 1) % len(SAFE_TEMPORAL_STYLES)]
    moment_note = ""
    if moment_count >= 2:
        moment_note = (
            f"\nMomenttijäsennys: Alla oleva lakiteksti on jaettu {moment_count} momenttiin. "
            "Jos vastaus perustuu tiettyyn momenttiin, merkitse gold_citations siihen täsmällisesti."
        )
    variant_note = ""
    if variant_total > 1:
        variant_note = (
            f"\nVariantti: {variant_index}/{variant_total}. Laadi tästä lähdekatkelmasta vaihtoehtoinen mutta edelleen "
            "grounded kysymys-vastauspari. Älä toista täysin samaa muotoilua kuin muissa varianteissa."
        )
    return (
        f"Tehtävätyyppi: temporal_sensitivity\n"
        f"Peruskategoria: temporal_sensitivity\n"
        f"Domain: {chunk['domain']}\n"
        f"Laki: {chunk['doc_title']} ({chunk['doc_number']})\n"
        f"Lainkohta: {chunk['full_citation']}\n"
        f"Pykälän otsikko: {chunk['section_heading']}\n"
        f"Päiväys: {chunk['date_issued']}{moment_note}{variant_note}\n\n"
        "Tavoite: laadi ajallinen kysymys-vastauspari, joka on ratkaistavissa suoraan annetusta tekstistä.\n"
        f"Suositeltu kysymysmuoto: {style_hint}\n"
        "Vastauksen tyyli: 2-4 virkettä, lyhyt ja juridisesti täsmällinen.\n\n"
        "Pakolliset säännöt:\n"
        "- Kysymys ja vastaus on kirjoitettava suomeksi.\n"
        "- Kysymyksen pitää perustua vain tekstissä näkyvään ajalliseen tietoon: määräaikaan, kestoon, odotusaikaan, "
        "siirtymäsäännökseen, toimikauteen, voimaantuloon tai ennen/jälkeen -rakenteeseen.\n"
        "- Älä kysy tai väitä, onko säännös nykyään voimassa, ellei annettu teksti sano sitä nimenomaisesti.\n"
        "- Älä päättele voimaantulopäivää lain numerosta, päiväyksestä tai yleisestä taustatiedosta.\n"
        "- Älä kirjoita tarkkaa päivämäärää, ellei se näy sanasta sanaan annetussa tekstissä.\n"
        "- Jos turvallista grounded ajallista kysymys-vastausparia ei voi laatia, palauta status FAIL.\n"
        "- gold_citations-listassa pitää olla ainakin annettu lainkohta; käytä momenttitasoa aina kun se käy ilmi annetusta tekstistä.\n\n"
        "Palauta täsmälleen tämä JSON-schema:\n"
        "{\n"
        '  "status": "OK" tai "FAIL",\n'
        '  "question_fi": "...",\n'
        '  "answer_fi": "...",\n'
        '  "gold_citations": ["..."],\n'
        '  "failure_reason": ""\n'
        "}\n\n"
        f"Instruction-kenttä, jota käytämme lopullisessa datasettissä:\n{TASK_SPECS['temporal_sensitivity']['instruction']}\n\n"
        f"Lakiteksti:\n{presented_text}"
    )


def ordered_candidates(chunks: list[dict], seed: int) -> list[dict]:
    return round_robin_pick(items=chunks, limit=len(chunks), seed=seed)


def build_task_requests(
    *,
    domain: str,
    task_type: str,
    chunks: list[dict],
    request_count: int,
    seed: int,
) -> list[dict]:
    if request_count <= 0:
        return []
    if not chunks:
        raise ValueError(f"No candidate chunks available for {domain=} {task_type=}")

    ordered = ordered_candidates(chunks, seed=seed)
    variant_total = max(1, math.ceil(request_count / len(ordered)))
    requests = []
    created = 0
    for chunk_index, chunk in enumerate(ordered, start=1):
        base_request_id = f"train_{domain}_{task_type}_supp_{chunk_index:04d}"
        for variant_index in range(1, variant_total + 1):
            if created >= request_count:
                break
            request_id = base_request_id if variant_total == 1 else f"{base_request_id}_v{variant_index:02d}"
            record = build_request_record(
                chunk=chunk,
                task_type=task_type,
                request_id=request_id,
                base_request_id=base_request_id,
                variant_index=variant_index,
                variant_total=variant_total,
            )
            if task_type == "temporal_sensitivity":
                record["messages"][1]["content"] = safe_temporal_prompt(
                    chunk=chunk,
                    request_id=request_id,
                    variant_index=variant_index,
                    variant_total=variant_total,
                )
            requests.append(record)
            created += 1
        if created >= request_count:
            break
    return requests


def request_targets_from_deficits(task_deficits: dict[str, dict[str, int]], buffer_factor: float) -> dict[str, dict[str, int]]:
    request_targets: dict[str, dict[str, int]] = {}
    for domain, deficits in task_deficits.items():
        request_targets[domain] = {}
        for task, deficit in deficits.items():
            request_targets[domain][task] = math.ceil(deficit * buffer_factor)
    return request_targets


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    core_rows = load_jsonl(args.core_jsonl)
    domain_total_deficit, task_target_totals, task_deficits = supplement_deficits(
        core_rows=core_rows,
        train_target_total=args.train_target_total,
    )
    request_targets = request_targets_from_deficits(task_deficits, args.buffer_factor)

    chunks = load_chunks(
        path=args.chunks_jsonl,
        split=args.split,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    grouped: defaultdict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        if chunk["domain"] in SUPPLEMENT_DOMAINS:
            grouped[chunk["domain"]].append(chunk)

    requests = []
    candidate_stats: dict[str, dict[str, int]] = defaultdict(dict)
    for domain in SUPPLEMENT_DOMAINS:
        domain_chunks = grouped[domain]
        for task_type in STANDARD_TASKS:
            if task_type == "temporal_sensitivity":
                candidates = [chunk for chunk in domain_chunks if temporal_candidate(chunk)]
            else:
                candidates = list(domain_chunks)
            candidate_stats[domain][task_type] = len(candidates)
            requests.extend(
                build_task_requests(
                    domain=domain,
                    task_type=task_type,
                    chunks=candidates,
                    request_count=request_targets[domain][task_type],
                    seed=args.seed + len(requests) + len(task_type) + len(domain),
                )
            )

    requests_path = args.output_dir / f"{args.output_prefix}_{args.split}_requests.jsonl"
    stats_path = args.output_dir / f"{args.output_prefix}_{args.split}_requests_stats.json"
    write_jsonl(requests_path, requests)

    by_domain_task = defaultdict(int)
    for request in requests:
        by_domain_task[f"{request['domain']}::{request['task_type']}"] += 1

    stats = {
        "core_jsonl": str(args.core_jsonl),
        "chunks_jsonl": str(args.chunks_jsonl),
        "split": args.split,
        "train_target_total": args.train_target_total,
        "target_per_domain": math.ceil(args.train_target_total / 3),
        "buffer_factor": args.buffer_factor,
        "supplement_domains": list(SUPPLEMENT_DOMAINS),
        "note": (
            "This supplement only adds standard samples. Existing negative and multi-turn pools are kept as-is; "
            "the goal is to raise housing and welfare high enough to support a balanced 20k sampling stage."
        ),
        "domain_total_deficit": domain_total_deficit,
        "task_target_totals": task_target_totals,
        "task_deficits": task_deficits,
        "request_targets": request_targets,
        "candidate_counts": candidate_stats,
        "requests": len(requests),
        "domains": dict(sorted(by_domain_task.items())),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"requests": str(requests_path), "stats": str(stats_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
