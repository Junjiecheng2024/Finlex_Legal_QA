#!/usr/bin/env python3
"""Build a rules-based Finlex-Instruct pilot dataset from split-aware chunks."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_chunks_v0.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_sft"
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


BUCKETS = (
    "fact_definition",
    "statute_localization",
    "grounded_answer",
    "scenario_application",
    "temporal_sensitivity",
)


DOMAIN_SCENARIOS = {
    "employment": "Työntekijä tai työnantaja yrittää ymmärtää, miten tämä sääntö vaikuttaa käytännön työtilanteeseen.",
    "housing": "Asukas, vuokralainen tai asunnonhakija yrittää ymmärtää, miten tämä sääntö vaikuttaa asumiseen tai asuntorahoitukseen.",
    "welfare": "Henkilö tai perhe yrittää ymmärtää, miten tämä sääntö vaikuttaa etuuteen, palveluun tai asiakasasemaan.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default="finlex_instruct_v0_pilot")
    parser.add_argument("--train-per-domain-bucket", type=int, default=12)
    parser.add_argument("--val-per-domain-bucket", type=int, default=4)
    parser.add_argument("--min-chars", type=int, default=220)
    parser.add_argument("--max-chars", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def clip_clean(text: str, max_chars: int) -> str:
    text = normalize_ws(text)
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:")


def load_chunks(path: Path, min_chars: int, max_chars: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not row.get("section_heading"):
                continue
            if not row["chunk_text"]:
                continue
            if not (min_chars <= row["chunk_char_len"] <= max_chars):
                continue
            rows.append(row)
    return rows


def summarize(text: str, max_sentences: int = 2, max_chars: int = 360) -> str:
    text = normalize_ws(text)
    sentences = [normalize_ws(s) for s in SENTENCE_BOUNDARY.split(text) if normalize_ws(s)]
    if not sentences:
        return clip_clean(text, max_chars=max_chars)
    picked = []
    for sentence in sentences:
        candidate = " ".join(picked + [sentence]).strip()
        if picked and len(candidate) > max_chars:
            break
        picked.append(sentence)
        if len(picked) >= max_sentences:
            break
    summary = " ".join(picked).strip()
    return clip_clean(summary, max_chars=max_chars)


def first_line(text: str, max_chars: int = 160) -> str:
    return clip_clean(text, max_chars=max_chars)


def heading_phrase(chunk: dict) -> str:
    return normalize_ws(chunk["section_heading"]).rstrip(".")


def build_fact_definition(chunk: dict) -> tuple[str, str, str]:
    instruction = "Vastaa suomeksi lyhyesti vain annetun lakitekstin perusteella."
    prompt = (
        f"Kysymys: Mitä lainkohdassa tarkoitetaan aiheella \"{heading_phrase(chunk)}\"?\n\n"
        f"Lakiviite: {chunk['full_citation']}\n"
        f"Lakiteksti:\n{chunk['chunk_text']}"
    )
    answer = summarize(chunk["chunk_text"])
    return instruction, prompt, answer


def build_statute_localization(chunk: dict) -> tuple[str, str, str]:
    instruction = "Vastaa suomeksi täsmällisesti ja nimeä laki sekä pykälä."
    prompt = (
        f"Kysymys: Mistä laista ja kohdasta kannattaa tarkistaa asia \"{heading_phrase(chunk)}\"?\n\n"
        f"Taustamateriaali:\n{chunk['chunk_text']}"
    )
    answer = (
        f"Tätä kannattaa tarkistaa laista {chunk['doc_title']} kohdasta {chunk['citation']}. "
        f"Lainkohdan otsikko on \"{heading_phrase(chunk)}\"."
    )
    return instruction, prompt, answer


def build_grounded_answer(chunk: dict) -> tuple[str, str, str]:
    instruction = "Vastaa suomeksi vain annetun lakitekstin perusteella. Älä lisää ulkopuolista tietoa."
    prompt = (
        f"Kysymys: Mitä laki sanoo asiasta \"{heading_phrase(chunk)}\"?\n\n"
        f"Lakiviite: {chunk['full_citation']}\n"
        f"Lakiteksti:\n{chunk['chunk_text']}"
    )
    answer = summarize(chunk["chunk_text"])
    return instruction, prompt, answer


def build_scenario_application(chunk: dict) -> tuple[str, str, str]:
    instruction = "Vastaa suomeksi lyhyesti ja perustele vastaus vain annetulla lakitekstillä."
    prompt = (
        f"Tilanne: {DOMAIN_SCENARIOS[chunk['domain']]}\n"
        f"Kysymys: Miten asiaa pitäisi arvioida, jos olennainen teema on \"{heading_phrase(chunk)}\"?\n\n"
        f"Lakiviite: {chunk['full_citation']}\n"
        f"Lakiteksti:\n{chunk['chunk_text']}"
    )
    answer = (
        f"Tilanteessa pitää tarkistaa {chunk['citation']} laista {chunk['doc_title']}. "
        f"Lainkohdan perusteella {summarize(chunk['chunk_text'])}"
    )
    return instruction, prompt, answer


def build_temporal_sensitivity(chunk: dict) -> tuple[str, str, str]:
    instruction = "Vastaa suomeksi lyhyesti ja korosta ajantasaisen lain merkitystä."
    prompt = (
        f"Kysymys: Jos asia arvioidaan nykytilanteessa, miksi pitää tarkistaa juuri tämän lain "
        f"nykyinen sääntö kohdasta \"{heading_phrase(chunk)}\"?\n\n"
        f"Lakiviite: {chunk['full_citation']}\n"
        f"Lakiteksti:\n{chunk['chunk_text']}"
    )
    answer = (
        f"Ajantasainen arvio pitää tehdä lain {chunk['doc_title']} ({chunk['doc_number']}, "
        f"annettu {chunk['date_issued']}) perusteella. Tässä aineistossa relevantti kohta on "
        f"{chunk['citation']}. Lainkohdan sisältö tiivistettynä: {first_line(chunk['chunk_text'], max_chars=240)}"
    )
    return instruction, prompt, answer


BUILDERS = {
    "fact_definition": build_fact_definition,
    "statute_localization": build_statute_localization,
    "grounded_answer": build_grounded_answer,
    "scenario_application": build_scenario_application,
    "temporal_sensitivity": build_temporal_sensitivity,
}


def preferred_temporal(chunk: dict) -> bool:
    if chunk.get("entry_into_force_text"):
        return True
    return chunk["date_issued"] >= "2014-01-01"


def bucket_candidates(chunks: list[dict], bucket: str) -> list[dict]:
    if bucket == "temporal_sensitivity":
        preferred = [chunk for chunk in chunks if preferred_temporal(chunk)]
        return preferred or list(chunks)
    return list(chunks)


def round_robin_pick(chunks: list[dict], limit: int, seed: int) -> list[dict]:
    if len(chunks) <= limit:
        return list(chunks)
    rng = random.Random(seed)
    by_law = defaultdict(list)
    for chunk in chunks:
        by_law[chunk["doc_number"]].append(chunk)
    law_ids = sorted(by_law)
    for law_id in law_ids:
        rng.shuffle(by_law[law_id])
    picked = []
    cursor = 0
    while len(picked) < limit and law_ids:
        law_id = law_ids[cursor % len(law_ids)]
        if by_law[law_id]:
            picked.append(by_law[law_id].pop())
        cursor += 1
        if cursor > limit * len(law_ids) * 2:
            break
    if len(picked) < limit:
        leftovers = [item for values in by_law.values() for item in values]
        rng.shuffle(leftovers)
        picked.extend(leftovers[: limit - len(picked)])
    return picked[:limit]


def build_record(chunk: dict, bucket: str, example_index: int) -> dict:
    instruction, prompt, answer = BUILDERS[bucket](chunk)
    return {
        "id": f"{chunk['split']}_{chunk['domain']}_{bucket}_{example_index:03d}",
        "version": "finlex_instruct_v0_pilot",
        "source_dataset": "finlex_chunks_v0",
        "domain": chunk["domain"],
        "split": chunk["split"],
        "question_type": bucket,
        "instruction": instruction,
        "prompt": prompt,
        "answer": answer,
        "source_chunk_id": chunk["chunk_id"],
        "source_doc_number": chunk["doc_number"],
        "source_doc_title": chunk["doc_title"],
        "source_citation": chunk["full_citation"],
        "source_date_issued": chunk["date_issued"],
        "metadata": {
            "selection_note": chunk["selection_note"],
            "chunk_char_len": chunk["chunk_char_len"],
        },
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    chunks = load_chunks(args.chunks_jsonl, min_chars=args.min_chars, max_chars=args.max_chars)

    grouped = defaultdict(list)
    for chunk in chunks:
        if chunk["split"] not in {"train", "val"}:
            continue
        grouped[(chunk["split"], chunk["domain"])].append(chunk)

    outputs = {"train": [], "val": []}
    stats = {"splits": {}, "totals": {"train": 0, "val": 0}}

    for split in ("train", "val"):
        per_bucket = args.train_per_domain_bucket if split == "train" else args.val_per_domain_bucket
        for domain in ("employment", "housing", "welfare"):
            domain_chunks = grouped[(split, domain)]
            if not domain_chunks:
                raise SystemExit(f"No eligible chunks for {split}/{domain}")

            for bucket in BUCKETS:
                candidates = bucket_candidates(domain_chunks, bucket)
                selected = round_robin_pick(
                    chunks=candidates,
                    limit=per_bucket,
                    seed=args.seed + len(outputs[split]) + len(bucket),
                )
                if len(selected) < per_bucket:
                    raise SystemExit(f"Too few examples for {split}/{domain}/{bucket}: {len(selected)}")
                for chunk in selected:
                    outputs[split].append(
                        build_record(chunk=chunk, bucket=bucket, example_index=len(outputs[split]) + 1)
                    )

        stats["splits"][split] = {
            "examples": len(outputs[split]),
            "per_domain_bucket": per_bucket,
        }
        stats["totals"][split] = len(outputs[split])

    for split in ("train", "val"):
        bucket_counts = defaultdict(int)
        domain_counts = defaultdict(int)
        prompt_chars = 0
        answer_chars = 0
        for row in outputs[split]:
            bucket_counts[row["question_type"]] += 1
            domain_counts[row["domain"]] += 1
            prompt_chars += len(row["prompt"])
            answer_chars += len(row["answer"])
        stats["splits"][split]["bucket_counts"] = dict(sorted(bucket_counts.items()))
        stats["splits"][split]["domain_counts"] = dict(sorted(domain_counts.items()))
        stats["splits"][split]["avg_prompt_chars"] = round(prompt_chars / len(outputs[split]), 2)
        stats["splits"][split]["avg_answer_chars"] = round(answer_chars / len(outputs[split]), 2)

    train_path = args.output_dir / f"{args.output_prefix}_train.jsonl"
    val_path = args.output_dir / f"{args.output_prefix}_val.jsonl"
    stats_path = args.output_dir / f"{args.output_prefix}_stats.json"
    write_jsonl(train_path, outputs["train"])
    write_jsonl(val_path, outputs["val"])
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {"train": str(train_path), "val": str(val_path), "stats": str(stats_path)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
