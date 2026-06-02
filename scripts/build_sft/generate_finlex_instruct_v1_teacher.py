#!/usr/bin/env python3
"""Build or execute teacher-generation requests for Finlex-Instruct v1."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_rag_chunks_v2.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data_processed" / "finlex_sft"
TEACHER_MODEL_NAME = "GPT-4o"
DEFAULT_OPENAI_MODEL = "gpt-4o"
NEGATIVE_TASK = "answerability_refusal"
MULTI_TURN_TASK = "multi_turn_follow_up"

TASK_ORDER = (
    "fact_definition",
    "statute_localization",
    "grounded_answer",
    "scenario_application",
    "temporal_sensitivity",
)
MULTI_TURN_SOURCE_TASKS = ("grounded_answer", "scenario_application", "temporal_sensitivity")

TASK_SPECS = {
    "fact_definition": {
        "instruction": "Vastaa suomeksi lyhyesti, juridisesti täsmällisesti ja käytä vain annettua lakitekstiä.",
        "task_goal": "Kirjoita luonnollinen kysymys, joka pyytää selittämään säännön, määritelmän tai perusvaikutuksen.",
        "answer_style": "2-4 virkettä, ei pitkiä luetteloita.",
        "question_styles": [
            "Mitä ... tarkoittaa tai millainen sääntö tässä asetetaan?",
            "Milloin ... tai missä tilanteessa ...?",
            "Miten ... määräytyy tai toteutuu?",
            "Onko ... sallittua, mahdollista tai lain soveltamisalan piirissä?",
            "Keneen tai mihin tilanteeseen sääntöä sovelletaan?",
        ],
    },
    "statute_localization": {
        "instruction": "Nimeä laki ja lainkohta täsmällisesti ja vastaa suomeksi lyhyesti.",
        "task_goal": "Kirjoita luonnollinen kysymys, jossa käyttäjä haluaa tietää, mistä laista tai pykälästä asia tarkistetaan.",
        "answer_style": "1-3 virkettä, laki ja pykälä mainittava.",
        "question_styles": [
            "Mistä laista tai pykälästä tämä tarkistetaan?",
            "Missä kohdassa säädetään tästä nimenomaisesti?",
            "Onko tälle asialle oma pykälä tai momentti?",
            "Mihin lainkohtaan pitäisi katsoa ensin?",
        ],
    },
    "grounded_answer": {
        "instruction": "Vastaa vain annetun lakitekstin perusteella äläkä lisää ulkopuolista tietoa.",
        "task_goal": "Kirjoita kysymys, joka voidaan ratkaista suoraan annetusta lakitekstistä.",
        "answer_style": "2-4 virkettä, vastaus tiukasti grounded.",
        "question_styles": [
            "Voiko ...?",
            "Saako ...?",
            "Mitä laki sanoo siitä, että ...?",
            "Millä edellytyksillä ...?",
        ],
    },
    "scenario_application": {
        "instruction": "Vastaa suomeksi varovaisesti ja sovella vain annettua lakitekstiä annettuun tilanteeseen.",
        "task_goal": "Kirjoita lyhyt realistinen elämäntilanne, jossa tämän lainkohdan soveltaminen on olennainen.",
        "answer_style": "2-4 virkettä, ei kategorisia väitteitä jos lakiteksti jättää harkintaa.",
        "question_styles": [
            "Kirjoita minä-muotoinen arkitilanne: Voinko ...?",
            "Kirjoita lyhyt neuvoa kysyvä tilanne: Mulle kävi näin, mitä laki sanoo?",
            "Kirjoita realistinen tilanne, jossa käyttäjä kysyy saako tai voiko hän tehdä jotakin.",
        ],
    },
    "temporal_sensitivity": {
        "instruction": "Korosta ajantasaisen lain ja voimaantulon merkitystä. Vastaa suomeksi lyhyesti.",
        "task_goal": "Kirjoita kysymys, jossa ajankohta, voimassaolo tai nykyisen säännön tarkistaminen on olennainen.",
        "answer_style": "2-4 virkettä, mainitse laki, lainkohta ja ajallinen näkökulma.",
        "question_styles": [
            "Onko tämä sääntö voimassa nyt?",
            "Milloin tämä tuli voimaan tai milloin sitä aletaan soveltaa?",
            "Sovelletaanko tätä vielä vuonna X / tänään / nykytilanteessa?",
            "Muuttuuko vastaus sen mukaan, onko asia ennen vai jälkeen voimaantulon?",
        ],
    },
    NEGATIVE_TASK: {
        "instruction": (
            "Jos annettu lakiteksti ei riitä luotettavaan vastaukseen, kerro se suomeksi selvästi, lyhyesti ja "
            "juridisesti varovaisesti."
        ),
        "task_goal": (
            "Kirjoita uskottava käyttäjän kysymys, johon annettu lakiteksti ei yksin riitä, ja kirjoita vastaus, "
            "jossa kerrot, ettei asiaa voi ratkaista luotettavasti vain tämän tekstin perusteella."
        ),
        "answer_style": "1-3 virkettä, kerro mikä tieto puuttuu tai miksi lisälähde tarvitaan.",
        "question_styles": [
            "Kysy sellaista yksityiskohtaa, joka vaatisi toisen lain tai tarkemman säännöksen sisällön.",
            "Kysy, mitä tarkkoja edellytyksiä, menettelyä tai poikkeuksia sovelletaan, vaikka niitä ei tässä tekstissä ole.",
            "Kysy, onko sääntö voimassa nyt tai milloin sitä sovelletaan, vaikka voimaantuloa ei anneta.",
        ],
    },
    MULTI_TURN_TASK: {
        "instruction": (
            "Vastaa suomeksi keskustelumuodossa. Ensimmäinen vastaus ja jatkovastaus saavat nojata vain annettuun "
            "lakitekstiin ja niissä pitää säilyä sama juridinen varovaisuus."
        ),
        "task_goal": (
            "Kirjoita kaksikierroksinen keskustelu: käyttäjä kysyy ensin luonnollisen kysymyksen, avustaja vastaa, "
            "sitten käyttäjä esittää lyhyen jatkokysymyksen samaan lainkohtaan perustuen ja avustaja vastaa uudelleen."
        ),
        "answer_style": "Molemmat avustajan vastaukset 1-3 virkettä, ei ulkopuolista tietoa.",
        "question_styles": [
            "Ensimmäinen kysymys yleinen, toinen täsmentävä jatkokysymys samasta lainkohdasta.",
            "Ensimmäinen kysymys käytännöllinen, toinen jatkokysymys lainkohdan tarkemmasta merkityksestä.",
            "Ensimmäinen kysymys neutraali, toinen jatkokysymys ajallisesta tai soveltamisalan rajasta.",
        ],
    },
}


SYSTEM_PROMPT = (
    "Olet suomalaisen lain asiantuntija, joka laatii koulutusdataa.\n"
    "Työskentelet aina non-thinking moodissa.\n"
    "Älä koskaan kirjoita <think> tai muuta sisäistä päättelyä.\n"
    "Käytä vain annettua lakitekstiä ja annettuja metatietoja.\n"
    "Älä keksi tosiseikkoja, poikkeuksia, oikeustapauksia tai lisälähteitä.\n"
    "Jos annettu lakiteksti ei riitä turvalliseen kysymys-vastauspariin, palauta status FAIL.\n"
    "Palauta aina vain yksi JSON-objekti ilman mitään muuta tekstiä."
)

NEGATIVE_SYSTEM_PROMPT = (
    "Olet suomalaisen lain asiantuntija, joka laatii koulutusdataa refusal-tilanteisiin.\n"
    "Työskentelet aina non-thinking moodissa.\n"
    "Älä koskaan kirjoita <think> tai muuta sisäistä päättelyä.\n"
    "Käytä vain annettua lakitekstiä ja annettuja metatietoja.\n"
    "Tavoitteesi on laatia hyvä esimerkki tilanteesta, jossa annettu lakiteksti ei riitä luotettavaan vastaukseen.\n"
    "Älä keksi puuttuvaa sääntöä, vaan kerro käyttäjälle mitä lisätietoa puuttuu.\n"
    "Palauta aina vain yksi JSON-objekti ilman mitään muuta tekstiä."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Finlex-Instruct requests and generate GPT-4o teacher outputs with the OpenAI API."
    )
    parser.add_argument("--mode", choices=["build", "generate"], default="build")
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--requests-jsonl", type=Path)
    parser.add_argument("--openai-model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--teacher-model-name", default=TEACHER_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default="finlex_instruct_v1_teacher")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--per-domain-task", type=int, default=20)
    parser.add_argument("--min-chars", type=int, default=220)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--negative-ratio", type=float, default=0.08)
    parser.add_argument("--multi-turn-ratio", type=float, default=0.10)
    parser.add_argument("--variant-repeat", type=int, default=1)
    parser.add_argument("--limit-requests", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--openai-timeout", type=float, default=120.0)
    parser.add_argument("--openai-max-retries", type=int, default=6)
    parser.add_argument("--request-delay-seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def split_paragraphs(text: str) -> list[str]:
    return [normalize_ws(line) for line in (text or "").splitlines() if normalize_ws(line)]


def render_presented_text(chunk: dict) -> tuple[str, int]:
    paragraphs = split_paragraphs(chunk.get("chunk_text", ""))
    if len(paragraphs) <= 1:
        return chunk["chunk_text"], max(len(paragraphs), 1)
    rendered = "\n".join(f"{idx} mom. {paragraph}" for idx, paragraph in enumerate(paragraphs, start=1))
    return rendered, len(paragraphs)


def load_chunks(path: Path, split: str, min_chars: int, max_chars: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] != split:
                continue
            if not row.get("section_heading"):
                continue
            chunk_char_len = row.get("chunk_char_len")
            if chunk_char_len is None:
                chunk_char_len = len(normalize_ws(row.get("chunk_text", "")))
                row["chunk_char_len"] = chunk_char_len
            if not (min_chars <= chunk_char_len <= max_chars):
                continue
            rows.append(row)
    return rows


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def prefers_temporal(chunk: dict) -> bool:
    date_issued = chunk.get("date_issued") or ""
    return bool(chunk.get("entry_into_force_text")) or date_issued >= "2010-01-01"


def classify_negative_reason(chunk: dict) -> str | None:
    text = chunk["chunk_text"].lower()
    if "säädetään erikseen" in text:
        return "external_reference"
    if re.search(r"\(\d+/\d+\)", text) or re.search(r"\b\d+\s*§:n\b|\b\d+\s*§:ssä\b", text):
        return "external_reference"
    if not (chunk.get("entry_into_force_text") or "").strip():
        return "temporal_gap"
    return None


def negative_instruction_hint(reason_type: str) -> str:
    if reason_type == "temporal_gap":
        return "Muotoile kysymys niin, että käyttäjä kysyy voimassaolosta, voimaantulosta tai nykytilanteesta."
    return (
        "Muotoile kysymys niin, että siihen vastaaminen vaatisi toisen lain, toisen pykälän tai erikseen säädetyn "
        "menettelyn sisällön."
    )


def looks_good_for_multi_turn(chunk: dict) -> bool:
    paragraphs = split_paragraphs(chunk["chunk_text"])
    return len(paragraphs) >= 2 or chunk["chunk_char_len"] >= 320


def bucket_candidates(chunks: list[dict], task_type: str) -> list[dict]:
    if task_type == "temporal_sensitivity":
        preferred = [chunk for chunk in chunks if prefers_temporal(chunk)]
        return preferred or list(chunks)
    return list(chunks)


def round_robin_pick(items: list, limit: int, seed: int, key_fn=None) -> list:
    if len(items) <= limit:
        return list(items)
    if key_fn is None:
        key_fn = lambda item: item["doc_number"]
    rng = random.Random(seed)
    by_law = defaultdict(list)
    for item in items:
        by_law[key_fn(item)].append(item)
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
        leftovers = [item for grouped_items in by_law.values() for item in grouped_items]
        rng.shuffle(leftovers)
        picked.extend(leftovers[: limit - len(picked)])
    return picked[:limit]


def allocate_counts(total: int, keys: tuple[str, ...]) -> dict[str, int]:
    counts = {key: total // len(keys) for key in keys}
    for key in keys[: total % len(keys)]:
        counts[key] += 1
    return counts


def question_style_hint(task_type: str, request_id: str, variant_index: int = 1) -> str:
    styles = TASK_SPECS[task_type].get("question_styles", [])
    if not styles:
        return ""
    try:
        match = re.search(r"_(\d+)(?:_v(\d+))?$", request_id)
        if match is None:
            raise ValueError
        serial = int(match.group(1))
    except ValueError:
        serial = sum(ord(char) for char in request_id)
    return styles[(serial - 1 + max(variant_index - 1, 0)) % len(styles)]


def teacher_user_prompt(
    chunk: dict,
    task_type: str,
    request_id: str,
    presented_text: str,
    moment_count: int,
    base_question_type: str,
    negative_reason_type: str,
    variant_index: int,
    variant_total: int,
) -> str:
    spec = TASK_SPECS[task_type]
    style_hint = question_style_hint(task_type, request_id, variant_index=variant_index)
    temporal_note = ""
    if task_type == "temporal_sensitivity":
        temporal_note = (
            f"\nVoimaantuloteksti: {chunk.get('entry_into_force_text') or 'ei erillistä voimaantulotekstiä saatavilla'}"
        )

    moment_note = ""
    if moment_count >= 2:
        moment_note = (
            f"\nMomenttijäsennys: Alla oleva lakiteksti on jaettu {moment_count} momenttiin. "
            "Jos vastaus perustuu yhteen tai useampaan momenttiin, merkitse gold_citations niihin momentteihin, "
            "esimerkiksi '1 luku 3 § 2 mom.'. Älä jätä citationia pelkälle pykälätasolle, jos relevantti momentti "
            "on pääteltävissä annetusta tekstistä. Jos vastaus perustuu useaan momenttiin, listaa ne erikseen."
        )

    common_header = (
        f"Tehtävätyyppi: {task_type}\n"
        f"Peruskategoria: {base_question_type}\n"
        f"Domain: {chunk['domain']}\n"
        f"Laki: {chunk['doc_title']} ({chunk['doc_number']})\n"
        f"Lainkohta: {chunk['full_citation']}\n"
        f"Pykälän otsikko: {chunk['section_heading']}\n"
        f"Päiväys: {chunk.get('date_issued') or 'ei saatavilla'}{temporal_note}{moment_note}\n"
    )
    if variant_total > 1:
        common_header += (
            f"Variantti: {variant_index}/{variant_total}. Laadi tästä samaan lähdekatkelmaan perustuva "
            "vaihtoehtoinen mutta edelleen luonnollinen ja grounded versio; älä toista täysin samaa kysymystä "
            "tai vastausta kuin aiemmissa ilmeisissä perusmuodoissa.\n"
        )
    common_header += (
        "\n"
        f"Tavoite: {spec['task_goal']}\n"
        f"Suositeltu kysymysmuoto: {style_hint}\n"
        f"Vastauksen tyyli: {spec['answer_style']}\n\n"
    )

    if task_type == NEGATIVE_TASK:
        return (
            common_header
            + 
            f"Lisäohje negatiiviselle näytteelle: {negative_instruction_hint(negative_reason_type)}\n\n"
            "Pakolliset säännöt:\n"
            "- Laadi tarkoituksella kysymys, johon annettu lakiteksti ei yksin riitä.\n"
            "- Kysymyksen pitää silti liittyä uskottavasti tähän lainkohtaan.\n"
            "- answer_fi:n ensimmäisen virkkeen pitää alkaa täsmälleen näin: 'Annettu lakiteksti ei yksin riitä luotettavaan vastaukseen.'\n"
            "- answer_fi:n pitää selvästi sanoa, ettei asiaa voi ratkaista luotettavasti vain annetun tekstin perusteella.\n"
            "- answer_fi:n pitää nimetä, mikä tieto puuttuu: esimerkiksi toisen lain sisältö, toisen pykälän tarkempi sääntely tai voimaantulotieto.\n"
            "- Älä keksi puuttuvaa sääntöä.\n"
            "- gold_citations-listassa pitää olla annettu lainkohta; käytä momenttitasoa aina kun se käy ilmi annetusta tekstistä.\n"
            "- Palauta status OK vain, jos sait rakennettua hyvän refusal-esimerkin. Muuten palauta FAIL.\n\n"
            "Palauta täsmälleen tämä JSON-schema:\n"
            "{\n"
            '  "status": "OK" tai "FAIL",\n'
            '  "question_fi": "...",\n'
            '  "answer_fi": "...",\n'
            '  "gold_citations": ["..."],\n'
            '  "failure_reason": ""\n'
            "}\n\n"
            f"Instruction-kenttä, jota käytämme lopullisessa datasettissä:\n{spec['instruction']}\n\n"
            f"Lakiteksti:\n{presented_text}"
        )

    if task_type == MULTI_TURN_TASK:
        return (
            common_header
            + 
            "Pakolliset säännöt:\n"
            "- Kirjoita keskustelu suomeksi.\n"
            "- Ensimmäinen käyttäjän kysymys on luonnollinen ja lyhyt.\n"
            "- Ensimmäinen avustajan vastaus nojautuu vain annettuun lakitekstiin.\n"
            "- Toinen käyttäjän viesti on aito jatkokysymys, joka perustuu ensimmäiseen vastaukseen eikä aloita täysin uutta aihetta.\n"
            "- Toinen avustajan vastaus nojautuu edelleen vain annettuun lakitekstiin.\n"
            "- Älä lisää ulkopuolista tietoa, oikeustapauksia tai hallinnollisia käytäntöjä.\n"
            "- gold_citations-listassa pitää olla annettu lainkohta; käytä momenttitasoa aina kun se käy ilmi annetusta tekstistä.\n"
            "- Jos hyvää kaksikierroksista grounded-keskustelua ei voi laatia, palauta FAIL.\n\n"
            "Palauta täsmälleen tämä JSON-schema:\n"
            "{\n"
            '  "status": "OK" tai "FAIL",\n'
            '  "turn1_user_fi": "...",\n'
            '  "turn1_assistant_fi": "...",\n'
            '  "turn2_user_fi": "...",\n'
            '  "turn2_assistant_fi": "...",\n'
            '  "gold_citations": ["..."],\n'
            '  "failure_reason": ""\n'
            "}\n\n"
            f"Instruction-kenttä, jota käytämme lopullisessa datasettissä:\n{spec['instruction']}\n\n"
            f"Lakiteksti:\n{presented_text}"
        )

    return (
        common_header
        + 
        "Pakolliset säännöt:\n"
        "- Kysymys ja vastaus on kirjoitettava suomeksi.\n"
        "- Kysymys pitää kuulostaa luonnolliselta käyttäjän kysymykseltä.\n"
        "- Noudata suositeltua kysymysmuotoa ja vaihtele kysymyksen aloitusta; älä käytä aina samaa Miten/Milloin-rakennetta.\n"
        "- Vastaus saa nojata vain annettuun lakitekstiin.\n"
        "- Vastaus ei saa viitata muihin lakeihin, jos niitä ei näy tekstissä.\n"
        "- gold_citations-listassa pitää olla ainakin annettu lainkohta.\n"
        "- Jos vastaus perustuu selvästi tiettyyn momenttiin tai kohtaan, merkitse gold_citations mahdollisimman tarkasti momentti- tai kohtatasolle, esimerkiksi '1 luku 3 § 2 mom.' tai '5 § 1 mom. 3 kohta'.\n"
        "- Jos annettu teksti on jaettu useaan momenttiin ja relevantti momentti on pääteltävissä, älä jätä citationia pelkälle pykälätasolle.\n"
        "- Jos momentti- tai kohtataso ei käy luotettavasti ilmi annetusta tekstistä, käytä pykälätasoani.\n"
        "- Jos turvallista grounded paria ei voi laatia, palauta status FAIL.\n\n"
        "Palauta täsmälleen tämä JSON-schema:\n"
        "{\n"
        '  "status": "OK" tai "FAIL",\n'
        '  "question_fi": "...",\n'
        '  "answer_fi": "...",\n'
        '  "gold_citations": ["..."],\n'
        '  "failure_reason": ""\n'
        "}\n\n"
        f"Instruction-kenttä, jota käytämme lopullisessa datasettissä:\n{spec['instruction']}\n\n"
        f"Lakiteksti:\n{presented_text}"
    )


def build_request_record(
    chunk: dict,
    task_type: str,
    request_id: str,
    *,
    request_kind: str = "standard",
    base_question_type: str | None = None,
    negative_reason_type: str = "",
    dialogue_turns: int = 1,
    base_request_id: str | None = None,
    variant_index: int = 1,
    variant_total: int = 1,
) -> dict:
    presented_text, moment_count = render_presented_text(chunk)
    base_question_type = base_question_type or task_type
    prompt = teacher_user_prompt(
        chunk=chunk,
        task_type=task_type,
        request_id=request_id,
        presented_text=presented_text,
        moment_count=moment_count,
        base_question_type=base_question_type,
        negative_reason_type=negative_reason_type,
        variant_index=variant_index,
        variant_total=variant_total,
    )
    system_prompt = NEGATIVE_SYSTEM_PROMPT if task_type == NEGATIVE_TASK else SYSTEM_PROMPT
    return {
        "request_id": request_id,
        "base_request_id": base_request_id or request_id,
        "split": chunk["split"],
        "domain": chunk["domain"],
        "task_type": task_type,
        "request_kind": request_kind,
        "base_question_type": base_question_type,
        "negative_reason_type": negative_reason_type,
        "dialogue_turns": dialogue_turns,
        "variant_index": variant_index,
        "variant_total": variant_total,
        "instruction": TASK_SPECS[task_type]["instruction"],
        "source_chunk_id": chunk["chunk_id"],
        "source_doc_number": chunk["doc_number"],
        "source_doc_title": chunk["doc_title"],
        "source_local_citation": chunk["citation"],
        "source_citation": chunk["full_citation"],
        "source_section_heading": chunk["section_heading"],
        "source_chunk_text": chunk["chunk_text"],
        "source_presented_text": presented_text,
        "source_moment_count": moment_count,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }


def strip_thinking(text: str) -> str:
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def extract_json_object(text: str) -> dict | None:
    text = strip_thinking(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def build_final_record(request: dict, payload: dict, teacher_model_name: str = TEACHER_MODEL_NAME) -> dict:
    task_type = request["task_type"]
    citations = normalize_citations(request, payload.get("gold_citations", []))
    if task_type == MULTI_TURN_TASK:
        turn1_user = normalize_ws(payload["turn1_user_fi"])
        turn1_assistant = normalize_ws(payload["turn1_assistant_fi"])
        turn2_user = normalize_ws(payload["turn2_user_fi"])
        turn2_assistant = normalize_ws(payload["turn2_assistant_fi"])
        prompt = f"Käyttäjä: {turn1_user}\nAvustaja: {turn1_assistant}\nKäyttäjä: {turn2_user}"
        answer = turn2_assistant
        messages = [
            {"role": "user", "content": turn1_user},
            {"role": "assistant", "content": turn1_assistant},
            {"role": "user", "content": turn2_user},
            {"role": "assistant", "content": turn2_assistant},
        ]
    else:
        question = normalize_ws(payload["question_fi"])
        answer = normalize_ws(payload["answer_fi"])
        if task_type == "grounded_answer":
            prompt = f"Kysymys: {question}\n\nLakiteksti:\n{request['source_chunk_text']}"
        else:
            prompt = question
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    return {
        "id": request["request_id"],
        "version": "finlex_instruct_v1",
        "split": request["split"],
        "domain": request["domain"],
        "question_type": task_type,
        "base_question_type": request.get("base_question_type", task_type),
        "request_kind": request.get("request_kind", "standard"),
        "base_request_id": request.get("base_request_id", request["request_id"]),
        "variant_index": request.get("variant_index", 1),
        "variant_total": request.get("variant_total", 1),
        "instruction": request["instruction"],
        "prompt": prompt,
        "answer": answer,
        "messages": messages,
        "dialogue_turns": request.get("dialogue_turns", 1),
        "answerability": "insufficient_evidence" if task_type == NEGATIVE_TASK else "answerable",
        "negative_sample": task_type == NEGATIVE_TASK,
        "gold_citations": citations,
        "source_chunk_id": request["source_chunk_id"],
        "source_doc_number": request["source_doc_number"],
        "source_doc_title": request["source_doc_title"],
        "source_local_citation": request.get("source_local_citation", ""),
        "source_citation": request["source_citation"],
        "source_section_heading": request["source_section_heading"],
        "source_moment_count": request.get("source_moment_count", 0),
        "teacher_model": teacher_model_name,
    }


def normalize_citations(request: dict, citations: list[str]) -> list[str]:
    doc_number = request["source_doc_number"]
    doc_title = request["source_doc_title"]
    source_prefix = f"{request['source_doc_number']} {request['source_doc_title']}, "
    normalized = []
    seen = set()
    local_citation = normalize_ws(request.get("source_local_citation", ""))
    for item in citations:
        citation = normalize_ws(item)
        if not citation:
            continue
        if re.fullmatch(r"\d+\s*(mom\.|momentti)", citation):
            citation = f"{source_prefix}{local_citation} {citation}"
        if doc_number in citation and doc_title not in citation and citation.startswith(doc_number):
            remainder = citation[len(doc_number) :].lstrip(" ,")
            citation = f"{doc_number} {doc_title}"
            if remainder:
                citation = f"{citation}, {remainder}"
        elif doc_number not in citation:
            looks_local = bool(re.search(r"\b\d+\s*§\b|\bluku\b|\bmom\.\b|\bkohta\b", citation))
            if looks_local or citation == local_citation or citation.startswith(local_citation):
                citation = f"{source_prefix}{citation}"
        if citation not in seen:
            seen.add(citation)
            normalized.append(citation)
    return normalized


def task_max_new_tokens(request: dict, default_max_new_tokens: int) -> int:
    if request["task_type"] == MULTI_TURN_TASK:
        return max(default_max_new_tokens, 560)
    if request["task_type"] == NEGATIVE_TASK:
        return max(default_max_new_tokens, 420)
    return default_max_new_tokens


def validate_generation(request: dict, payload: dict) -> tuple[bool, str]:
    if payload.get("status") != "OK":
        return False, payload.get("failure_reason", "status_not_ok")
    citations = normalize_citations(request, payload.get("gold_citations", []))
    if request["task_type"] == MULTI_TURN_TASK:
        required = {
            "turn1_user_fi": normalize_ws(payload.get("turn1_user_fi", "")),
            "turn1_assistant_fi": normalize_ws(payload.get("turn1_assistant_fi", "")),
            "turn2_user_fi": normalize_ws(payload.get("turn2_user_fi", "")),
            "turn2_assistant_fi": normalize_ws(payload.get("turn2_assistant_fi", "")),
        }
        for key, value in required.items():
            if not value:
                return False, f"empty_{key}"
            if "<think>" in value or "</think>" in value:
                return False, f"thinking_tokens_in_{key}"
    else:
        question = normalize_ws(payload.get("question_fi", ""))
        answer = normalize_ws(payload.get("answer_fi", ""))
        if not question:
            return False, "empty_question"
        if not answer:
            return False, "empty_answer"
        if "<think>" in answer or "</think>" in answer:
            return False, "thinking_tokens_in_answer"
        if request["task_type"] == NEGATIVE_TASK:
            lowered = answer.lower()
            explicit_markers = (
                "annettu lakiteksti ei yksin riitä",
                "ei voi",
                "ei voida",
                "ei riitä",
                "ei käy ilmi",
                "ei selviä",
                "ei sisällä",
                "ei ole annettu",
                "ei voida varmistaa",
                "puuttuu",
            )
            if not any(marker in lowered for marker in explicit_markers):
                return False, "negative_answer_not_explicit_enough"
    if not citations:
        return False, "empty_citations"
    if request["source_doc_number"] not in " ".join(citations):
        return False, "missing_source_doc_number_in_citations"
    return True, "ok"


def build_openai_client(timeout: float, max_retries: int):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("The openai package is required for --mode generate. Run: pip install openai") from exc

    try:
        return OpenAI(timeout=timeout, max_retries=max_retries)
    except Exception as exc:
        raise SystemExit(
            "Could not initialize the OpenAI client. Set OPENAI_API_KEY or configure the OpenAI SDK environment."
        ) from exc


def openai_usage_to_dict(usage) -> dict | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    try:
        return dict(usage)
    except TypeError:
        return {"raw": str(usage)}


def generate_openai_text(
    client,
    request: dict,
    *,
    model: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, dict]:
    completion = client.chat.completions.create(
        model=model,
        messages=request["messages"],
        temperature=temperature,
        top_p=top_p,
        max_completion_tokens=task_max_new_tokens(request, max_new_tokens),
        response_format={"type": "json_object"},
        store=False,
    )
    choice = completion.choices[0]
    raw_text = (choice.message.content or "").strip()
    metadata = {
        "openai_response_id": completion.id,
        "openai_model": completion.model,
        "finish_reason": choice.finish_reason,
        "usage": openai_usage_to_dict(completion.usage),
    }
    return raw_text, metadata


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def build_requests(args: argparse.Namespace) -> list[dict]:
    random.seed(args.seed)
    chunks = load_chunks(
        path=args.chunks_jsonl,
        split=args.split,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    grouped = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["domain"]].append(chunk)

    requests = []
    variant_total = max(args.variant_repeat, 1)
    for domain in ("employment", "housing", "welfare"):
        domain_chunks = grouped[domain]
        for task_type in TASK_ORDER:
            candidates = bucket_candidates(domain_chunks, task_type)
            selected = round_robin_pick(
                items=candidates,
                limit=args.per_domain_task,
                seed=args.seed + len(requests) + len(task_type),
            )
            for chunk in selected:
                base_request_id = f"{args.split}_{domain}_{task_type}_{len(requests) + 1:04d}"
                for variant_index in range(1, variant_total + 1):
                    request_id = (
                        base_request_id if variant_total == 1 else f"{base_request_id}_v{variant_index:02d}"
                    )
                    requests.append(
                        build_request_record(
                            chunk=chunk,
                            task_type=task_type,
                            request_id=request_id,
                            base_request_id=base_request_id,
                            variant_index=variant_index,
                            variant_total=variant_total,
                        )
                    )

    standard_total = len(requests)
    negative_total = round(standard_total * max(args.negative_ratio, 0.0))
    multi_turn_total = round(standard_total * max(args.multi_turn_ratio, 0.0))

    if negative_total:
        negative_base_total = max(1, (negative_total + variant_total - 1) // variant_total)
        domain_negative_counts = allocate_counts(negative_base_total, ("employment", "housing", "welfare"))
        for domain in ("employment", "housing", "welfare"):
            candidate_items = []
            for chunk in grouped[domain]:
                reason = classify_negative_reason(chunk)
                if reason is None:
                    continue
                candidate_items.append({"chunk": chunk, "reason": reason})
            selected = round_robin_pick(
                items=candidate_items,
                limit=domain_negative_counts[domain],
                seed=args.seed + 700 + len(domain),
                key_fn=lambda item: item["chunk"]["doc_number"],
            )
            for item in selected:
                base_request_id = f"{args.split}_{domain}_{NEGATIVE_TASK}_{len(requests) + 1:04d}"
                for variant_index in range(1, variant_total + 1):
                    request_id = (
                        base_request_id if variant_total == 1 else f"{base_request_id}_v{variant_index:02d}"
                    )
                    requests.append(
                        build_request_record(
                            chunk=item["chunk"],
                            task_type=NEGATIVE_TASK,
                            request_id=request_id,
                            request_kind="negative",
                            base_question_type="insufficient_evidence",
                            negative_reason_type=item["reason"],
                            base_request_id=base_request_id,
                            variant_index=variant_index,
                            variant_total=variant_total,
                        )
                    )

    if multi_turn_total:
        multi_turn_base_total = max(1, (multi_turn_total + variant_total - 1) // variant_total)
        domain_multi_turn_counts = allocate_counts(multi_turn_base_total, ("employment", "housing", "welfare"))
        for domain in ("employment", "housing", "welfare"):
            candidates = [chunk for chunk in grouped[domain] if looks_good_for_multi_turn(chunk)]
            selected = round_robin_pick(
                items=candidates,
                limit=domain_multi_turn_counts[domain],
                seed=args.seed + 900 + len(domain),
            )
            for index, chunk in enumerate(selected, start=1):
                base_question_type = MULTI_TURN_SOURCE_TASKS[(index - 1) % len(MULTI_TURN_SOURCE_TASKS)]
                base_request_id = f"{args.split}_{domain}_{MULTI_TURN_TASK}_{len(requests) + 1:04d}"
                for variant_index in range(1, variant_total + 1):
                    request_id = (
                        base_request_id if variant_total == 1 else f"{base_request_id}_v{variant_index:02d}"
                    )
                    requests.append(
                        build_request_record(
                            chunk=chunk,
                            task_type=MULTI_TURN_TASK,
                            request_id=request_id,
                            request_kind="multi_turn",
                            base_question_type=base_question_type,
                            dialogue_turns=2,
                            base_request_id=base_request_id,
                            variant_index=variant_index,
                            variant_total=variant_total,
                        )
                    )

    if args.limit_requests:
        requests = requests[: args.limit_requests]
    return requests


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.requests_jsonl is not None:
        requests = load_jsonl(args.requests_jsonl)
        requests_path = args.requests_jsonl
    else:
        requests = build_requests(args)
        requests_path = args.output_dir / f"{args.output_prefix}_{args.split}_requests.jsonl"
        write_jsonl(requests_path, requests)

    stats = {
        "split": args.split,
        "requests": len(requests),
        "per_domain_task": args.per_domain_task,
        "domains": {},
    }
    grouped = defaultdict(int)
    for request in requests:
        grouped[f"{request['domain']}::{request['task_type']}"] += 1
    stats["domains"] = dict(sorted(grouped.items()))
    stats_path = args.output_dir / f"{args.output_prefix}_{args.split}_requests_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.mode == "build":
        print(json.dumps({"requests": str(requests_path), "stats": str(stats_path)}, ensure_ascii=False))
        return

    dataset_path = args.output_dir / f"{args.output_prefix}_{args.split}_generated.jsonl"
    raw_path = args.output_dir / f"{args.output_prefix}_{args.split}_raw.jsonl"

    generated_rows = load_jsonl(dataset_path) if args.resume and dataset_path.exists() else []
    raw_rows = load_jsonl(raw_path) if args.resume and raw_path.exists() else []
    processed_ids = {
        row["request_id"]
        for row in raw_rows
        if row.get("request_id") and row.get("status") != "api_failed"
    }
    pending_requests = [request for request in requests if request["request_id"] not in processed_ids]

    client = build_openai_client(timeout=args.openai_timeout, max_retries=args.openai_max_retries)
    print(
        json.dumps(
            {
                "event": "init_openai_client",
                "openai_model": args.openai_model,
                "teacher_model_name": args.teacher_model_name,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "resume": args.resume,
                "already_processed": len(processed_ids),
                "pending_requests": len(pending_requests),
            },
            ensure_ascii=False,
        )
    )

    dataset_mode = "a" if args.resume and dataset_path.exists() else "w"
    raw_mode = "a" if args.resume and raw_path.exists() else "w"
    dataset_handle = dataset_path.open(dataset_mode, encoding="utf-8")
    raw_handle = raw_path.open(raw_mode, encoding="utf-8")
    already_processed_count = len(processed_ids)
    for batch_start in range(0, len(pending_requests), max(1, args.batch_size)):
        batch = pending_requests[batch_start : batch_start + max(1, args.batch_size)]
        for offset, request in enumerate(batch, start=1):
            request_index = already_processed_count + batch_start + offset
            print(
                json.dumps(
                    {
                        "event": "generate_request",
                        "index": request_index,
                        "total": len(requests),
                        "request_id": request["request_id"],
                        "task_type": request["task_type"],
                        "domain": request["domain"],
                    },
                    ensure_ascii=False,
                )
            )
            raw_text = ""
            payload = None
            api_metadata = {}
            status = "api_failed"
            reason = "openai_request_failed"
            try:
                raw_text, api_metadata = generate_openai_text(
                    client=client,
                    request=request,
                    model=args.openai_model,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                payload = extract_json_object(raw_text)
                status = "parse_failed"
                reason = "invalid_json"
                if payload is not None:
                    ok, reason = validate_generation(request, payload)
                    status = "ok" if ok else "rejected"
                    if ok:
                        final_record = build_final_record(
                            request,
                            payload,
                            teacher_model_name=args.teacher_model_name,
                        )
                        generated_rows.append(final_record)
                        append_jsonl_row(dataset_handle, final_record)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            print(
                json.dumps(
                    {
                        "event": "request_result",
                        "request_id": request["request_id"],
                        "status": status,
                        "reason": reason,
                    },
                    ensure_ascii=False,
                )
            )
            raw_row = {
                "request_id": request["request_id"],
                "status": status,
                "reason": reason,
                "teacher_model": args.teacher_model_name,
                "openai_model_requested": args.openai_model,
                "api": api_metadata,
                "raw_text": raw_text,
                "parsed": payload,
            }
            raw_rows.append(raw_row)
            append_jsonl_row(raw_handle, raw_row)
            if args.request_delay_seconds > 0:
                time.sleep(args.request_delay_seconds)
    dataset_handle.close()
    raw_handle.close()
    print(
        json.dumps(
            {
                "requests": str(requests_path),
                "generated_dataset": str(dataset_path),
                "raw_outputs": str(raw_path),
                "accepted": len(generated_rows),
                "total": len(raw_rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
