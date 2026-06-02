#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


WORD_RE = re.compile(r"\d+/\d+|\d+|[a-zA-ZåäöÅÄÖ]+", re.UNICODE)
WS_RE = re.compile(r"\s+")
LAW_ID_RE = re.compile(r"\b\d{1,4}/\d{2,4}\b")
SECTION_RE = re.compile(r"(?:(\d{1,3})\s*luku\s*)?(\d{1,3})\s*§", re.IGNORECASE)
STOPWORDS = {
    "ja",
    "on",
    "jos",
    "tai",
    "se",
    "tämä",
    "tata",
    "siinä",
    "mistä",
    "mihin",
    "missä",
    "kohdassa",
    "säännös",
    "säädetään",
    "löytyy",
    "pykälästä",
    "momentista",
    "lain",
    "laissa",
    "pykälä",
    "momentti",
    "kohdan",
    "asia",
}

LOCALIZATION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bmistä\b.*\b(säädetään|löytyy|pykälä|momentti|lainkohd)",
        r"\bmihin\b.*\b(lainkoht|pykäl|moment)",
        r"\bmissä kohdassa\b",
        r"\bmissä pykälässä\b",
        r"\bmissä momentissa\b",
        r"\bkatsoa\b",
        r"\boma pykälä\b",
    ]
]
TEMPORAL_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bvoimassa\b",
        r"\bvoimaan\b",
        r"\bvoimaantul",
        r"\bsiirtym",
        r"\bmääräaika\b",
        r"\bviimeistään\b",
        r"\bennen\b",
        r"\bjälkeen\b",
        r"\bmilloin\b",
        r"\bkuinka kauan\b",
        r"\b12\.\d{1,2}\.\d{4}\b",
        r"\b\d{1,2}\.\d{1,2}\.\d{4}\b",
        r"\bvuonna\b",
        r"\balkaen\b",
        r"\bpäätty",
    ]
]
SCENARIO_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bjos\b",
        r"\bvoiko\b",
        r"\bsaako\b",
        r"\bolen\b",
        r"\bminulla\b",
        r"\bmeillä\b",
        r"\bhenkilö\b",
        r"\btyöntekijä\b",
        r"\byritys\b",
        r"\btilanteessa\b",
        r"\btapauksessa\b",
    ]
]
FACT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"^\s*mitä tarkoitetaan\b",
        r"^\s*mitä .* tarkoittaa\b",
        r"^\s*mikä on\b",
        r"^\s*kuka on\b",
        r"^\s*kuka voi\b",
        r"^\s*milloin .* oikeus\b",
        r"^\s*milloin .* velvollinen\b",
        r"^\s*kuinka pitkä\b",
        r"^\s*kuinka suuri\b",
    ]
]
TEMPORAL_HEADINGS = ("voimaantulo", "siirtymäsäänn", "siirtymäsäännök", "siirtymä")


def normalize_ws(text: str) -> str:
    return WS_RE.sub(" ", (text or "").replace("\u00a0", " ")).strip()


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text or "")]


def stem_token(token: str) -> str:
    token = token.lower()
    if token in STOPWORDS:
        return ""
    if token.isdigit():
        return token
    return token[:5] if len(token) >= 5 else token


def stem_set(text: str) -> set[str]:
    return {stem for tok in tokenize(text) if (stem := stem_token(tok))}


def chargrams(text: str, n: int = 3) -> list[str]:
    text = normalize_ws(text).lower()
    if len(text) <= n:
        return [text] if text else []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def build_index_text(row: dict) -> str:
    parts = [
        row.get("doc_number", ""),
        row.get("doc_title", ""),
        row.get("path_prefix", ""),
        row.get("section_num", ""),
        row.get("section_heading", ""),
        row.get("citation", ""),
        row.get("full_citation", ""),
        row.get("chunk_text", ""),
        row.get("entry_into_force_text", ""),
    ]
    return "\n".join(part for part in parts if part)


def infer_query_route(question: str) -> str:
    text = question or ""
    if any(p.search(text) for p in LOCALIZATION_PATTERNS):
        return "statute_localization"
    if any(p.search(text) for p in FACT_PATTERNS):
        return "fact_definition"
    if any(p.search(text) for p in TEMPORAL_PATTERNS):
        return "temporal_sensitivity"
    if any(p.search(text) for p in SCENARIO_PATTERNS):
        return "scenario_application"
    return "grounded_answer"


def parse_query_metadata(question: str) -> dict:
    q = normalize_ws(question)
    law_ids = set(LAW_ID_RE.findall(q))
    section_numbers = set()
    chapter_numbers = set()
    for chp, sec in SECTION_RE.findall(q):
        section_numbers.add(sec)
        if chp:
            chapter_numbers.add(chp)
    return {
        "law_ids": law_ids,
        "section_numbers": section_numbers,
        "chapter_numbers": chapter_numbers,
        "tokens": tokenize(q),
        "text": q,
    }


@dataclass
class RetrievedChunk:
    row: dict
    score: float
    route: str
    score_breakdown: dict[str, float]


@dataclass(frozen=True)
class RetrievalPreset:
    name: str
    method_label: str
    use_bm25: bool = True
    use_chargrams: bool = True
    use_rerank: bool = True
    use_anchor_expansion: bool = True
    use_route_features: bool = True
    use_heading_overlap: bool = True
    use_stem_overlap: bool = True
    use_law_bonus: bool = True
    use_section_bonus: bool = True
    use_same_law_bonus: bool = True
    use_route_bonus: bool = True
    use_short_bonus: bool = True


RETRIEVAL_PRESETS: dict[str, RetrievalPreset] = {
    "hybrid_full": RetrievalPreset(
        name="hybrid_full",
        method_label="hybrid_bm25_chargram_rerank",
    ),
    "bm25_only": RetrievalPreset(
        name="bm25_only",
        method_label="bm25_only",
        use_chargrams=False,
        use_rerank=False,
        use_anchor_expansion=False,
        use_route_features=False,
    ),
    "chargram_only": RetrievalPreset(
        name="chargram_only",
        method_label="chargram_only",
        use_bm25=False,
        use_rerank=False,
        use_anchor_expansion=False,
        use_route_features=False,
    ),
    "hybrid_no_rerank": RetrievalPreset(
        name="hybrid_no_rerank",
        method_label="hybrid_bm25_chargram",
        use_anchor_expansion=False,
        use_route_features=False,
        use_rerank=False,
    ),
    "hybrid_no_route": RetrievalPreset(
        name="hybrid_no_route",
        method_label="hybrid_bm25_chargram_rerank_no_route",
        use_route_features=False,
    ),
    "rerank_no_heading": RetrievalPreset(
        name="rerank_no_heading",
        method_label="hybrid_bm25_chargram_rerank_no_heading",
        use_heading_overlap=False,
    ),
    "rerank_no_stem": RetrievalPreset(
        name="rerank_no_stem",
        method_label="hybrid_bm25_chargram_rerank_no_stem",
        use_stem_overlap=False,
    ),
    "rerank_no_route_bonus": RetrievalPreset(
        name="rerank_no_route_bonus",
        method_label="hybrid_bm25_chargram_rerank_no_route_bonus",
        use_route_bonus=False,
    ),
    "rerank_similarity_only": RetrievalPreset(
        name="rerank_similarity_only",
        method_label="hybrid_bm25_chargram_rerank_similarity_only",
        use_heading_overlap=False,
        use_stem_overlap=False,
        use_law_bonus=False,
        use_section_bonus=False,
        use_same_law_bonus=False,
        use_route_bonus=False,
        use_short_bonus=False,
    ),
}


def get_retrieval_preset(name: str | None) -> RetrievalPreset:
    preset_name = name or "hybrid_full"
    if preset_name not in RETRIEVAL_PRESETS:
        raise ValueError(f"Unknown retrieval preset: {preset_name}")
    return RETRIEVAL_PRESETS[preset_name]


class FinlexHybridRetriever:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.num_docs = len(rows)
        self.word_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.word_df: dict[str, int] = {}
        self.doc_lengths: list[int] = []
        self.avgdl = 0.0

        self.char_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.char_doc_norms: list[float] = []
        self.char_df: dict[str, int] = {}

        self.doc_law = []
        self.doc_section = []
        self.doc_chapter = []
        self.doc_heading_tokens = []
        self.doc_heading_stems = []
        self.doc_citation_stems = []
        self.doc_kind = []
        self.doc_text_len = []
        self.doc_text_cache = []
        self.docs_by_law: dict[str, list[int]] = defaultdict(list)
        self.section_chunk_lookup: dict[tuple[str, str], int] = {}

        self._build()

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        allowed_splits: set[str] | None = None,
    ) -> "FinlexHybridRetriever":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if allowed_splits and row.get("split") not in allowed_splits:
                    continue
                rows.append(row)
        return cls(rows)

    def _build(self) -> None:
        char_doc_counts: dict[str, int] = defaultdict(int)
        word_doc_counts: dict[str, int] = defaultdict(int)
        char_doc_tfs: list[Counter[str]] = []

        for doc_idx, row in enumerate(self.rows):
            text = build_index_text(row)
            self.doc_text_cache.append(text)
            self.doc_law.append(row.get("doc_number", ""))
            self.doc_section.append(re.search(r"(\d{1,3})\s*§", row.get("section_num", "")) .group(1) if re.search(r"(\d{1,3})\s*§", row.get("section_num", "")) else "")
            self.doc_chapter.append(re.search(r"(\d{1,3})\s*luku", row.get("path_prefix", "")) .group(1) if re.search(r"(\d{1,3})\s*luku", row.get("path_prefix", "")) else "")
            self.doc_heading_tokens.append(set(tokenize(row.get("section_heading", ""))))
            self.doc_heading_stems.append(stem_set(row.get("section_heading", "")))
            self.doc_citation_stems.append(stem_set(row.get("full_citation", "")))
            self.doc_kind.append(row.get("chunk_kind", "section"))
            self.doc_text_len.append(len(row.get("chunk_text", "")))
            self.docs_by_law[row.get("doc_number", "")].append(doc_idx)
            if row.get("chunk_kind") == "section" and self.doc_section[-1]:
                self.section_chunk_lookup[(row.get("doc_number", ""), self.doc_section[-1])] = doc_idx

            words = tokenize(text)
            self.doc_lengths.append(len(words))
            word_freq = Counter(words)
            for term, tf in word_freq.items():
                self.word_postings[term].append((doc_idx, tf))
                word_doc_counts[term] += 1

            grams = Counter(chargrams(text))
            char_doc_tfs.append(grams)
            for gram in grams:
                char_doc_counts[gram] += 1

        self.avgdl = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.word_df = dict(word_doc_counts)
        self.char_df = dict(char_doc_counts)

        for doc_idx, grams in enumerate(char_doc_tfs):
            weights: dict[str, float] = {}
            for gram, tf in grams.items():
                idf = math.log((self.num_docs + 1.0) / (self.char_df[gram] + 1.0)) + 1.0
                weights[gram] = (1.0 + math.log(tf)) * idf
            norm = math.sqrt(sum(value * value for value in weights.values())) or 1.0
            self.char_doc_norms.append(norm)
            for gram, weight in weights.items():
                self.char_postings[gram].append((doc_idx, weight))

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        route: str | None = None,
        force_doc_number: str | None = None,
        preset: str = "hybrid_full",
    ) -> list[RetrievedChunk]:
        cfg = get_retrieval_preset(preset)
        route = route or infer_query_route(question)
        meta = parse_query_metadata(question)
        bm25_scores = self._bm25(question) if cfg.use_bm25 else {}
        char_scores = self._char_tfidf(question) if cfg.use_chargrams else {}
        candidate_doc_ids = self._candidate_docs(bm25_scores, char_scores, meta, route, force_doc_number, cfg)
        anchor_law = None
        if cfg.use_anchor_expansion or cfg.use_rerank:
            anchor_law = force_doc_number or self._anchor_law(candidate_doc_ids, bm25_scores, char_scores, meta)

        reranked: list[RetrievedChunk] = []
        max_bm25 = max(bm25_scores.values(), default=1.0) or 1.0
        max_char = max(char_scores.values(), default=1.0) or 1.0
        query_token_set = set(meta["tokens"])
        query_stems = stem_set(meta["text"])

        for doc_idx in candidate_doc_ids:
            row = self.rows[doc_idx]
            bm25_norm = bm25_scores.get(doc_idx, 0.0) / max_bm25
            char_norm = char_scores.get(doc_idx, 0.0) / max_char
            heading_overlap = 0.0
            stem_overlap = 0.0
            law_bonus = 0.0
            section_bonus = 0.0
            same_law_bonus = 0.0
            route_bonus = 0.0
            short_bonus = 0.0

            if cfg.use_rerank:
                if cfg.use_heading_overlap:
                    heading_overlap = len(query_token_set & self.doc_heading_tokens[doc_idx]) / max(
                        len(self.doc_heading_tokens[doc_idx]), 1
                    )
                if cfg.use_stem_overlap:
                    stem_overlap = len(
                        query_stems & (self.doc_heading_stems[doc_idx] | self.doc_citation_stems[doc_idx])
                    ) / max(len(query_stems), 1)
                if cfg.use_law_bonus and meta["law_ids"] and row.get("doc_number") in meta["law_ids"]:
                    law_bonus += 1.1
                if cfg.use_section_bonus and meta["section_numbers"] and self.doc_section[doc_idx] in meta["section_numbers"]:
                    section_bonus += 0.7
                if cfg.use_section_bonus and meta["chapter_numbers"] and self.doc_chapter[doc_idx] in meta["chapter_numbers"]:
                    section_bonus += 0.25
                if cfg.use_same_law_bonus and cfg.use_anchor_expansion and anchor_law and row.get("doc_number") == anchor_law:
                    same_law_bonus = 0.35
                if cfg.use_route_features and cfg.use_route_bonus:
                    route_bonus = self._route_bonus(row, route)
                if cfg.use_route_features and cfg.use_short_bonus:
                    if route == "statute_localization" and self.doc_text_len[doc_idx] <= 500:
                        short_bonus += 0.25
                score = (
                    1.15 * bm25_norm
                    + 0.95 * char_norm
                    + 0.5 * heading_overlap
                    + 0.65 * stem_overlap
                    + law_bonus
                    + section_bonus
                    + same_law_bonus
                    + route_bonus
                    + short_bonus
                )
            else:
                score = bm25_norm + char_norm
            reranked.append(
                RetrievedChunk(
                    row=row,
                    score=score,
                    route=route,
                    score_breakdown={
                        "bm25_norm": round(bm25_norm, 4),
                        "char_norm": round(char_norm, 4),
                        "heading_overlap": round(heading_overlap, 4),
                        "stem_overlap": round(stem_overlap, 4),
                        "law_bonus": round(law_bonus, 4),
                        "section_bonus": round(section_bonus, 4),
                        "same_law_bonus": round(same_law_bonus, 4),
                        "route_bonus": round(route_bonus, 4),
                        "short_bonus": round(short_bonus, 4),
                    },
                )
            )

        reranked.sort(key=lambda hit: hit.score, reverse=True)
        return reranked[:top_k]

    def force_section_chunk(self, doc_number: str, section_num: str) -> dict | None:
        doc_idx = self.section_chunk_lookup.get((doc_number, section_num))
        if doc_idx is None:
            return None
        return self.rows[doc_idx]

    def _bm25(self, question: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        query_terms = set(tokenize(question))
        k1 = 1.5
        b = 0.75
        for term in query_terms:
            postings = self.word_postings.get(term)
            if not postings:
                continue
            df = self.word_df[term]
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in postings:
                dl = self.doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / max(self.avgdl, 1e-9))
                scores[doc_idx] += idf * (tf * (k1 + 1.0)) / max(denom, 1e-9)
        return scores

    def _char_tfidf(self, question: str) -> dict[int, float]:
        grams = Counter(chargrams(question))
        if not grams:
            return {}
        query_weights = {}
        for gram, tf in grams.items():
            idf = math.log((self.num_docs + 1.0) / (self.char_df.get(gram, 0) + 1.0)) + 1.0
            query_weights[gram] = (1.0 + math.log(tf)) * idf
        qnorm = math.sqrt(sum(v * v for v in query_weights.values())) or 1.0
        dots: dict[int, float] = defaultdict(float)
        for gram, qweight in query_weights.items():
            for doc_idx, dweight in self.char_postings.get(gram, []):
                dots[doc_idx] += qweight * dweight
        return {doc_idx: dot / (qnorm * self.char_doc_norms[doc_idx]) for doc_idx, dot in dots.items()}

    def _candidate_docs(
        self,
        bm25_scores: dict[int, float],
        char_scores: dict[int, float],
        meta: dict,
        route: str,
        force_doc_number: str | None,
        cfg: RetrievalPreset,
    ) -> list[int]:
        combined: dict[int, float] = defaultdict(float)
        max_bm25 = max(bm25_scores.values(), default=1.0) or 1.0
        max_char = max(char_scores.values(), default=1.0) or 1.0
        for doc_idx, score in bm25_scores.items():
            combined[doc_idx] += score / max_bm25
        for doc_idx, score in char_scores.items():
            combined[doc_idx] += score / max_char

        if cfg.use_rerank:
            if force_doc_number:
                for doc_idx in self.docs_by_law.get(force_doc_number, []):
                    combined[doc_idx] += 0.8

            for law_id in meta["law_ids"]:
                for doc_idx in self.docs_by_law.get(law_id, []):
                    combined[doc_idx] += 0.8

        if not combined:
            explicit_laws = []
            if force_doc_number:
                explicit_laws.append(force_doc_number)
            explicit_laws.extend(sorted(meta["law_ids"]))
            fallback_ranked = []
            for law_id in explicit_laws:
                fallback_ranked.extend(self.docs_by_law.get(law_id, [])[:40])
            return list(dict.fromkeys(fallback_ranked))[:80]

        ranked = [doc_idx for doc_idx, _ in sorted(combined.items(), key=lambda item: item[1], reverse=True)[:40]]
        if not ranked:
            return []

        # Same-law expansion around the strongest law candidate.
        anchor_law = force_doc_number or self._anchor_law(ranked, bm25_scores, char_scores, meta)
        if cfg.use_anchor_expansion and anchor_law:
            extra = self.docs_by_law.get(anchor_law, [])[:20]
            ranked = list(dict.fromkeys(ranked + extra))

        # Temporal queries benefit from explicit voimaantulo chunks from top laws.
        if cfg.use_route_features and route == "temporal_sensitivity":
            temporal_extras = []
            for doc_idx in ranked[:10]:
                law = self.doc_law[doc_idx]
                for sibling_idx in self.docs_by_law.get(law, []):
                    row = self.rows[sibling_idx]
                    heading = (row.get("section_heading") or "").lower()
                    if row.get("chunk_kind") == "entry_into_force" or any(term in heading for term in TEMPORAL_HEADINGS):
                        temporal_extras.append(sibling_idx)
            ranked = list(dict.fromkeys(ranked + temporal_extras))
        return ranked[:80]

    def _anchor_law(
        self,
        candidate_doc_ids: list[int],
        bm25_scores: dict[int, float],
        char_scores: dict[int, float],
        meta: dict,
    ) -> str | None:
        if meta["law_ids"]:
            return next(iter(meta["law_ids"]))
        by_law = defaultdict(float)
        for doc_idx in candidate_doc_ids[:10]:
            law = self.doc_law[doc_idx]
            by_law[law] += bm25_scores.get(doc_idx, 0.0) + char_scores.get(doc_idx, 0.0)
        if not by_law:
            return None
        return max(by_law.items(), key=lambda item: item[1])[0]

    def _route_bonus(self, row: dict, route: str) -> float:
        bonus = 0.0
        heading = (row.get("section_heading") or "").lower()
        citation = (row.get("citation") or "").lower()
        kind = row.get("chunk_kind")
        text_len = len(row.get("chunk_text") or "")
        if route == "temporal_sensitivity":
            if kind == "entry_into_force":
                bonus += 1.0
            if any(term in heading for term in TEMPORAL_HEADINGS):
                bonus += 0.6
            if row.get("entry_into_force_text"):
                bonus += 0.2
        elif route == "statute_localization":
            if kind in {"subsection", "section"}:
                bonus += 0.25
            if text_len < 500:
                bonus += 0.15
        elif route == "scenario_application":
            if kind == "section":
                bonus += 0.2
            if 200 <= text_len <= 1200:
                bonus += 0.15
        elif route == "fact_definition":
            if kind == "subsection":
                bonus += 0.1
            if text_len < 700:
                bonus += 0.15
        else:  # grounded_answer
            if kind in {"section", "subsection"}:
                bonus += 0.2
        if "määritel" in heading or "soveltamisala" in heading:
            bonus += 0.05
        if "voimaantulo" in citation:
            bonus += 0.05
        return bonus
