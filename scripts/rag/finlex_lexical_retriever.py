#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


TOKEN_RE = re.compile(r"\d+/\d+|\d+|[a-zA-ZåäöÅÄÖ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text or "")]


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


@dataclass
class RetrievedChunk:
    row: dict
    score: float


class FinlexLexicalRetriever:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.doc_tokens: list[list[str]] = []
        self.doc_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_freq: dict[str, int] = {}

        term_doc_counts: dict[str, int] = defaultdict(int)
        for doc_idx, row in enumerate(rows):
            tokens = tokenize(build_index_text(row))
            self.doc_tokens.append(tokens)
            self.doc_lengths.append(len(tokens))
            freqs = Counter(tokens)
            for term, tf in freqs.items():
                self.postings[term].append((doc_idx, tf))
                term_doc_counts[term] += 1
        self.doc_freq = dict(term_doc_counts)
        self.num_docs = len(rows)
        self.avgdl = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )

    @classmethod
    def from_jsonl(cls, path: Path) -> "FinlexLexicalRetriever":
        with path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        return cls(rows)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        k1 = 1.5
        b = 0.75
        unique_terms = set(query_terms)

        for term in unique_terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            df = self.doc_freq[term]
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in postings:
                dl = self.doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / max(self.avgdl, 1e-9))
                score = idf * (tf * (k1 + 1.0)) / max(denom, 1e-9)
                scores[doc_idx] += score

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [RetrievedChunk(self.rows[doc_idx], score) for doc_idx, score in ranked]
