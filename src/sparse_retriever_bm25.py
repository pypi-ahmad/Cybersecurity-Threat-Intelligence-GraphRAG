"""Sparse lexical retriever (BM25) for cybersecurity threat-intelligence text."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_.:-]+")


@dataclass(slots=True)
class SparseHit:
    """One sparse retrieval hit from BM25 lexical matching."""

    hit_id: str
    text: str
    score: float
    metadata: dict[str, Any]
    matched_terms: list[str]


class BM25SparseRetriever:
    """A lightweight BM25 retriever over CTI chunks and descriptors.

    This implementation is dependency-free and designed for threat-intel text where
    lexical indicators (for example CVE IDs, ATT&CK IDs, actor names) are critical.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

        self._records: list[dict[str, Any]] = []
        self._tokens_by_doc: list[list[str]] = []
        self._tf_by_doc: list[Counter[str]] = []
        self._doc_freq: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._avg_doc_len: float = 0.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Tokenize free text into lowercase lexical tokens."""
        return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]

    def index(self, records: list[dict[str, Any]]) -> None:
        """Index retrievable records.

        Expected per record:
            id, text, metadata (optional)
        """
        self._records = records
        self._tokens_by_doc = []
        self._tf_by_doc = []
        self._doc_freq = Counter()
        self._idf = {}

        total_length = 0
        for record in records:
            tokens = self.tokenize(str(record.get("text", "")))
            tf = Counter(tokens)
            self._tokens_by_doc.append(tokens)
            self._tf_by_doc.append(tf)
            total_length += len(tokens)

            for token in tf:
                self._doc_freq[token] += 1

        num_docs = max(1, len(records))
        self._avg_doc_len = total_length / num_docs

        # Robertson/Sparck Jones IDF with +1 smoothing in the log argument.
        for token, df in self._doc_freq.items():
            numerator = num_docs - df + 0.5
            denominator = df + 0.5
            self._idf[token] = math.log(1.0 + (numerator / denominator))

    def is_indexed(self) -> bool:
        """Return whether the sparse index has at least one document."""
        return len(self._records) > 0

    def _record_matches_where(self, record: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True

        metadata = record.get("metadata", {})
        for key, expected in where.items():
            if metadata.get(key) != expected:
                return False
        return True

    def search(self, query: str, top_k: int = 10, where: dict[str, Any] | None = None) -> list[SparseHit]:
        """Search the sparse index with BM25 lexical scoring."""
        if not self._records:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        scored: list[tuple[int, float, list[str]]] = []

        for doc_idx, (record, tf_doc, tokens_doc) in enumerate(
            zip(self._records, self._tf_by_doc, self._tokens_by_doc, strict=True)
        ):
            if not self._record_matches_where(record, where):
                continue

            doc_len = max(1, len(tokens_doc))
            score = 0.0
            matched_terms: list[str] = []

            for token in query_token_set:
                term_freq = tf_doc.get(token, 0)
                if term_freq == 0:
                    continue

                matched_terms.append(token)
                idf = self._idf.get(token, 0.0)
                numerator = term_freq * (self.k1 + 1.0)
                denominator = term_freq + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1e-9, self._avg_doc_len)))
                score += idf * (numerator / max(1e-9, denominator))

            if score > 0.0:
                scored.append((doc_idx, score, sorted(matched_terms)))

        scored.sort(key=lambda item: item[1], reverse=True)
        hits: list[SparseHit] = []

        for doc_idx, score, matched_terms in scored[:top_k]:
            record = self._records[doc_idx]
            hits.append(
                SparseHit(
                    hit_id=str(record.get("id", "")),
                    text=str(record.get("text", "")),
                    score=float(score),
                    metadata=dict(record.get("metadata", {})),
                    matched_terms=matched_terms,
                )
            )

        return hits

    def term_statistics(self, top_n: int = 30) -> dict[str, Any]:
        """Return sparse-index diagnostics for notebook inspection."""
        return {
            "document_count": len(self._records),
            "average_document_length": self._avg_doc_len,
            "vocabulary_size": len(self._doc_freq),
            "top_terms_by_df": self._doc_freq.most_common(top_n),
        }


def chunks_to_sparse_records(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert chunk payloads into sparse-index records."""
    records: list[dict[str, Any]] = []
    for chunk in chunks:
        records.append(
            {
                "id": chunk.get("id", ""),
                "text": chunk.get("text", ""),
                "metadata": {
                    "stix_id": chunk.get("metadata", {}).get("stix_id", chunk.get("source_stix_id", "")),
                    "entity_type": chunk.get("entity_type", ""),
                    "stix_type": chunk.get("type", ""),
                    "name": chunk.get("name", ""),
                    "source_domain": chunk.get("metadata", {}).get("source_domain", ""),
                },
            }
        )
    return records


def build_cybersecurity_lexicon(records: list[dict[str, Any]], min_df: int = 3) -> dict[str, int]:
    """Extract a lexical indicator inventory from indexed records.

    This is useful for tutorial diagnostics and feature analysis.
    """
    df_counter: defaultdict[str, int] = defaultdict(int)
    for record in records:
        unique_tokens = set(BM25SparseRetriever.tokenize(str(record.get("text", ""))))
        for token in unique_tokens:
            df_counter[token] += 1

    return {
        token: df
        for token, df in sorted(df_counter.items(), key=lambda item: item[1], reverse=True)
        if df >= min_df
    }
