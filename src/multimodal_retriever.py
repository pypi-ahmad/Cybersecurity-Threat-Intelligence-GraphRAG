"""Multimodal asset retrieval over generated cybersecurity visual/table artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dense_sparse_fusion import linear_score_fusion, reciprocal_rank_fusion
from .embeddings import OllamaEmbedder
from .sparse_retriever_bm25 import BM25SparseRetriever


@dataclass(slots=True)
class MultimodalHit:
    """One retrieved multimodal asset."""

    asset_id: str
    text: str
    modality: str
    title: str
    file_path: str
    fused_score: float
    dense_score: float
    sparse_score: float
    metadata: dict[str, Any]


class MultimodalAssetRetriever:
    """Dense+sparse retriever specialized for multimodal asset metadata."""

    def __init__(self, fusion_mode: str = "rrf") -> None:
        self.fusion_mode = fusion_mode
        self._records: list[dict[str, Any]] = []
        self._dense_matrix: np.ndarray | None = None
        self._sparse = BM25SparseRetriever()

    def is_indexed(self) -> bool:
        """Return whether the multimodal index is ready."""
        return bool(self._records) and self._dense_matrix is not None

    def index(self, records: list[dict[str, Any]]) -> None:
        """Index multimodal records with dense and sparse representations."""
        self._records = list(records)
        self._sparse.index(self._records)

        if not records:
            self._dense_matrix = None
            return

        texts = [str(record.get("text", "")) for record in records]
        with OllamaEmbedder() as embedder:
            dense_vectors = embedder.embed_documents(texts)
        self._dense_matrix = np.array(dense_vectors, dtype=np.float32)

    def _dense_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self._dense_matrix is None or not self._records:
            return []

        with OllamaEmbedder() as embedder:
            query_vector = np.array(embedder.embed_query(query), dtype=np.float32)

        matrix_norms = np.linalg.norm(self._dense_matrix, axis=1)
        query_norm = float(np.linalg.norm(query_vector))
        denominator = np.maximum(matrix_norms * query_norm, 1e-10)
        scores = np.dot(self._dense_matrix, query_vector) / denominator

        ranked_indices = np.argsort(scores)[::-1][:top_k]
        hits: list[dict[str, Any]] = []
        for index in ranked_indices:
            record = self._records[int(index)]
            hits.append(
                {
                    "id": record.get("id", ""),
                    "text": record.get("text", ""),
                    "score": float(scores[int(index)]),
                    "metadata": record.get("metadata", {}),
                }
            )
        return hits

    def _sparse_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        sparse_hits = self._sparse.search(query=query, top_k=top_k)
        return [
            {
                "id": hit.hit_id,
                "text": hit.text,
                "score": hit.score,
                "metadata": hit.metadata,
                "matched_terms": hit.matched_terms,
            }
            for hit in sparse_hits
        ]

    def _fuse(
        self,
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[MultimodalHit]:
        if self.fusion_mode == "linear":
            fused = linear_score_fusion(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)
        else:
            fused = reciprocal_rank_fusion(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)

        multimodal_hits: list[MultimodalHit] = []
        for hit in fused:
            metadata = dict(hit.metadata)
            multimodal_hits.append(
                MultimodalHit(
                    asset_id=hit.hit_id,
                    text=hit.text,
                    modality=str(metadata.get("modality", "unknown")),
                    title=str(metadata.get("title", hit.hit_id)),
                    file_path=str(metadata.get("file_path", "")),
                    fused_score=float(hit.fused_score),
                    dense_score=float(hit.dense_score),
                    sparse_score=float(hit.sparse_score),
                    metadata=metadata,
                )
            )
        return multimodal_hits

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_multiplier: int = 2,
    ) -> list[MultimodalHit]:
        """Retrieve multimodal assets relevant to the query."""
        candidate_k = max(1, top_k) * max(1, dense_multiplier)
        dense_hits = self._dense_search(query=query, top_k=candidate_k)
        sparse_hits = self._sparse_search(query=query, top_k=candidate_k)
        return self._fuse(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)


def multimodal_hits_to_dict(hits: list[MultimodalHit]) -> list[dict[str, Any]]:
    """Serialize multimodal hits for JSON outputs."""
    return [
        {
            "asset_id": hit.asset_id,
            "title": hit.title,
            "modality": hit.modality,
            "file_path": hit.file_path,
            "text": hit.text,
            "fused_score": hit.fused_score,
            "dense_score": hit.dense_score,
            "sparse_score": hit.sparse_score,
            "metadata": hit.metadata,
        }
        for hit in hits
    ]
