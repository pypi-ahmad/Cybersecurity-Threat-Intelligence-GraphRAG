"""Dense + sparse rank-fusion helpers for Hybrid RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class FusedHit:
    """A merged retrieval hit with source-aware scoring metadata."""

    hit_id: str
    text: str
    fused_score: float
    dense_score: float
    sparse_score: float
    sources: list[str]
    metadata: dict[str, Any]


def reciprocal_rank_fusion(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    top_k: int = 10,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[FusedHit]:
    """Combine dense and sparse rankings using weighted RRF.

    Args:
        dense_hits: Ranked dense retrieval hits (highest score first).
        sparse_hits: Ranked sparse retrieval hits (highest score first).
        top_k: Number of fused hits to return.
        rrf_k: RRF stabilization constant.
        dense_weight: Dense ranking contribution weight.
        sparse_weight: Sparse ranking contribution weight.
    """
    by_id: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        hit_id = str(hit.get("id", ""))
        if not hit_id:
            continue
        by_id.setdefault(
            hit_id,
            {
                "id": hit_id,
                "text": hit.get("text", ""),
                "metadata": hit.get("metadata", {}),
                "dense_score": 0.0,
                "sparse_score": 0.0,
                "fused_score": 0.0,
                "sources": set(),
            },
        )
        by_id[hit_id]["dense_score"] = float(hit.get("score", 0.0))
        by_id[hit_id]["fused_score"] += dense_weight * (1.0 / (rrf_k + rank))
        by_id[hit_id]["sources"].add("dense")

    for rank, hit in enumerate(sparse_hits, start=1):
        hit_id = str(hit.get("id", ""))
        if not hit_id:
            continue
        by_id.setdefault(
            hit_id,
            {
                "id": hit_id,
                "text": hit.get("text", ""),
                "metadata": hit.get("metadata", {}),
                "dense_score": 0.0,
                "sparse_score": 0.0,
                "fused_score": 0.0,
                "sources": set(),
            },
        )
        by_id[hit_id]["sparse_score"] = float(hit.get("score", 0.0))
        by_id[hit_id]["fused_score"] += sparse_weight * (1.0 / (rrf_k + rank))
        by_id[hit_id]["sources"].add("sparse")

    ranked = sorted(by_id.values(), key=lambda item: item["fused_score"], reverse=True)

    fused_hits: list[FusedHit] = []
    for item in ranked[:top_k]:
        fused_hits.append(
            FusedHit(
                hit_id=item["id"],
                text=str(item.get("text", "")),
                fused_score=float(item.get("fused_score", 0.0)),
                dense_score=float(item.get("dense_score", 0.0)),
                sparse_score=float(item.get("sparse_score", 0.0)),
                sources=sorted(item.get("sources", set())),
                metadata=dict(item.get("metadata", {})),
            )
        )

    return fused_hits


def linear_score_fusion(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    top_k: int = 10,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
) -> list[FusedHit]:
    """Combine dense and sparse scores after min-max normalization."""

    def _norm(values: list[float]) -> list[float]:
        if not values:
            return []
        lo = min(values)
        hi = max(values)
        if hi - lo < 1e-12:
            return [1.0 for _ in values]
        return [(value - lo) / (hi - lo) for value in values]

    dense_scores = [float(hit.get("score", 0.0)) for hit in dense_hits]
    sparse_scores = [float(hit.get("score", 0.0)) for hit in sparse_hits]
    dense_norm = _norm(dense_scores)
    sparse_norm = _norm(sparse_scores)

    by_id: dict[str, dict[str, Any]] = {}

    for hit, score in zip(dense_hits, dense_norm, strict=False):
        hit_id = str(hit.get("id", ""))
        if not hit_id:
            continue
        by_id.setdefault(
            hit_id,
            {
                "id": hit_id,
                "text": hit.get("text", ""),
                "metadata": hit.get("metadata", {}),
                "dense_score": 0.0,
                "sparse_score": 0.0,
                "fused_score": 0.0,
                "sources": set(),
            },
        )
        by_id[hit_id]["dense_score"] = float(hit.get("score", 0.0))
        by_id[hit_id]["fused_score"] += dense_weight * score
        by_id[hit_id]["sources"].add("dense")

    for hit, score in zip(sparse_hits, sparse_norm, strict=False):
        hit_id = str(hit.get("id", ""))
        if not hit_id:
            continue
        by_id.setdefault(
            hit_id,
            {
                "id": hit_id,
                "text": hit.get("text", ""),
                "metadata": hit.get("metadata", {}),
                "dense_score": 0.0,
                "sparse_score": 0.0,
                "fused_score": 0.0,
                "sources": set(),
            },
        )
        by_id[hit_id]["sparse_score"] = float(hit.get("score", 0.0))
        by_id[hit_id]["fused_score"] += sparse_weight * score
        by_id[hit_id]["sources"].add("sparse")

    ranked = sorted(by_id.values(), key=lambda item: item["fused_score"], reverse=True)

    return [
        FusedHit(
            hit_id=item["id"],
            text=str(item.get("text", "")),
            fused_score=float(item.get("fused_score", 0.0)),
            dense_score=float(item.get("dense_score", 0.0)),
            sparse_score=float(item.get("sparse_score", 0.0)),
            sources=sorted(item.get("sources", set())),
            metadata=dict(item.get("metadata", {})),
        )
        for item in ranked[:top_k]
    ]


def fused_hits_to_dict(hits: list[FusedHit]) -> list[dict[str, Any]]:
    """Serialize fused hits for JSON artifacts and evaluator rows."""
    return [
        {
            "id": hit.hit_id,
            "text": hit.text,
            "fused_score": hit.fused_score,
            "dense_score": hit.dense_score,
            "sparse_score": hit.sparse_score,
            "sources": hit.sources,
            "metadata": hit.metadata,
        }
        for hit in hits
    ]
