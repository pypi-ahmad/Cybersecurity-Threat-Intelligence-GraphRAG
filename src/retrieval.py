"""GraphRAG retrieval primitives: local and global graph-aware search."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any, Protocol

import numpy as np

from .embeddings import OllamaEmbedder
from .graph_builder import ThreatKnowledgeGraph
from .schemas import GraphContext, RetrievalBundle, RetrievalHit
from .settings import SETTINGS
from .utils import unique_preserve_order

logger = logging.getLogger(__name__)


class VectorStoreProtocol(Protocol):
    """Minimal vector store interface required by GraphRAGRetriever."""

    def query(
        self,
        query_embedding: list[float] | None = None,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        ...


class GraphRAGRetriever:
    """Graph-aware retriever supporting local and global search modes."""

    def __init__(self, vector_store: VectorStoreProtocol, graph: ThreatKnowledgeGraph) -> None:
        self.vector_store = vector_store
        self.graph = graph
        self._community_cache: list[dict[str, Any]] = []
        self._community_embeddings: np.ndarray | None = None

    def refresh_global_cache(self) -> None:
        """Build and embed deterministic global community summaries."""
        summaries = self.graph.community_summaries()
        if not summaries:
            self._community_cache = []
            self._community_embeddings = None
            return

        with OllamaEmbedder() as embedder:
            vectors = embedder.embed_documents([summary["summary_text"] for summary in summaries])
        self._community_cache = summaries
        self._community_embeddings = np.array(vectors, dtype=np.float32)

    def search_local(
        self,
        query: str,
        top_k: int = SETTINGS.retrieval_k,
        graph_hops: int = SETTINGS.default_graph_hops,
        where: dict[str, Any] | None = None,
    ) -> RetrievalBundle:
        """Run local GraphRAG retrieval: vector seeds + neighborhood expansion."""
        with OllamaEmbedder() as embedder:
            query_embedding = embedder.embed_query(query)

        raw_hits = self.vector_store.query(
            query_embedding=query_embedding,
            n_results=top_k,
            where=where,
        )
        vector_hits = [
            RetrievalHit(
                hit_id=hit.get("id", ""),
                text=hit.get("text", ""),
                score=float(hit.get("score", 0.0)),
                source="vector",
                metadata=hit.get("metadata", {}),
            )
            for hit in raw_hits
        ]

        seed_ids = unique_preserve_order(
            [
                self._to_graph_node_id(hit.metadata.get("stix_id", hit.hit_id))
                for hit in vector_hits
                if hit.metadata.get("stix_id") or hit.hit_id
            ]
        )

        graph_context_dict = self.graph.local_subgraph(seed_ids=seed_ids[: max(1, top_k // 2)], depth=graph_hops)
        graph_context = GraphContext(
            nodes=graph_context_dict.get("nodes", []),
            edges=graph_context_dict.get("edges", []),
        )

        return RetrievalBundle(
            strategy="local",
            vector_hits=vector_hits,
            graph_context=graph_context,
            global_context=[],
        )

    def search_global(
        self,
        query: str,
        top_communities: int = 3,
    ) -> RetrievalBundle:
        """Run global search across community summaries."""
        if self._community_embeddings is None or not self._community_cache:
            self.refresh_global_cache()

        if self._community_embeddings is None or not self._community_cache:
            return RetrievalBundle(strategy="global", vector_hits=[], graph_context=GraphContext(), global_context=[])

        with OllamaEmbedder() as embedder:
            query_embedding = np.array(embedder.embed_query(query), dtype=np.float32)

        scores = self._cosine_similarity(self._community_embeddings, query_embedding)
        ranked_indices = np.argsort(scores)[::-1][:top_communities]

        global_context = []
        for index in ranked_indices:
            community = dict(self._community_cache[int(index)])
            community["score"] = float(scores[int(index)])
            global_context.append(community)

        return RetrievalBundle(
            strategy="global",
            vector_hits=[],
            graph_context=GraphContext(nodes=[], edges=[]),
            global_context=global_context,
        )

    def search_hybrid(
        self,
        query: str,
        top_k: int = SETTINGS.retrieval_k,
        graph_hops: int = SETTINGS.default_graph_hops,
        top_communities: int = 2,
        where: dict[str, Any] | None = None,
    ) -> RetrievalBundle:
        """Combine local and global retrieval into a unified bundle."""
        local_bundle = self.search_local(query=query, top_k=top_k, graph_hops=graph_hops, where=where)
        global_bundle = self.search_global(query=query, top_communities=top_communities)

        return RetrievalBundle(
            strategy="hybrid",
            vector_hits=local_bundle.vector_hits,
            graph_context=local_bundle.graph_context,
            global_context=global_bundle.global_context,
        )

    def build_context_text(self, bundle: RetrievalBundle, max_items: int = SETTINGS.max_context_items) -> str:
        """Build a grounded context string for answer generation."""
        lines: list[str] = []

        if bundle.vector_hits:
            lines.append("## Vector Retrieval Evidence")
            for index, hit in enumerate(bundle.vector_hits[:max_items], start=1):
                title = hit.metadata.get("name", hit.hit_id)
                stix_id = hit.metadata.get("stix_id", "")
                lines.append(f"[{index}] {title} ({stix_id})")
                lines.append(hit.text)
                lines.append("")

        if bundle.graph_context.nodes:
            lines.append("## Local Graph Neighborhood")
            for node in bundle.graph_context.nodes[:max_items]:
                lines.append(
                    f"- {node.get('name', node.get('id', ''))} "
                    f"[{node.get('entity_type', 'Other')}] ({node.get('id', '')})"
                )
            lines.append("Relationships:")
            for edge in bundle.graph_context.edges[:max_items]:
                lines.append(
                    f"- {edge.get('source', '')} --[{edge.get('relationship', '')}]--> {edge.get('target', '')}"
                )
            lines.append("")

        if bundle.global_context:
            lines.append("## Global Community Signals")
            for item in bundle.global_context[:max_items]:
                lines.append(f"- Community {item.get('community_id')} (score={item.get('score', 0):.3f})")
                lines.append(item.get("summary_text", ""))
                lines.append("")

        return "\n".join(lines).strip()

    @staticmethod
    def _to_graph_node_id(stix_id: str) -> str:
        """Normalize chunk IDs into source STIX node IDs when possible."""
        if "::chunk::" in stix_id:
            return stix_id.split("::chunk::", maxsplit=1)[0]
        if "::rel" in stix_id:
            return stix_id.split("::rel", maxsplit=1)[0]
        return stix_id

    @staticmethod
    def _cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
        matrix_norm = np.linalg.norm(matrix, axis=1)
        vector_norm = np.linalg.norm(vector)
        denominator = np.maximum(matrix_norm * vector_norm, 1e-10)
        return np.dot(matrix, vector) / denominator


def retrieval_bundle_to_dict(bundle: RetrievalBundle) -> dict[str, Any]:
    """Serialize RetrievalBundle dataclass into JSON-ready dict."""
    return {
        "strategy": bundle.strategy,
        "vector_hits": [asdict(hit) for hit in bundle.vector_hits],
        "graph_context": asdict(bundle.graph_context),
        "global_context": bundle.global_context,
    }
