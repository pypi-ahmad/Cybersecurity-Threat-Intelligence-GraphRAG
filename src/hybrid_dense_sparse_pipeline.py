"""Hybrid RAG pipeline: dense + sparse fusion with graph-aware expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .dense_sparse_fusion import (
    FusedHit,
    fused_hits_to_dict,
    linear_score_fusion,
    reciprocal_rank_fusion,
)
from .embeddings import OllamaEmbedder
from .graph_builder import ThreatKnowledgeGraph
from .llm import GraniteLLMJudge, OllamaGenerator
from .settings import SETTINGS
from .sparse_retriever_bm25 import BM25SparseRetriever, chunks_to_sparse_records
from .utils import unique_preserve_order


@dataclass(slots=True)
class HybridRetrievalBundle:
    """Combined dense+sparse retrieval output for one query."""

    strategy: str
    dense_hits: list[dict[str, Any]] = field(default_factory=list)
    sparse_hits: list[dict[str, Any]] = field(default_factory=list)
    fused_hits: list[FusedHit] = field(default_factory=list)
    graph_context: dict[str, Any] = field(default_factory=lambda: {"nodes": [], "edges": []})
    global_context: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bundle for JSON artifacts."""
        return {
            "strategy": self.strategy,
            "dense_hits": self.dense_hits,
            "sparse_hits": self.sparse_hits,
            "fused_hits": fused_hits_to_dict(self.fused_hits),
            "graph_context": self.graph_context,
            "global_context": self.global_context,
        }


class HybridDenseSparseRetriever:
    """Retrieve CTI evidence by fusing dense vectors and sparse BM25 signals.

    Dense retrieval captures semantic similarity.
    Sparse retrieval preserves exact indicators (for example CVE IDs, ATT&CK IDs,
    malware names, actor aliases). Fusion balances both signals before graph
    expansion.
    """

    def __init__(
        self,
        vector_store: Any,
        graph: ThreatKnowledgeGraph,
        sparse_retriever: BM25SparseRetriever | None = None,
        fusion_mode: str = "rrf",
    ) -> None:
        self.vector_store = vector_store
        self.graph = graph
        self.sparse = sparse_retriever or BM25SparseRetriever()
        self.fusion_mode = fusion_mode

        self._community_sparse = BM25SparseRetriever()
        self._community_records: list[dict[str, Any]] = []

    @staticmethod
    def chunks_to_sparse_records(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Public wrapper to keep notebook code readable."""
        return chunks_to_sparse_records(chunks)

    def index_sparse_records(self, records: list[dict[str, Any]]) -> None:
        """Build sparse index from chunk-level records."""
        self.sparse.index(records)

    def _index_community_records(self) -> None:
        summaries = self.graph.community_summaries()
        records: list[dict[str, Any]] = []
        for summary in summaries:
            community_id = summary.get("community_id")
            records.append(
                {
                    "id": f"community::{community_id}",
                    "text": summary.get("summary_text", ""),
                    "metadata": {
                        "community_id": community_id,
                        "size": summary.get("size", 0),
                        "entity_distribution": summary.get("entity_distribution", {}),
                        "relationship_distribution": summary.get("relationship_distribution", {}),
                    },
                }
            )
        self._community_records = records
        self._community_sparse.index(records)

    @staticmethod
    def _normalize_graph_node_id(value: str) -> str:
        if "::chunk::" in value:
            return value.split("::chunk::", maxsplit=1)[0]
        if "::rel" in value:
            return value.split("::rel", maxsplit=1)[0]
        return value

    @staticmethod
    def _sparse_hits_to_dict(hits: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": hit.hit_id,
                "text": hit.text,
                "score": hit.score,
                "metadata": hit.metadata,
                "matched_terms": hit.matched_terms,
            }
            for hit in hits
        ]

    def _fuse_hits(
        self,
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[FusedHit]:
        if self.fusion_mode == "linear":
            return linear_score_fusion(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)
        return reciprocal_rank_fusion(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)

    def search_local(
        self,
        query: str,
        top_k: int = SETTINGS.retrieval_k,
        graph_hops: int = SETTINGS.default_graph_hops,
        where: dict[str, Any] | None = None,
    ) -> HybridRetrievalBundle:
        """Run dense+sparse retrieval and expand graph context around fused seeds."""
        with OllamaEmbedder() as embedder:
            query_embedding = embedder.embed_query(query)

        dense_hits = self.vector_store.query(
            query_embedding=query_embedding,
            n_results=max(top_k, 1) * 2,
            where=where,
        )

        sparse_hits_raw = self.sparse.search(query=query, top_k=max(top_k, 1) * 2, where=where)
        sparse_hits = self._sparse_hits_to_dict(sparse_hits_raw)

        fused_hits = self._fuse_hits(dense_hits=dense_hits, sparse_hits=sparse_hits, top_k=top_k)

        seed_ids = unique_preserve_order(
            [
                self._normalize_graph_node_id(
                    str(hit.metadata.get("stix_id", hit.hit_id))
                )
                for hit in fused_hits
                if hit.metadata.get("stix_id") or hit.hit_id
            ]
        )
        graph_context = self.graph.local_subgraph(
            seed_ids=seed_ids[: max(1, top_k // 2)],
            depth=graph_hops,
        )

        return HybridRetrievalBundle(
            strategy="local",
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            fused_hits=fused_hits,
            graph_context=graph_context,
            global_context=[],
        )

    def search_global(self, query: str, top_communities: int = 3) -> HybridRetrievalBundle:
        """Sparse retrieval over community summaries for global threat patterns."""
        if not self._community_records:
            self._index_community_records()

        community_hits = self._community_sparse.search(query=query, top_k=top_communities)
        global_context = []
        for hit in community_hits:
            payload = dict(hit.metadata)
            payload["summary_text"] = hit.text
            payload["score"] = float(hit.score)
            global_context.append(payload)

        return HybridRetrievalBundle(
            strategy="global",
            dense_hits=[],
            sparse_hits=self._sparse_hits_to_dict(community_hits),
            fused_hits=[],
            graph_context={"nodes": [], "edges": []},
            global_context=global_context,
        )

    def search_hybrid(
        self,
        query: str,
        top_k: int = SETTINGS.retrieval_k,
        graph_hops: int = SETTINGS.default_graph_hops,
        top_communities: int = 2,
        where: dict[str, Any] | None = None,
    ) -> HybridRetrievalBundle:
        """Blend local dense+sparse retrieval with global community signals."""
        local = self.search_local(query=query, top_k=top_k, graph_hops=graph_hops, where=where)
        global_part = self.search_global(query=query, top_communities=top_communities)
        return HybridRetrievalBundle(
            strategy="hybrid",
            dense_hits=local.dense_hits,
            sparse_hits=local.sparse_hits,
            fused_hits=local.fused_hits,
            graph_context=local.graph_context,
            global_context=global_part.global_context,
        )

    def build_context_text(
        self,
        bundle: HybridRetrievalBundle,
        max_items: int = SETTINGS.max_context_items,
    ) -> str:
        """Render retrieval bundle into grounded context for generation."""
        lines: list[str] = []

        if bundle.fused_hits:
            lines.append("## Hybrid Retrieval Evidence (Dense + Sparse Fusion)")
            for index, hit in enumerate(bundle.fused_hits[:max_items], start=1):
                title = hit.metadata.get("name", hit.hit_id)
                stix_id = hit.metadata.get("stix_id", "")
                lines.append(
                    f"[{index}] {title} ({stix_id}) "
                    f"fused={hit.fused_score:.4f} dense={hit.dense_score:.4f} sparse={hit.sparse_score:.4f}"
                )
                lines.append(hit.text)
                lines.append("")

        if bundle.graph_context.get("nodes"):
            lines.append("## Local Threat Graph Expansion")
            for node in bundle.graph_context.get("nodes", [])[:max_items]:
                lines.append(
                    f"- {node.get('name', node.get('id', ''))} "
                    f"[{node.get('entity_type', 'Other')}] ({node.get('id', '')})"
                )
            lines.append("Relationships:")
            for edge in bundle.graph_context.get("edges", [])[:max_items]:
                lines.append(
                    f"- {edge.get('source', '')} --[{edge.get('relationship', '')}]--> {edge.get('target', '')}"
                )
            lines.append("")

        if bundle.global_context:
            lines.append("## Global Community Signals")
            for item in bundle.global_context[:max_items]:
                lines.append(
                    f"- Community {item.get('community_id')} "
                    f"(size={item.get('size', 0)}, score={item.get('score', 0.0):.4f})"
                )
                lines.append(item.get("summary_text", ""))
                lines.append("")

        return "\n".join(lines).strip()


class HybridDenseSparseGraphRAGRunner:
    """End-to-end answer runner for hybrid dense+sparse GraphRAG."""

    def __init__(
        self,
        retriever: HybridDenseSparseRetriever,
        strategy: str = "hybrid",
    ) -> None:
        self.retriever = retriever
        self.strategy = strategy
        self.generator = OllamaGenerator()
        self.judge = GraniteLLMJudge()

    @classmethod
    def from_chunks(
        cls,
        vector_store: Any,
        graph: ThreatKnowledgeGraph,
        chunks: list[dict[str, Any]],
        strategy: str = "hybrid",
        fusion_mode: str = "rrf",
    ) -> "HybridDenseSparseGraphRAGRunner":
        """Factory that builds sparse index from chunk records."""
        retriever = HybridDenseSparseRetriever(
            vector_store=vector_store,
            graph=graph,
            fusion_mode=fusion_mode,
        )
        retriever.index_sparse_records(retriever.chunks_to_sparse_records(chunks))
        return cls(retriever=retriever, strategy=strategy)

    def close(self) -> None:
        self.generator.close()
        self.judge.close()

    def _retrieve(self, query: str) -> HybridRetrievalBundle:
        if self.strategy == "local":
            return self.retriever.search_local(query=query)
        if self.strategy == "global":
            return self.retriever.search_global(query=query)
        return self.retriever.search_hybrid(query=query)

    def answer(self, query: str) -> dict[str, Any]:
        """Answer a query using hybrid retrieval, generation, and judge scoring."""
        bundle = self._retrieve(query=query)
        context_text = self.retriever.build_context_text(bundle)

        prompt = f"""
You are a cybersecurity threat intelligence analyst.
Use only the supplied evidence from dense+sparse retrieval and graph context.
If evidence is missing, say what is missing.
When possible, map findings to ATT&CK IDs and CVE identifiers.

Evidence:
{context_text}

Question:
{query}
""".strip()

        answer = self.generator.generate(prompt=prompt, temperature=0.0)
        judge_scores = self.judge.score(question=query, answer=answer, context=context_text)

        retrieved_ids = [
            str(hit.metadata.get("stix_id", hit.hit_id))
            for hit in bundle.fused_hits
        ]
        if not retrieved_ids:
            retrieved_ids = [str(hit.get("id", "")) for hit in bundle.dense_hits]

        return {
            "answer": answer,
            "strategy": bundle.strategy,
            "retrieved_ids": retrieved_ids,
            "context_text": context_text,
            "retrieval": bundle.to_dict(),
            "judge_scores": {
                "groundedness": judge_scores.groundedness,
                "relevance": judge_scores.relevance,
                "completeness": judge_scores.completeness,
                "hallucination_risk": judge_scores.hallucination_risk,
                "overall_quality": judge_scores.overall_quality,
                "rationale": judge_scores.rationale,
            },
        }
