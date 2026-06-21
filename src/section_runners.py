"""Section-specific runners for Chroma, Pinecone, and Agentic GraphRAG."""

from __future__ import annotations

import logging
from typing import Any

from .agentic_rag import ThreatIntelAssistant
from .chroma_retriever import ChromaRetriever
from .graph_builder import ThreatKnowledgeGraph
from .llm import GraniteLLMJudge, OllamaGenerator
from .pinecone_retriever import PineconeRetriever
from .retrieval import GraphRAGRetriever, retrieval_bundle_to_dict

logger = logging.getLogger(__name__)


class GraphRAGSectionRunner:
    """Non-agentic GraphRAG runner used in Section 1 and Section 2."""

    def __init__(self, vector_store: Any, graph: ThreatKnowledgeGraph, strategy: str = "hybrid") -> None:
        self.vector_store = vector_store
        self.graph = graph
        self.strategy = strategy

        self.retriever = GraphRAGRetriever(vector_store=vector_store, graph=graph)
        self.generator = OllamaGenerator()
        self.judge = GraniteLLMJudge()

    def close(self) -> None:
        self.generator.close()
        self.judge.close()

    def answer(self, query: str) -> dict[str, Any]:
        """Answer a query with graph-aware retrieval and judged generation."""
        if self.strategy == "local":
            bundle = self.retriever.search_local(query=query)
        elif self.strategy == "global":
            bundle = self.retriever.search_global(query=query)
        else:
            bundle = self.retriever.search_hybrid(query=query)

        context_text = self.retriever.build_context_text(bundle)
        prompt = f"""
You are a cybersecurity threat intelligence analyst.
Use only the provided context to answer the question.
If evidence is insufficient, say exactly what is missing.

Context:
{context_text}

Question:
{query}
""".strip()

        answer = self.generator.generate(prompt)
        judge_scores = self.judge.score(question=query, answer=answer, context=context_text)

        retrieved_ids = [
            hit.metadata.get("stix_id", hit.hit_id)
            for hit in bundle.vector_hits
        ]

        return {
            "answer": answer,
            "strategy": self.strategy,
            "retrieved_ids": retrieved_ids,
            "context_text": context_text,
            "retrieval": retrieval_bundle_to_dict(bundle),
            "judge_scores": {
                "groundedness": judge_scores.groundedness,
                "relevance": judge_scores.relevance,
                "completeness": judge_scores.completeness,
                "hallucination_risk": judge_scores.hallucination_risk,
                "overall_quality": judge_scores.overall_quality,
                "rationale": judge_scores.rationale,
            },
        }


class ChromaGraphRAGRunner(GraphRAGSectionRunner):
    """Section 1 runner: ChromaDB + GraphRAG."""

    def __init__(self, graph: ThreatKnowledgeGraph, strategy: str = "hybrid") -> None:
        super().__init__(vector_store=ChromaRetriever(), graph=graph, strategy=strategy)


class PineconeGraphRAGRunner(GraphRAGSectionRunner):
    """Section 2 runner: Pinecone + GraphRAG."""

    def __init__(self, graph: ThreatKnowledgeGraph, strategy: str = "hybrid") -> None:
        super().__init__(vector_store=PineconeRetriever(dimension=None), graph=graph, strategy=strategy)


class AgenticGraphRAGRunner:
    """Section 3 runner: LangGraph agentic GraphRAG with retry logic."""

    def __init__(self, graph: ThreatKnowledgeGraph, vector_backend: str = "chroma") -> None:
        self.assistant = ThreatIntelAssistant(graph=graph, vector_backend=vector_backend)

    def close(self) -> None:
        self.assistant.close()

    def answer(self, query: str) -> dict[str, Any]:
        response = self.assistant.answer(query)
        retrieved_ids = [hit.metadata.get("stix_id", hit.hit_id) for hit in response.retrieval.vector_hits]
        return {
            "answer": response.answer,
            "strategy": response.strategy,
            "intent": response.intent,
            "retrieved_ids": retrieved_ids,
            "context_text": self.assistant.graphrag.build_context_text(response.retrieval),
            "trace": response.trace,
            "retrieval_quality": response.retrieval_quality,
            "judge_scores": {
                "groundedness": response.judge_scores.groundedness if response.judge_scores else 0.0,
                "relevance": response.judge_scores.relevance if response.judge_scores else 0.0,
                "completeness": response.judge_scores.completeness if response.judge_scores else 0.0,
                "hallucination_risk": response.judge_scores.hallucination_risk if response.judge_scores else 1.0,
                "overall_quality": response.judge_scores.overall_quality if response.judge_scores else 0.0,
                "rationale": response.judge_scores.rationale if response.judge_scores else "",
            },
            "attempts": response.attempts,
            "retrieval": {
                "strategy": response.retrieval.strategy,
                "vector_hits": [
                    {
                        "hit_id": hit.hit_id,
                        "score": hit.score,
                        "metadata": hit.metadata,
                    }
                    for hit in response.retrieval.vector_hits
                ],
                "graph_context": {
                    "nodes": response.retrieval.graph_context.nodes,
                    "edges": response.retrieval.graph_context.edges,
                },
                "global_context": response.retrieval.global_context,
            },
        }
