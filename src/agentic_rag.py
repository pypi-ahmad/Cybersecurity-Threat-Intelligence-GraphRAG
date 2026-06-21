"""Agentic GraphRAG assistant with LangGraph orchestration."""

from __future__ import annotations

import logging
from dataclasses import asdict
from enum import Enum
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .chroma_retriever import ChromaRetriever
from .graph_builder import ThreatKnowledgeGraph
from .llm import GraniteLLMJudge, OllamaGenerator
from .pinecone_retriever import PineconeRetriever
from .retrieval import GraphRAGRetriever, retrieval_bundle_to_dict
from .schemas import AssistantResponse, GraphContext, JudgeScores, RetrievalBundle, RetrievalHit
from .settings import SETTINGS

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    """Intent categories for cybersecurity user questions."""

    MITRE_MAPPING = "mitre_mapping"
    THREAT_ACTOR_RELATIONSHIP = "threat_actor_relationship"
    CAMPAIGN_ANALYSIS = "campaign_analysis"
    CVE_LINKAGE = "cve_linkage"
    VULNERABILITY = "vulnerability"
    GENERAL = "general"


INTENT_KEYWORDS: dict[QueryIntent, list[str]] = {
    QueryIntent.MITRE_MAPPING: [
        "mitre",
        "att&ck",
        "technique",
        "tactic",
        "kill chain",
        "attack pattern",
    ],
    QueryIntent.THREAT_ACTOR_RELATIONSHIP: [
        "threat actor",
        "apt",
        "intrusion set",
        "relationship",
        "uses",
        "group",
    ],
    QueryIntent.CAMPAIGN_ANALYSIS: ["campaign", "operation", "targeted", "targeting"],
    QueryIntent.CVE_LINKAGE: ["cve", "vulnerability", "exploit", "patched", "n-day"],
    QueryIntent.VULNERABILITY: ["vulnerability", "weakness", "mitigation", "remediation"],
}


class RAGState(TypedDict):
    """State payload for the LangGraph workflow."""

    query: str
    intent: str
    strategy: str
    attempt: int
    max_attempts: int
    trace: list[str]
    retrieval: dict[str, Any]
    retrieval_quality: float
    graph_context: dict[str, Any]
    context_text: str
    answer: str
    judge: dict[str, Any]
    final_reason: str


class ThreatIntelAssistant:
    """GraphRAG assistant with local/global retrieval and judge feedback loops."""

    def __init__(
        self,
        graph: ThreatKnowledgeGraph,
        vector_backend: str = "chroma",
        judge_threshold: float = 0.65,
        groundedness_threshold: float = 0.60,
    ) -> None:
        self.graph = graph
        self.vector_backend = vector_backend
        self.judge_threshold = judge_threshold
        self.groundedness_threshold = groundedness_threshold

        if vector_backend == "chroma":
            vector_store = ChromaRetriever()
        elif vector_backend == "pinecone":
            # Dimension is only required when creating a new index. In sectioned flows,
            # the index is created during explicit indexing with the true embedding size.
            vector_store = PineconeRetriever(dimension=None)
        else:
            raise ValueError(f"Unsupported vector backend: {vector_backend}")

        self.graphrag = GraphRAGRetriever(vector_store=vector_store, graph=graph)
        self.generator = OllamaGenerator()
        self.judge = GraniteLLMJudge()
        self.app = self._build_workflow()

    def close(self) -> None:
        self.generator.close()
        self.judge.close()

    def classify_intent(self, query: str) -> QueryIntent:
        """Keyword-based intent classifier tuned for CTI tasks."""
        lowered = query.lower()
        for intent, keywords in INTENT_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                return intent
        return QueryIntent.GENERAL

    @staticmethod
    def _append_trace(state: RAGState, node_name: str) -> list[str]:
        trace = list(state.get("trace", []))
        trace.append(node_name)
        return trace

    @staticmethod
    def _next_strategy(current: str) -> str:
        if current == "local":
            return "hybrid"
        if current == "hybrid":
            return "global"
        return "hybrid"

    @staticmethod
    def _to_graph_node_id(stix_id: str) -> str:
        if "::chunk::" in stix_id:
            return stix_id.split("::chunk::", maxsplit=1)[0]
        if "::rel" in stix_id:
            return stix_id.split("::rel", maxsplit=1)[0]
        return stix_id

    @staticmethod
    def _dict_to_bundle(bundle_data: dict[str, Any]) -> RetrievalBundle:
        graph_context_data = bundle_data.get("graph_context", {}) or {}
        return RetrievalBundle(
            strategy=str(bundle_data.get("strategy", "hybrid")),
            vector_hits=[
                RetrievalHit(
                    hit_id=item.get("hit_id", item.get("id", "")),
                    text=item.get("text", ""),
                    score=float(item.get("score", 0.0)),
                    source=item.get("source", "vector"),
                    metadata=item.get("metadata", {}),
                )
                for item in bundle_data.get("vector_hits", [])
            ],
            graph_context=GraphContext(
                nodes=graph_context_data.get("nodes", []),
                edges=graph_context_data.get("edges", []),
            ),
            global_context=bundle_data.get("global_context", []),
        )

    def _build_workflow(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("query_analyzer", self._node_query_analyzer)
        workflow.add_node("retrieval", self._node_retrieval)
        workflow.add_node("retrieval_grader", self._node_retrieval_grader)
        workflow.add_node("retry_retrieval", self._node_retry_retrieval)
        workflow.add_node("graph_traversal", self._node_graph_traversal)
        workflow.add_node("context_expansion", self._node_context_expansion)
        workflow.add_node("answer_generation", self._node_answer_generation)
        workflow.add_node("hallucination_detection", self._node_hallucination_detection)
        workflow.add_node("retry_generation", self._node_retry_generation)
        workflow.add_node("final_response", self._node_final_response)

        workflow.add_edge(START, "query_analyzer")
        workflow.add_edge("query_analyzer", "retrieval")
        workflow.add_edge("retrieval", "retrieval_grader")

        workflow.add_conditional_edges(
            "retrieval_grader",
            self._route_after_retrieval_grader,
            {
                "retry": "retry_retrieval",
                "continue": "graph_traversal",
            },
        )

        workflow.add_edge("retry_retrieval", "retrieval")
        workflow.add_edge("graph_traversal", "context_expansion")
        workflow.add_edge("context_expansion", "answer_generation")
        workflow.add_edge("answer_generation", "hallucination_detection")

        workflow.add_conditional_edges(
            "hallucination_detection",
            self._route_after_hallucination_detection,
            {
                "retry": "retry_generation",
                "finalize": "final_response",
            },
        )

        workflow.add_edge("retry_generation", "retrieval")
        workflow.add_edge("final_response", END)

        return workflow.compile()

    # ------------------------------------------------------------------
    # Workflow nodes
    # ------------------------------------------------------------------
    def _node_query_analyzer(self, state: RAGState) -> dict[str, Any]:
        intent = self.classify_intent(state["query"])

        if intent in {QueryIntent.CVE_LINKAGE, QueryIntent.THREAT_ACTOR_RELATIONSHIP}:
            strategy = "local"
        elif intent in {QueryIntent.CAMPAIGN_ANALYSIS, QueryIntent.MITRE_MAPPING}:
            strategy = "hybrid"
        else:
            strategy = "hybrid"

        return {
            "intent": intent.value,
            "strategy": strategy,
            "attempt": max(1, int(state.get("attempt", 1))),
            "trace": self._append_trace(state, "query_analyzer"),
        }

    def _node_retrieval(self, state: RAGState) -> dict[str, Any]:
        query = state["query"]
        strategy = state["strategy"]
        intent = state["intent"]
        where_filter = self._intent_filter(intent)

        if strategy == "local":
            bundle = self.graphrag.search_local(
                query=query,
                top_k=SETTINGS.retrieval_k,
                graph_hops=SETTINGS.default_graph_hops,
                where=where_filter,
            )
        elif strategy == "global":
            bundle = self.graphrag.search_global(query=query, top_communities=3)
        else:
            bundle = self.graphrag.search_hybrid(
                query=query,
                top_k=SETTINGS.retrieval_k,
                graph_hops=SETTINGS.default_graph_hops,
                top_communities=2,
                where=where_filter,
            )

        return {
            "retrieval": retrieval_bundle_to_dict(bundle),
            "trace": self._append_trace(state, "retrieval"),
        }

    def _node_retrieval_grader(self, state: RAGState) -> dict[str, Any]:
        retrieval = state.get("retrieval", {})
        vector_hits = retrieval.get("vector_hits", [])
        graph_nodes = (retrieval.get("graph_context", {}) or {}).get("nodes", [])
        global_context = retrieval.get("global_context", [])

        if not vector_hits:
            quality = 0.0
        else:
            mean_score = sum(float(hit.get("score", 0.0)) for hit in vector_hits) / max(len(vector_hits), 1)
            hit_coverage = min(1.0, len(vector_hits) / max(SETTINGS.retrieval_k, 1))
            graph_bonus = 0.15 if graph_nodes else 0.0
            global_bonus = 0.15 if global_context else 0.0
            quality = min(1.0, (0.55 * mean_score) + (0.30 * hit_coverage) + graph_bonus + global_bonus)

        return {
            "retrieval_quality": float(quality),
            "trace": self._append_trace(state, "retrieval_grader"),
        }

    def _node_retry_retrieval(self, state: RAGState) -> dict[str, Any]:
        attempt = int(state.get("attempt", 1)) + 1
        next_strategy = self._next_strategy(str(state.get("strategy", "hybrid")))
        logger.info("Low retrieval quality; retrying with strategy='%s' attempt=%d", next_strategy, attempt)

        return {
            "attempt": attempt,
            "strategy": next_strategy,
            "trace": self._append_trace(state, "retry_retrieval"),
        }

    def _node_graph_traversal(self, state: RAGState) -> dict[str, Any]:
        retrieval = state.get("retrieval", {})
        vector_hits = retrieval.get("vector_hits", [])

        seed_ids: list[str] = []
        for hit in vector_hits:
            metadata = hit.get("metadata", {})
            seed = metadata.get("stix_id", "") or hit.get("id", "")
            if seed:
                seed_ids.append(self._to_graph_node_id(seed))

        graph_context = self.graph.local_subgraph(seed_ids=list(dict.fromkeys(seed_ids))[:8], depth=SETTINGS.default_graph_hops)
        return {
            "graph_context": graph_context,
            "trace": self._append_trace(state, "graph_traversal"),
        }

    def _node_context_expansion(self, state: RAGState) -> dict[str, Any]:
        retrieval = dict(state.get("retrieval", {}))
        existing_graph_context = retrieval.get("graph_context", {}) or {}
        traversed_graph_context = state.get("graph_context", {}) or {}

        merged_nodes = {
            node.get("id", ""): node
            for node in [*(existing_graph_context.get("nodes", []) or []), *(traversed_graph_context.get("nodes", []) or [])]
            if node.get("id")
        }

        merged_edges = {
            (edge.get("source", ""), edge.get("target", ""), edge.get("relationship", "")): edge
            for edge in [*(existing_graph_context.get("edges", []) or []), *(traversed_graph_context.get("edges", []) or [])]
            if edge.get("source") and edge.get("target")
        }

        retrieval["graph_context"] = {
            "nodes": list(merged_nodes.values()),
            "edges": list(merged_edges.values()),
        }

        bundle = self._dict_to_bundle(retrieval)
        context_text = self.graphrag.build_context_text(bundle)

        return {
            "retrieval": retrieval,
            "context_text": context_text,
            "trace": self._append_trace(state, "context_expansion"),
        }

    def _node_answer_generation(self, state: RAGState) -> dict[str, Any]:
        prompt = f"""
You are a cybersecurity threat intelligence analyst.
Answer the user question strictly using the provided evidence.
If evidence is missing, explicitly state what is not available.
Always reference concrete entities (threat actors, campaigns, malware, CVEs, tools, techniques, organizations).

Evidence:
{state['context_text']}

Question:
{state['query']}

Provide a concise but complete answer with bullet points when useful.
""".strip()

        answer = self.generator.generate(prompt=prompt, temperature=0.0)
        return {
            "answer": answer,
            "trace": self._append_trace(state, "answer_generation"),
        }

    def _node_hallucination_detection(self, state: RAGState) -> dict[str, Any]:
        scores = self.judge.score(
            question=state["query"],
            answer=state.get("answer", ""),
            context=state.get("context_text", ""),
        )
        return {
            "judge": asdict(scores),
            "trace": self._append_trace(state, "hallucination_detection"),
        }

    def _node_retry_generation(self, state: RAGState) -> dict[str, Any]:
        attempt = int(state.get("attempt", 1)) + 1
        next_strategy = self._next_strategy(str(state.get("strategy", "hybrid")))

        logger.info(
            "Hallucination risk detected; retrying with strategy='%s' attempt=%d",
            next_strategy,
            attempt,
        )
        return {
            "attempt": attempt,
            "strategy": next_strategy,
            "trace": self._append_trace(state, "retry_generation"),
        }

    def _node_final_response(self, state: RAGState) -> dict[str, Any]:
        return {
            "final_reason": "completed",
            "trace": self._append_trace(state, "final_response"),
        }

    # ------------------------------------------------------------------
    # Routing functions
    # ------------------------------------------------------------------
    def _route_after_retrieval_grader(self, state: RAGState) -> str:
        quality = float(state.get("retrieval_quality", 0.0))
        attempt = int(state.get("attempt", 1))
        max_attempts = int(state.get("max_attempts", 3))

        if quality < 0.45 and attempt < max_attempts:
            return "retry"
        return "continue"

    def _route_after_hallucination_detection(self, state: RAGState) -> str:
        judge_scores = state.get("judge", {})
        attempt = int(state.get("attempt", 1))
        max_attempts = int(state.get("max_attempts", 3))

        overall = float(judge_scores.get("overall_quality", 0.0))
        groundedness = float(judge_scores.get("groundedness", 0.0))
        hallucination_risk = float(judge_scores.get("hallucination_risk", 1.0))

        is_acceptable = (
            overall >= self.judge_threshold
            and groundedness >= self.groundedness_threshold
            and hallucination_risk <= 0.45
        )

        if is_acceptable or attempt >= max_attempts:
            return "finalize"
        return "retry"

    @staticmethod
    def _intent_filter(intent: str) -> dict[str, Any] | None:
        # Metadata filters improve precision for focused queries.
        mapping = {
            QueryIntent.CVE_LINKAGE.value: {"entity_type": "CVE"},
            QueryIntent.THREAT_ACTOR_RELATIONSHIP.value: {"entity_type": "Threat Actor"},
            QueryIntent.CAMPAIGN_ANALYSIS.value: {"entity_type": "Campaign"},
            QueryIntent.VULNERABILITY.value: {"entity_type": "Vulnerability"},
            QueryIntent.MITRE_MAPPING.value: {"entity_type": "Technique"},
        }
        return mapping.get(intent)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def answer(self, question: str, max_attempts: int = 3) -> AssistantResponse:
        """Run the full agentic workflow and return a structured response."""
        initial_state: RAGState = {
            "query": question,
            "intent": QueryIntent.GENERAL.value,
            "strategy": "hybrid",
            "attempt": 1,
            "max_attempts": max_attempts,
            "trace": [],
            "retrieval": {"strategy": "none", "vector_hits": [], "graph_context": {}, "global_context": []},
            "retrieval_quality": 0.0,
            "graph_context": {"nodes": [], "edges": []},
            "context_text": "",
            "answer": "",
            "judge": {},
            "final_reason": "",
        }

        final_state = self.app.invoke(initial_state)
        judge_payload = final_state.get("judge") or {}

        judge_scores = None
        if judge_payload:
            judge_scores = JudgeScores(
                groundedness=float(judge_payload.get("groundedness", 0.0)),
                relevance=float(judge_payload.get("relevance", 0.0)),
                completeness=float(judge_payload.get("completeness", 0.0)),
                hallucination_risk=float(judge_payload.get("hallucination_risk", 1.0)),
                overall_quality=float(judge_payload.get("overall_quality", 0.0)),
                rationale=str(judge_payload.get("rationale", "")),
            )

        retrieval_dict = final_state.get("retrieval", {})
        vector_hits = [
            RetrievalHit(
                hit_id=item.get("hit_id", item.get("id", "")),
                text=item.get("text", ""),
                score=float(item.get("score", 0.0)),
                source=item.get("source", "vector"),
                metadata=item.get("metadata", {}),
            )
            for item in retrieval_dict.get("vector_hits", [])
        ]

        graph_context_data = retrieval_dict.get("graph_context", {}) or {}
        graph_context = GraphContext(
            nodes=graph_context_data.get("nodes", []),
            edges=graph_context_data.get("edges", []),
        )

        retrieval_bundle = RetrievalBundle(
            strategy=retrieval_dict.get("strategy", final_state.get("strategy", "hybrid")),
            vector_hits=vector_hits,
            graph_context=graph_context,
            global_context=retrieval_dict.get("global_context", []),
        )

        return AssistantResponse(
            query=question,
            answer=final_state.get("answer", ""),
            strategy=final_state.get("strategy", "hybrid"),
            intent=final_state.get("intent", QueryIntent.GENERAL.value),
            retrieval=retrieval_bundle,
            judge_scores=judge_scores,
            attempts=int(final_state.get("attempt", 1)),
            trace=list(final_state.get("trace", [])),
            retrieval_quality=float(final_state.get("retrieval_quality", 0.0)),
        )


# ----------------------------------------------------------------------
# Backward-compatible wrappers for existing notebooks/scripts
# ----------------------------------------------------------------------
class AgenticRAGPipeline:
    """Compatibility wrapper exposing `.run(query)` API."""

    def __init__(self, graph: ThreatKnowledgeGraph | None = None, vector_backend: str = "chroma") -> None:
        if graph is None:
            graph = ThreatKnowledgeGraph().load()
        self.assistant = ThreatIntelAssistant(graph=graph, vector_backend=vector_backend)

    def run(self, query: str) -> dict[str, Any]:
        response = self.assistant.answer(query)
        retrieval = response.retrieval
        graph_context = (
            retrieval.graph_context
            if isinstance(retrieval.graph_context, dict)
            else asdict(retrieval.graph_context)
        )
        return {
            "answer": response.answer,
            "intent": response.intent,
            "strategy": response.strategy,
            "chunks_used": retrieval.vector_hits,
            "graph_context": graph_context.get("nodes", []) if isinstance(graph_context, dict) else [],
            "judge_scores": asdict(response.judge_scores) if response.judge_scores else {},
            "trace": response.trace,
            "retrieval_quality": response.retrieval_quality,
        }


def query_cti(question: str, assistant: ThreatIntelAssistant) -> dict[str, Any]:
    """Legacy helper retained for compatibility with prior API usage."""
    response = assistant.answer(question)
    return {
        "answer": response.answer,
        "intent": response.intent,
        "strategy": response.strategy,
        "judge_scores": asdict(response.judge_scores) if response.judge_scores else {},
        "trace": response.trace,
        "retrieval_quality": response.retrieval_quality,
    }
