from __future__ import annotations

from src.agentic_rag import ThreatIntelAssistant
from src.schemas import GraphContext, JudgeScores, RetrievalBundle, RetrievalHit


class _DummyRetriever:
    def search_local(self, query: str, top_k: int, graph_hops: int, where=None) -> RetrievalBundle:
        return self._bundle("local")

    def search_global(self, query: str, top_communities: int) -> RetrievalBundle:
        return RetrievalBundle(
            strategy="global",
            vector_hits=[],
            graph_context=GraphContext(nodes=[], edges=[]),
            global_context=[{"community_id": 1, "summary_text": "campaign cluster", "score": 0.8}],
        )

    def search_hybrid(self, query: str, top_k: int, graph_hops: int, top_communities: int, where=None) -> RetrievalBundle:
        return self._bundle("hybrid")

    def build_context_text(self, bundle: RetrievalBundle, max_items: int = 18) -> str:
        return f"context strategy={bundle.strategy} hits={len(bundle.vector_hits)}"

    @staticmethod
    def _bundle(strategy: str) -> RetrievalBundle:
        return RetrievalBundle(
            strategy=strategy,
            vector_hits=[
                RetrievalHit(
                    hit_id="attack-pattern--1::chunk::0",
                    text="Technique evidence",
                    score=0.88,
                    source="vector",
                    metadata={"stix_id": "attack-pattern--1", "entity_type": "Technique"},
                )
            ],
            graph_context=GraphContext(nodes=[{"id": "attack-pattern--1", "name": "Phishing"}], edges=[]),
            global_context=[{"community_id": 1, "summary_text": "community summary", "score": 0.7}],
        )


class _DummyGraph:
    @staticmethod
    def local_subgraph(seed_ids, depth: int = 2):
        return {
            "nodes": [{"id": "campaign--1", "name": "Campaign A", "entity_type": "Campaign"}],
            "edges": [{"source": "attack-pattern--1", "target": "campaign--1", "relationship": "used-in"}],
        }


class _DummyGenerator:
    @staticmethod
    def generate(prompt: str, temperature: float = 0.0) -> str:
        return "Grounded answer about technique and campaign."


class _AlwaysGoodJudge:
    @staticmethod
    def score(question: str, answer: str, context: str) -> JudgeScores:
        return JudgeScores(
            groundedness=0.92,
            relevance=0.9,
            completeness=0.85,
            hallucination_risk=0.12,
            overall_quality=0.88,
            rationale="good",
        )


class _RetryThenGoodJudge:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, question: str, answer: str, context: str) -> JudgeScores:
        self.calls += 1
        if self.calls == 1:
            return JudgeScores(
                groundedness=0.3,
                relevance=0.5,
                completeness=0.5,
                hallucination_risk=0.8,
                overall_quality=0.35,
                rationale="retry",
            )
        return JudgeScores(
            groundedness=0.9,
            relevance=0.88,
            completeness=0.84,
            hallucination_risk=0.2,
            overall_quality=0.86,
            rationale="accepted",
        )



def _build_assistant(judge) -> ThreatIntelAssistant:
    assistant = ThreatIntelAssistant.__new__(ThreatIntelAssistant)
    assistant.graph = _DummyGraph()
    assistant.vector_backend = "chroma"
    assistant.judge_threshold = 0.65
    assistant.groundedness_threshold = 0.6
    assistant.graphrag = _DummyRetriever()
    assistant.generator = _DummyGenerator()
    assistant.judge = judge
    assistant.app = assistant._build_workflow()
    return assistant



def test_agentic_workflow_happy_path_trace_contains_required_nodes() -> None:
    assistant = _build_assistant(_AlwaysGoodJudge())
    response = assistant.answer("Map a technique to campaign context", max_attempts=2)

    assert response.attempts == 1
    assert response.retrieval_quality > 0.0

    trace = response.trace
    assert "query_analyzer" in trace
    assert "retrieval" in trace
    assert "retrieval_grader" in trace
    assert "graph_traversal" in trace
    assert "context_expansion" in trace
    assert "answer_generation" in trace
    assert "hallucination_detection" in trace
    assert "final_response" in trace



def test_agentic_workflow_retries_when_judge_detects_risk() -> None:
    assistant = _build_assistant(_RetryThenGoodJudge())
    response = assistant.answer("Analyze threat actor and CVE linkages", max_attempts=3)

    assert response.attempts == 2
    assert "retry_generation" in response.trace
    assert response.judge_scores is not None
    assert response.judge_scores.overall_quality >= 0.8
