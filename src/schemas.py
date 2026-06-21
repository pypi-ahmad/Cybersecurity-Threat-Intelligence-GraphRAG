"""Typed schemas used by ingestion, retrieval, and evaluation modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ThreatEntity:
    """A canonical entity node in the threat-intelligence knowledge graph."""

    node_id: str
    stix_id: str
    name: str
    stix_type: str
    entity_type: str
    description: str = ""
    attack_ids: list[str] = field(default_factory=list)
    cves: list[str] = field(default_factory=list)
    kill_chain_phases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ThreatRelationship:
    """A directed edge between two graph nodes."""

    source_id: str
    target_id: str
    relationship_type: str
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkRecord:
    """A text chunk with metadata used for vector indexing."""

    chunk_id: str
    text: str
    source_node_id: str
    entity_type: str
    stix_type: str
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalHit:
    """A retrieval result from vector store and/or graph expansion."""

    hit_id: str
    text: str
    score: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphContext:
    """Graph expansion context used for answer generation."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalBundle:
    """Combined retrieval package passed to generation/judging."""

    strategy: str
    vector_hits: list[RetrievalHit] = field(default_factory=list)
    graph_context: GraphContext = field(default_factory=GraphContext)
    global_context: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class JudgeScores:
    """LLM-judge criteria scores for a generated answer."""

    groundedness: float
    relevance: float
    completeness: float
    hallucination_risk: float
    overall_quality: float
    rationale: str = ""


@dataclass(slots=True)
class QueryExample:
    """Gold benchmark item for retrieval and generation evaluation."""

    query_id: str
    question: str
    reference_answer: str
    relevant_ids: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AssistantResponse:
    """Structured response from the Threat Intelligence assistant."""

    query: str
    answer: str
    strategy: str
    intent: str
    retrieval: RetrievalBundle
    judge_scores: JudgeScores | None
    attempts: int
    trace: list[str] = field(default_factory=list)
    retrieval_quality: float = 0.0
