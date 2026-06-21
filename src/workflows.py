"""End-to-end workflow helpers for sectioned GraphRAG execution."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from .agentic_rag import ThreatIntelAssistant
from .chroma_retriever import ChromaRetriever
from .chunking import chunk_stix_objects
from .embeddings import OllamaEmbedder
from .graph_builder import ThreatKnowledgeGraph
from .ingestion import MITRECTIIngestor
from .pinecone_retriever import PineconeRetriever
from .settings import SETTINGS
from .utils import OUTPUTS_DIR, PROCESSED_DATA_DIR, ensure_dirs

logger = logging.getLogger(__name__)


def prepare_graph_and_chunks(force_update: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ThreatKnowledgeGraph]:
    """Ingest MITRE CTI, create chunks, and build a graph snapshot."""
    ensure_dirs()

    ingestor = MITRECTIIngestor()
    ingestor.ensure_dataset(force_update=force_update)
    objects = ingestor.load_objects()
    filtered_objects = ingestor.filter_supported_objects(objects)

    chunks = chunk_stix_objects(filtered_objects)

    graph = ThreatKnowledgeGraph().build(filtered_objects)
    graph.detect_communities()
    graph.save()

    logger.info(
        "Prepared %d STIX objects, %d chunks, graph stats=%s",
        len(filtered_objects),
        len(chunks),
        graph.stats(),
    )
    return filtered_objects, chunks, graph


def embed_chunks(chunks: list[dict[str, Any]]) -> tuple[list[list[float]], int, float]:
    """Embed chunk texts and return embeddings with timing metadata."""
    texts = [chunk["text"] for chunk in chunks]
    chunk_ids = [chunk["id"] for chunk in chunks]

    cache_key_input = "||".join(chunk_ids[:10] + [str(len(chunk_ids)), chunk_ids[-1] if chunk_ids else ""])
    cache_key = hashlib.sha256(cache_key_input.encode("utf-8")).hexdigest()[:16]
    cache_path = PROCESSED_DATA_DIR / f"embeddings_{SETTINGS.embedding_model.replace(':', '_')}_{len(chunks)}_{cache_key}.json"

    if cache_path.exists():
        started = time.time()
        with open(cache_path, "r", encoding="utf-8") as file_handle:
            payload = json.load(file_handle)
        embeddings = payload["embeddings"]
        dimension = int(payload["dimension"])
        elapsed = time.time() - started
        logger.info("Loaded cached embeddings from %s", cache_path)
        return embeddings, dimension, elapsed

    started = time.time()
    with OllamaEmbedder(batch_size=64) as embedder:
        embeddings = embedder.embed_documents(texts)
        dimension = embedder.dimension()
    elapsed = time.time() - started

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as file_handle:
        json.dump(
            {
                "model": SETTINGS.embedding_model,
                "dimension": dimension,
                "chunk_count": len(chunks),
                "embeddings": embeddings,
            },
            file_handle,
        )
    logger.info("Saved embeddings cache to %s", cache_path)
    return embeddings, dimension, elapsed


def index_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    backend: str,
    reset_index: bool = True,
) -> Any:
    """Index chunks in the requested backend and return retriever instance."""
    if backend == "chroma":
        retriever = ChromaRetriever()
        if reset_index:
            retriever.delete_all()
        retriever.add_chunks(chunks, embeddings)
        return retriever

    if backend == "pinecone":
        retriever = PineconeRetriever(dimension=len(embeddings[0]))
        if reset_index:
            retriever.delete_all()
        retriever.add_chunks(chunks, embeddings)
        return retriever

    raise ValueError(f"Unknown backend: {backend}")


def save_json_artifact(payload: dict[str, Any], name: str, directory: Path = OUTPUTS_DIR) -> Path:
    """Persist JSON outputs under outputs/ with deterministic naming."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2)
    return path


def load_gold_qa(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the curated QA benchmark file."""
    qa_path = path or (PROCESSED_DATA_DIR / "gold_qa.json")
    with open(qa_path, "r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)

    if isinstance(payload, dict):
        return payload.get("queries", [])
    return payload


def run_assistant_on_queries(
    assistant: ThreatIntelAssistant,
    queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Execute assistant on benchmark queries and collect raw outputs."""
    rows: list[dict[str, Any]] = []

    for query in queries:
        started = time.time()
        response = assistant.answer(query["question"])
        latency = time.time() - started

        retrieved_ids = [
            hit.metadata.get("stix_id", hit.hit_id)
            for hit in response.retrieval.vector_hits
        ]

        rows.append(
            {
                "query_id": query.get("query_id", ""),
                "query": query["question"],
                "reference_answer": query.get("reference_answer", ""),
                "relevant_ids": query.get("relevant_ids", []),
                "answer": response.answer,
                "retrieved_ids": retrieved_ids,
                "context_text": assistant.graphrag.build_context_text(response.retrieval),
                "strategy": response.strategy,
                "intent": response.intent,
                "judge_scores": {
                    "groundedness": response.judge_scores.groundedness if response.judge_scores else 0.0,
                    "relevance": response.judge_scores.relevance if response.judge_scores else 0.0,
                    "completeness": response.judge_scores.completeness if response.judge_scores else 0.0,
                    "hallucination_risk": response.judge_scores.hallucination_risk if response.judge_scores else 1.0,
                    "overall_quality": response.judge_scores.overall_quality if response.judge_scores else 0.0,
                    "rationale": response.judge_scores.rationale if response.judge_scores else "",
                },
                "trace": response.trace,
                "retrieval_quality": response.retrieval_quality,
                "attempts": response.attempts,
                "latency_seconds": latency,
            }
        )

    return rows
