#!/usr/bin/env python3
"""Run one baseline GraphRAG section at a time and persist real metrics."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.benchmark_dataset import generate_and_save_gold_qa
from src.evaluator import PipelineEvaluator
from src.section_runners import AgenticGraphRAGRunner, ChromaGraphRAGRunner, PineconeGraphRAGRunner
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, ensure_dirs
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


SECTION_TO_NAME = {
    "section1": "section1_chromadb_graphrag",
    "section2": "section2_pinecone_graphrag",
    "section3": "section3_agentic_langgraph_graphrag",
}


def run_section(section: str, force_update_dataset: bool) -> dict[str, Any]:
    ensure_dirs()
    logger.info("Preparing data/chunks/graph...")
    _, chunks, graph = prepare_graph_and_chunks(force_update=force_update_dataset)

    logger.info("Embedding %d chunks (cache-aware)...", len(chunks))
    embeddings, dimension, emb_seconds = embed_chunks(chunks)
    logger.info("Embedding dim=%d completed in %.2fs", dimension, emb_seconds)

    qa_path = generate_and_save_gold_qa()
    gold_queries = load_gold_qa(qa_path)
    logger.info("Loaded %d benchmark questions", len(gold_queries))

    if section == "section1":
        vector_store = index_chunks(chunks=chunks, embeddings=embeddings, backend="chroma", reset_index=True)
        logger.info("Chroma index count=%d", vector_store.count())
        runner: Any = ChromaGraphRAGRunner(graph=graph, strategy="hybrid")
    elif section == "section2":
        vector_store = index_chunks(chunks=chunks, embeddings=embeddings, backend="pinecone", reset_index=True)
        logger.info("Pinecone index count=%d", vector_store.count())
        runner = PineconeGraphRAGRunner(graph=graph, strategy="hybrid")
    else:
        vector_store = index_chunks(chunks=chunks, embeddings=embeddings, backend="chroma", reset_index=True)
        logger.info("Chroma index count=%d", vector_store.count())
        runner = AgenticGraphRAGRunner(graph=graph, vector_backend="chroma")

    evaluator = PipelineEvaluator(judge_model_enabled=True)
    rows: list[dict[str, Any]] = []

    for idx, query in enumerate(gold_queries, start=1):
        logger.info("Running query %d/%d: %s", idx, len(gold_queries), query["query_id"])
        started = time.time()
        result = runner.answer(query["question"])
        latency = time.time() - started
        logger.info(
            "Completed query %d/%d in %.2fs (strategy=%s)",
            idx,
            len(gold_queries),
            latency,
            result.get("strategy", ""),
        )
        rows.append(
            {
                "query_id": query["query_id"],
                "query": query["question"],
                "reference_answer": query["reference_answer"],
                "answer": result["answer"],
                "retrieved_ids": result.get("retrieved_ids", []),
                "relevant_ids": query.get("relevant_ids", []),
                "context_text": result.get("context_text", ""),
                "latency_seconds": latency,
                "strategy": result.get("strategy", ""),
                "intent": result.get("intent", ""),
                "judge_scores_runtime": result.get("judge_scores", {}),
                "trace": result.get("trace", []),
                "retrieval_quality": float(result.get("retrieval_quality", 0.0)),
                "attempts": result.get("attempts", 1),
            }
        )

    evaluation = evaluator.evaluate_dataset(rows, k=SETTINGS.retrieval_k)
    evaluation["runtime"] = {
        "section": SECTION_TO_NAME[section],
        "n_queries": len(rows),
        "mean_latency_seconds": float(pd.Series([r["latency_seconds"] for r in rows]).mean()),
        "p95_latency_seconds": float(pd.Series([r["latency_seconds"] for r in rows]).quantile(0.95)),
        "max_latency_seconds": float(pd.Series([r["latency_seconds"] for r in rows]).max()),
        "embedding_seconds": emb_seconds,
    }

    runner.close()
    evaluator.close()
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one baseline GraphRAG section.")
    parser.add_argument("--section", choices=list(SECTION_TO_NAME), required=True)
    parser.add_argument("--force-update-dataset", action="store_true")
    args = parser.parse_args()

    result = run_section(section=args.section, force_update_dataset=args.force_update_dataset)
    out_path = EVALUATIONS_DIR / f"{SECTION_TO_NAME[args.section]}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as file_handle:
        json.dump(result, file_handle, indent=2)
    logger.info("Saved section output -> %s", out_path)


if __name__ == "__main__":
    main()
