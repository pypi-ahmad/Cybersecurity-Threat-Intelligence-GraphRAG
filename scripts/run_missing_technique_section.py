#!/usr/bin/env python3
"""Run one missing-technique section at a time with per-query progress logs."""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import pandas as pd

from src.benchmark_dataset import generate_and_save_gold_qa
from src.evaluator import PipelineEvaluator
from src.hybrid_dense_sparse_pipeline import HybridDenseSparseGraphRAGRunner
from src.multimodal_rag_pipeline import MultimodalThreatIntelAssistant, multimodal_answer_to_dict
from src.utils import EVALUATIONS_DIR, ensure_dirs
from src.vision_multimodal_rag_pipeline import (
    VisionMultimodalThreatIntelAssistant,
    vision_multimodal_answer_to_dict,
)
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

SECTION_TO_FILE = {
    "section4": "section4_hybrid_dense_sparse_graphrag.json",
    "section5": "section5_multimodal_graphrag_ocr.json",
    "section6": "section6_multimodal_vision_qwen35.json",
}


def _build_rows_section4(
    graph: Any,
    vector_store: Any,
    chunks: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    runner = HybridDenseSparseGraphRAGRunner.from_chunks(
        vector_store=vector_store,
        graph=graph,
        chunks=chunks,
        strategy="hybrid",
        fusion_mode="rrf",
    )

    rows: list[dict[str, Any]] = []
    for idx, query in enumerate(queries, start=1):
        logger.info("Section4 query %d/%d: %s", idx, len(queries), query["query_id"])
        started = time.time()
        result = runner.answer(query["question"])
        latency = time.time() - started
        logger.info("Section4 query %d/%d completed in %.2fs", idx, len(queries), latency)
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
                "judge_scores_runtime": result.get("judge_scores", {}),
                "retrieval": result.get("retrieval", {}),
            }
        )
    runner.close()
    return rows


def _build_rows_section5(
    graph: Any,
    vector_store: Any,
    queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assistant = MultimodalThreatIntelAssistant(
        graph=graph,
        vector_store=vector_store,
        fusion_mode="rrf",
        build_assets_on_init=True,
        enable_ocr=True,
    )

    rows: list[dict[str, Any]] = []
    for idx, query in enumerate(queries, start=1):
        logger.info("Section5 query %d/%d: %s", idx, len(queries), query["query_id"])
        started = time.time()
        answer = assistant.answer(query=query["question"], strategy="hybrid", top_multimodal_assets=4)
        latency = time.time() - started
        payload = multimodal_answer_to_dict(answer)
        logger.info("Section5 query %d/%d completed in %.2fs", idx, len(queries), latency)
        rows.append(
            {
                "query_id": query["query_id"],
                "query": query["question"],
                "reference_answer": query["reference_answer"],
                "answer": payload["answer"],
                "retrieved_ids": payload.get("retrieved_ids", []),
                "relevant_ids": query.get("relevant_ids", []),
                "context_text": payload.get("context_text", ""),
                "latency_seconds": latency,
                "strategy": payload.get("strategy", ""),
                "multimodal_asset_ids": payload.get("multimodal_asset_ids", []),
                "judge_scores_runtime": payload.get("judge_scores", {}),
                "retrieval": payload.get("retrieval", {}),
            }
        )
    assistant.close()
    return rows


def _build_rows_section6(
    graph: Any,
    vector_store: Any,
    queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assistant = VisionMultimodalThreatIntelAssistant(
        graph=graph,
        vector_store=vector_store,
        fusion_mode="rrf",
        build_assets_on_init=True,
        enable_ocr=True,
    )

    rows: list[dict[str, Any]] = []
    for idx, query in enumerate(queries, start=1):
        logger.info("Section6 query %d/%d: %s", idx, len(queries), query["query_id"])
        started = time.time()
        answer = assistant.answer(query=query["question"], strategy="hybrid", top_multimodal_assets=4)
        latency = time.time() - started
        payload = vision_multimodal_answer_to_dict(answer)
        logger.info("Section6 query %d/%d completed in %.2fs", idx, len(queries), latency)
        rows.append(
            {
                "query_id": query["query_id"],
                "query": query["question"],
                "reference_answer": query["reference_answer"],
                "answer": payload["answer"],
                "retrieved_ids": payload.get("retrieved_ids", []),
                "relevant_ids": query.get("relevant_ids", []),
                "context_text": payload.get("context_text", ""),
                "latency_seconds": latency,
                "strategy": payload.get("strategy", ""),
                "multimodal_asset_ids": payload.get("multimodal_asset_ids", []),
                "vision_model_used": payload.get("vision_model_used", ""),
                "vision_fallback_used": payload.get("vision_fallback_used", False),
                "judge_scores_runtime": payload.get("judge_scores", {}),
                "retrieval": payload.get("retrieval", {}),
            }
        )
    assistant.close()
    return rows


def run(section: str) -> dict[str, Any]:
    ensure_dirs()
    _, chunks, graph = prepare_graph_and_chunks(force_update=False)
    embeddings, _, _ = embed_chunks(chunks)
    vector_store = index_chunks(chunks=chunks, embeddings=embeddings, backend="chroma", reset_index=True)

    qa_path = generate_and_save_gold_qa()
    queries = load_gold_qa(qa_path)

    if section == "section4":
        rows = _build_rows_section4(graph=graph, vector_store=vector_store, chunks=chunks, queries=queries)
    elif section == "section5":
        rows = _build_rows_section5(graph=graph, vector_store=vector_store, queries=queries)
    else:
        rows = _build_rows_section6(graph=graph, vector_store=vector_store, queries=queries)

    evaluator = PipelineEvaluator(judge_model_enabled=True)
    evaluation = evaluator.evaluate_dataset(rows)
    evaluator.close()

    evaluation["runtime"] = {
        "section": section,
        "n_queries": len(rows),
        "mean_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].mean()) if rows else 0.0,
        "p95_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].quantile(0.95)) if rows else 0.0,
        "max_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].max()) if rows else 0.0,
    }
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one missing-technique section.")
    parser.add_argument("--section", choices=["section4", "section5", "section6"], required=True)
    args = parser.parse_args()

    result = run(args.section)
    out_path = EVALUATIONS_DIR / SECTION_TO_FILE[args.section]
    with open(out_path, "w", encoding="utf-8") as file_handle:
        json.dump(result, file_handle, indent=2)
    logger.info("Saved %s -> %s", args.section, out_path)


if __name__ == "__main__":
    main()
