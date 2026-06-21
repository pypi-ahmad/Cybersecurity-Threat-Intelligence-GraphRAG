#!/usr/bin/env python3
"""Run missing additive techniques: Hybrid, OCR-Multimodal, and Vision-Multimodal RAG.

This script supports two modes:
1. full: execute retrieval/generation/evaluation end-to-end.
2. placeholders: create placeholder artifact files without executing models.
"""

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
from src.hybrid_dense_sparse_pipeline import HybridDenseSparseGraphRAGRunner
from src.multimodal_rag_pipeline import MultimodalThreatIntelAssistant, multimodal_answer_to_dict
from src.vision_multimodal_rag_pipeline import (
    VisionMultimodalThreatIntelAssistant,
    vision_multimodal_answer_to_dict,
)
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR, ensure_dirs
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _rows_with_eval(
    rows: list[dict[str, Any]],
    evaluator: PipelineEvaluator,
    section_name: str,
) -> dict[str, Any]:
    evaluation = evaluator.evaluate_dataset(rows)
    evaluation["runtime"] = {
        "section": section_name,
        "n_queries": len(rows),
        "mean_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].mean()) if rows else 0.0,
        "p95_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].quantile(0.95)) if rows else 0.0,
        "max_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].max()) if rows else 0.0,
    }
    return evaluation


def _run_hybrid_section(
    graph: Any,
    vector_store: Any,
    chunks: list[dict[str, Any]],
    gold_queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    runner = HybridDenseSparseGraphRAGRunner.from_chunks(
        vector_store=vector_store,
        graph=graph,
        chunks=chunks,
        strategy="hybrid",
        fusion_mode="rrf",
    )

    rows: list[dict[str, Any]] = []
    for query in gold_queries:
        started = time.time()
        result = runner.answer(query["question"])
        latency = time.time() - started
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


def _run_multimodal_section(
    graph: Any,
    vector_store: Any,
    gold_queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assistant = MultimodalThreatIntelAssistant(
        graph=graph,
        vector_store=vector_store,
        fusion_mode="rrf",
        build_assets_on_init=True,
        enable_ocr=True,
    )

    rows: list[dict[str, Any]] = []
    for query in gold_queries:
        started = time.time()
        answer = assistant.answer(query=query["question"], strategy="hybrid", top_multimodal_assets=4)
        latency = time.time() - started
        payload = multimodal_answer_to_dict(answer)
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


def _run_vision_multimodal_section(
    graph: Any,
    vector_store: Any,
    gold_queries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assistant = VisionMultimodalThreatIntelAssistant(
        graph=graph,
        vector_store=vector_store,
        fusion_mode="rrf",
        build_assets_on_init=True,
        enable_ocr=True,
    )

    rows: list[dict[str, Any]] = []
    for query in gold_queries:
        started = time.time()
        answer = assistant.answer(query=query["question"], strategy="hybrid", top_multimodal_assets=4)
        latency = time.time() - started
        payload = vision_multimodal_answer_to_dict(answer)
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


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _placeholder_payload(section_name: str) -> dict[str, Any]:
    return {
        "section": section_name,
        "status": "placeholder",
        "note": (
            "No execution has been run yet. Replace this file with real outputs after running "
            "scripts/run_missing_techniques.py --mode full."
        ),
        "aggregate": {
            "precision@10": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "recall@10": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "f1@10": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "mrr": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "ndcg": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "exact_match": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "bleu": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "rouge1": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "rouge2": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "rougeL": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "meteor": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "bertscore_f1": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "faithfulness": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "context_precision": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "context_recall": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "answer_relevancy": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "judge_groundedness": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "judge_relevance": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "judge_completeness": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "judge_hallucination_risk": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
            "judge_overall_quality": {"mean": None, "std": None, "min": None, "max": None, "n": 0},
        },
        "runtime": {
            "section": section_name,
            "n_queries": 0,
            "mean_latency_seconds": None,
            "p95_latency_seconds": None,
            "max_latency_seconds": None,
        },
        "per_query": [],
    }


def _write_placeholder_artifacts() -> None:
    ensure_dirs()
    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    hybrid_path = EVALUATIONS_DIR / "section4_hybrid_dense_sparse_graphrag.json"
    multimodal_path = EVALUATIONS_DIR / "section5_multimodal_graphrag_ocr.json"
    vision_multimodal_path = EVALUATIONS_DIR / "section6_multimodal_vision_qwen35.json"
    comparison_path = EVALUATIONS_DIR / "missing_techniques_comparison.csv"
    readme_placeholder = OUTPUTS_DIR / "missing_techniques_placeholder_notes.md"

    _save_json(hybrid_path, _placeholder_payload("section4_hybrid_dense_sparse_graphrag"))
    _save_json(multimodal_path, _placeholder_payload("section5_multimodal_graphrag_ocr"))
    _save_json(vision_multimodal_path, _placeholder_payload("section6_multimodal_vision_qwen35"))

    comparison_df = pd.DataFrame(
        [
            {
                "section": "section4_hybrid_dense_sparse_graphrag",
                "precision@10": None,
                "recall@10": None,
                "f1@10": None,
                "mrr": None,
                "ndcg": None,
                "exact_match": None,
                "bleu": None,
                "rouge1": None,
                "rouge2": None,
                "rougeL": None,
                "meteor": None,
                "bertscore_f1": None,
                "faithfulness": None,
                "context_precision": None,
                "context_recall": None,
                "answer_relevancy": None,
                "judge_groundedness": None,
                "judge_relevance": None,
                "judge_completeness": None,
                "judge_hallucination_risk": None,
                "judge_overall_quality": None,
                "mean_latency_seconds": None,
                "p95_latency_seconds": None,
            },
            {
                "section": "section5_multimodal_graphrag_ocr",
                "precision@10": None,
                "recall@10": None,
                "f1@10": None,
                "mrr": None,
                "ndcg": None,
                "exact_match": None,
                "bleu": None,
                "rouge1": None,
                "rouge2": None,
                "rougeL": None,
                "meteor": None,
                "bertscore_f1": None,
                "faithfulness": None,
                "context_precision": None,
                "context_recall": None,
                "answer_relevancy": None,
                "judge_groundedness": None,
                "judge_relevance": None,
                "judge_completeness": None,
                "judge_hallucination_risk": None,
                "judge_overall_quality": None,
                "mean_latency_seconds": None,
                "p95_latency_seconds": None,
            },
            {
                "section": "section6_multimodal_vision_qwen35",
                "precision@10": None,
                "recall@10": None,
                "f1@10": None,
                "mrr": None,
                "ndcg": None,
                "exact_match": None,
                "bleu": None,
                "rouge1": None,
                "rouge2": None,
                "rougeL": None,
                "meteor": None,
                "bertscore_f1": None,
                "faithfulness": None,
                "context_precision": None,
                "context_recall": None,
                "answer_relevancy": None,
                "judge_groundedness": None,
                "judge_relevance": None,
                "judge_completeness": None,
                "judge_hallucination_risk": None,
                "judge_overall_quality": None,
                "mean_latency_seconds": None,
                "p95_latency_seconds": None,
            },
        ]
    )
    comparison_df.to_csv(comparison_path, index=False)

    readme_placeholder.write_text(
        "\n".join(
            [
                "# Missing Techniques - Placeholder Notes",
                "",
                "This file is intentionally placeholder-only.",
                "Populate it with real screenshots, charts, and interpreted metrics after execution.",
                "",
                "Planned artifacts to capture:",
                "- Hybrid dense+sparse retrieval diagnostics",
                "- OCR-enhanced multimodal retrieval examples (glm-ocr)",
                "- Vision multimodal retrieval/generation examples (qwen3.5)",
                "- Cross-section metric comparisons",
                "- LLM-as-a-Judge analysis snapshots",
            ]
        ),
        encoding="utf-8",
    )
    logger.info("Wrote placeholder artifacts for sections 4, 5, and 6.")


def _aggregate_table(section_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    metrics = [
        "precision@10",
        "recall@10",
        "f1@10",
        "mrr",
        "ndcg",
        "exact_match",
        "bleu",
        "rouge1",
        "rouge2",
        "rougeL",
        "meteor",
        "bertscore_f1",
        "faithfulness",
        "context_precision",
        "context_recall",
        "answer_relevancy",
        "judge_groundedness",
        "judge_relevance",
        "judge_completeness",
        "judge_hallucination_risk",
        "judge_overall_quality",
    ]
    rows = []
    for section, payload in section_results.items():
        row = {"section": section}
        aggregate = payload.get("aggregate", {})
        for metric in metrics:
            row[metric] = aggregate.get(metric, {}).get("mean", 0.0)
        runtime = payload.get("runtime", {})
        row["mean_latency_seconds"] = runtime.get("mean_latency_seconds", 0.0)
        row["p95_latency_seconds"] = runtime.get("p95_latency_seconds", 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _run_full() -> None:
    ensure_dirs()
    logger.info("Preparing graph and chunks...")
    _, chunks, graph = prepare_graph_and_chunks(force_update=False)
    logger.info("Embedding and indexing dense store for missing-technique sections...")
    embeddings, _, _ = embed_chunks(chunks)
    vector_store = index_chunks(chunks=chunks, embeddings=embeddings, backend="chroma", reset_index=True)

    logger.info("Loading benchmark queries...")
    qa_path = generate_and_save_gold_qa()
    gold_queries = load_gold_qa(qa_path)

    evaluator = PipelineEvaluator(judge_model_enabled=True)
    section_results: dict[str, dict[str, Any]] = {}

    logger.info("Running Section 4: Hybrid Dense+Sparse GraphRAG")
    hybrid_rows = _run_hybrid_section(
        graph=graph,
        vector_store=vector_store,
        chunks=chunks,
        gold_queries=gold_queries,
    )
    section_results["section4_hybrid_dense_sparse_graphrag"] = _rows_with_eval(
        rows=hybrid_rows,
        evaluator=evaluator,
        section_name="section4_hybrid_dense_sparse_graphrag",
    )

    logger.info("Running Section 5: Multimodal GraphRAG + OCR")
    multimodal_rows = _run_multimodal_section(
        graph=graph,
        vector_store=vector_store,
        gold_queries=gold_queries,
    )
    section_results["section5_multimodal_graphrag_ocr"] = _rows_with_eval(
        rows=multimodal_rows,
        evaluator=evaluator,
        section_name="section5_multimodal_graphrag_ocr",
    )

    logger.info("Running Section 6: Vision Multimodal RAG (qwen3.5)")
    vision_multimodal_rows = _run_vision_multimodal_section(
        graph=graph,
        vector_store=vector_store,
        gold_queries=gold_queries,
    )
    section_results["section6_multimodal_vision_qwen35"] = _rows_with_eval(
        rows=vision_multimodal_rows,
        evaluator=evaluator,
        section_name="section6_multimodal_vision_qwen35",
    )

    evaluator.close()

    for section_name, payload in section_results.items():
        _save_json(EVALUATIONS_DIR / f"{section_name}.json", payload)
        logger.info("Saved %s metrics.", section_name)

    table = _aggregate_table(section_results)
    table_path = EVALUATIONS_DIR / "missing_techniques_comparison.csv"
    table.to_csv(table_path, index=False)
    logger.info("Saved comparison table to %s", table_path)

    _save_json(EVALUATIONS_DIR / "missing_techniques_comparison.json", section_results)
    logger.info("Missing-techniques full run completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run additive missing techniques.")
    parser.add_argument(
        "--mode",
        choices=["full", "placeholders"],
        default="full",
        help="`full` executes hybrid/OCR-multimodal/vision-multimodal; `placeholders` writes templates.",
    )
    args = parser.parse_args()

    if args.mode == "placeholders":
        _write_placeholder_artifacts()
        return
    _run_full()


if __name__ == "__main__":
    main()
