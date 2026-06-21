#!/usr/bin/env python3
"""Run all three GraphRAG sections and persist metrics/artifacts."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.benchmark_dataset import generate_and_save_gold_qa
from src.evaluator import PipelineEvaluator
from src.section_runners import (
    AgenticGraphRAGRunner,
    ChromaGraphRAGRunner,
    PineconeGraphRAGRunner,
)
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR, ensure_dirs
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _run_section(
    section_name: str,
    runner: Any,
    gold_queries: list[dict[str, Any]],
    evaluator: PipelineEvaluator,
) -> dict[str, Any]:
    logger.info("Running %s on %d benchmark queries", section_name, len(gold_queries))
    rows = []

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
                "intent": result.get("intent", ""),
                "judge_scores_runtime": result.get("judge_scores", {}),
                "trace": result.get("trace", []),
                "retrieval_quality": float(result.get("retrieval_quality", 0.0)),
                "attempts": result.get("attempts", 1),
            }
        )

    evaluation = evaluator.evaluate_dataset(rows, k=SETTINGS.retrieval_k)

    # Merge raw details into per-query output for reporting/debug.
    query_metrics_by_id = {item["query_id"]: item for item in evaluation["per_query"]}
    for row in rows:
        metrics = query_metrics_by_id.get(row["query_id"], {})
        metrics.update(
            {
                "query": row["query"],
                "reference_answer": row["reference_answer"],
                "answer": row["answer"],
                "retrieved_ids": row["retrieved_ids"],
                "relevant_ids": row["relevant_ids"],
                "latency_seconds": row["latency_seconds"],
                "strategy": row["strategy"],
                "intent": row["intent"],
                "attempts": row["attempts"],
                "trace": row["trace"],
                "retrieval_quality": row["retrieval_quality"],
                "judge_scores_runtime": row["judge_scores_runtime"],
            }
        )

    latencies = [row["latency_seconds"] for row in rows]
    evaluation["runtime"] = {
        "section": section_name,
        "n_queries": len(rows),
        "mean_latency_seconds": float(pd.Series(latencies).mean()),
        "p95_latency_seconds": float(pd.Series(latencies).quantile(0.95)),
        "max_latency_seconds": float(pd.Series(latencies).max()),
    }

    return evaluation


def _save_section_result(section_name: str, result: dict[str, Any]) -> Path:
    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = EVALUATIONS_DIR / f"{section_name}.json"
    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(result, file_handle, indent=2)
    logger.info("Saved %s metrics to %s", section_name, path)
    return path


def _build_comparison_table(section_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    metrics = [
        f"precision@{SETTINGS.retrieval_k}",
        f"recall@{SETTINGS.retrieval_k}",
        f"f1@{SETTINGS.retrieval_k}",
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

    for section_name, payload in section_results.items():
        aggregate = payload.get("aggregate", {})
        row = {"section": section_name}
        for metric in metrics:
            row[metric] = aggregate.get(metric, {}).get("mean", 0.0)
        runtime = payload.get("runtime", {})
        row["mean_latency_seconds"] = runtime.get("mean_latency_seconds", 0.0)
        row["p95_latency_seconds"] = runtime.get("p95_latency_seconds", 0.0)
        rows.append(row)

    return pd.DataFrame(rows)


def _save_comparison_figures(table: pd.DataFrame) -> list[Path]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    figures = {
        "retrieval_metrics_comparison.png": [
            f"precision@{SETTINGS.retrieval_k}",
            f"recall@{SETTINGS.retrieval_k}",
            f"f1@{SETTINGS.retrieval_k}",
            "mrr",
            "ndcg",
        ],
        "generation_metrics_comparison.png": [
            "exact_match",
            "bleu",
            "rouge1",
            "rouge2",
            "rougeL",
            "meteor",
            "bertscore_f1",
        ],
        "rag_quality_metrics_comparison.png": [
            "faithfulness",
            "context_precision",
            "context_recall",
            "answer_relevancy",
            "judge_overall_quality",
        ],
        "latency_comparison.png": ["mean_latency_seconds", "p95_latency_seconds"],
    }

    for filename, metric_columns in figures.items():
        plot_df = table[["section", *metric_columns]].set_index("section")
        ax = plot_df.plot(kind="bar", figsize=(12, 6), rot=0)
        ax.set_title(filename.replace("_", " ").replace(".png", "").title())
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        path = OUTPUTS_DIR / filename
        plt.savefig(path, dpi=180)
        plt.close()
        paths.append(path)

    return paths


def _save_graph_figures(graph) -> list[Path]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    stats = graph.stats()
    entity_dist = stats.get("entity_type_distribution", {})
    rel_dist = stats.get("relationship_type_distribution", {})

    if entity_dist:
        entity_df = pd.DataFrame(
            {"entity_type": list(entity_dist.keys()), "count": list(entity_dist.values())}
        ).sort_values("count", ascending=False)
        ax = entity_df.plot(kind="bar", x="entity_type", y="count", legend=False, figsize=(12, 6))
        ax.set_title("Knowledge Graph Entity Distribution")
        ax.set_xlabel("Entity Type")
        ax.set_ylabel("Count")
        plt.tight_layout()
        path = OUTPUTS_DIR / "graph_entity_distribution.png"
        plt.savefig(path, dpi=180)
        plt.close()
        paths.append(path)

    if rel_dist:
        rel_df = pd.DataFrame(
            {"relationship_type": list(rel_dist.keys()), "count": list(rel_dist.values())}
        ).sort_values("count", ascending=False).head(20)
        ax = rel_df.plot(kind="bar", x="relationship_type", y="count", legend=False, figsize=(14, 6))
        ax.set_title("Top Relationship Types in Threat Graph")
        ax.set_xlabel("Relationship Type")
        ax.set_ylabel("Count")
        plt.tight_layout()
        path = OUTPUTS_DIR / "graph_relationship_distribution.png"
        plt.savefig(path, dpi=180)
        plt.close()
        paths.append(path)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all GraphRAG sections end-to-end.")
    parser.add_argument("--force-update-dataset", action="store_true", help="Force git pull on MITRE CTI")
    args = parser.parse_args()

    ensure_dirs()

    if not (SETTINGS.pinecone_api_key or os.environ.get("PINECONE_API_KEY")):
        raise EnvironmentError(
            "PINECONE_API_KEY is not set. Export it in your environment or set it in .env before running Section 2."
        )

    logger.info("Preparing data, chunks, and graph...")
    _, chunks, graph = prepare_graph_and_chunks(force_update=args.force_update_dataset)
    graph_figure_paths = _save_graph_figures(graph)

    logger.info("Embedding %d chunks with %s", len(chunks), SETTINGS.embedding_model)
    embeddings, dimension, emb_seconds = embed_chunks(chunks)
    logger.info("Generated %d embeddings (dim=%d) in %.2fs", len(embeddings), dimension, emb_seconds)

    logger.info("Indexing chunks into ChromaDB...")
    chroma_index = index_chunks(chunks=chunks, embeddings=embeddings, backend="chroma", reset_index=True)
    logger.info("Chroma index count: %d", chroma_index.count())

    logger.info("Indexing chunks into Pinecone...")
    pinecone_index = index_chunks(chunks=chunks, embeddings=embeddings, backend="pinecone", reset_index=True)
    logger.info("Pinecone index count: %d", pinecone_index.count())

    logger.info("Generating/loading curated gold QA benchmark...")
    qa_path = generate_and_save_gold_qa()
    gold_queries = load_gold_qa(qa_path)

    evaluator = PipelineEvaluator(judge_model_enabled=True)

    section_results: dict[str, dict[str, Any]] = {}

    section1_runner = ChromaGraphRAGRunner(graph=graph, strategy="hybrid")
    section_results["section1_chromadb_graphrag"] = _run_section(
        section_name="section1_chromadb_graphrag",
        runner=section1_runner,
        gold_queries=gold_queries,
        evaluator=evaluator,
    )
    section1_runner.close()

    section2_runner = PineconeGraphRAGRunner(graph=graph, strategy="hybrid")
    section_results["section2_pinecone_graphrag"] = _run_section(
        section_name="section2_pinecone_graphrag",
        runner=section2_runner,
        gold_queries=gold_queries,
        evaluator=evaluator,
    )
    section2_runner.close()

    section3_runner = AgenticGraphRAGRunner(graph=graph, vector_backend="chroma")
    section_results["section3_agentic_langgraph_graphrag"] = _run_section(
        section_name="section3_agentic_langgraph_graphrag",
        runner=section3_runner,
        gold_queries=gold_queries,
        evaluator=evaluator,
    )
    section3_runner.close()

    evaluator.close()

    saved_paths = []
    for section_name, payload in section_results.items():
        saved_paths.append(_save_section_result(section_name, payload))

    comparison_table = _build_comparison_table(section_results)
    comparison_path = EVALUATIONS_DIR / "full_section_comparison.csv"
    comparison_table.to_csv(comparison_path, index=False)
    logger.info("Saved section comparison CSV to %s", comparison_path)

    with open(EVALUATIONS_DIR / "full_section_comparison.json", "w", encoding="utf-8") as file_handle:
        json.dump(section_results, file_handle, indent=2)

    figure_paths = _save_comparison_figures(comparison_table)
    figure_paths.extend(graph_figure_paths)

    logger.info("Run complete. Artifacts:")
    for path in [*saved_paths, comparison_path, *figure_paths]:
        logger.info("  - %s", path)


if __name__ == "__main__":
    main()
