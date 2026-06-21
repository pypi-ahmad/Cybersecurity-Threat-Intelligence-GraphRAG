# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3.12
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NB08 - Vision Multimodal RAG (Qwen3.5 + OCR + GraphRAG)
#
# This notebook is a full tutorial for **Vision Multimodal RAG**.
#
# ## What is this technique?
# Vision multimodal RAG retrieves text and multimodal evidence, then lets a
# vision-capable model reason directly over retrieved images.
#
# ## Definition and core concepts
# - GraphRAG text retrieval for structured CTI context.
# - Multimodal retrieval over visual/table assets plus OCR text.
# - Vision generation for pixel-aware reasoning from selected assets.
# - Judge evaluation with the same model family used in other sections.
#
# ## Why was this technique developed?
# OCR helps recover text from images, but not full visual semantics.
# Vision-capable models are designed to interpret:
# - layout structure,
# - chart geometry,
# - non-text visual cues.
#
# ## What limitations of traditional RAG does it solve?
# - Text-only RAG cannot inspect pixels in diagrams/charts.
# - OCR-only multimodal can miss non-text visual patterns.
# - Vision multimodal adds direct image-grounded reasoning.
#
# This notebook introduces the project's second multimodal implementation:
# - OCR-enhanced multimodal metadata retrieval (`glm-ocr:latest`)
# - vision-grounded answer generation using:
#   - primary model: `qwen3.5:4b`
#   - fallback model: `qwen3.5:9b`
# - judge model: `granite4.1:8b`
#
# This section is distinct from NB07:
# - NB07: metadata/OCR-enriched multimodal context with text generation.
# - NB08: direct image-grounded reasoning via a vision-capable model.

# %% [markdown]
# ## Why a separate vision implementation?
#
# OCR is strong for text extraction from diagrams/charts.
# Vision models add:
# - layout-level interpretation
# - chart/shape understanding
# - visual cross-checking when OCR text is incomplete
#
# For threat intelligence, this helps when assets are not purely textual.

# %% [markdown]
# ## Architecture Diagram
#
# ```text
# Query
#   |
#   +--> GraphRAG text retrieval (local/global/hybrid)
#   |
#   +--> Multimodal asset retrieval (dense+sparse) over:
#          - asset metadata
#          - OCR text from glm-ocr
#   |
#   +--> Vision generation with retrieved images
#          primary: qwen3.5:4b
#          fallback: qwen3.5:9b
#   |
#   +--> LLM Judge (granite4.1:8b)
# ```

# %% [markdown]
# ## Architecture diagram explanation
#
# - Retrieval stage collects both text graph context and multimodal assets.
# - OCR text enriches retrieval quality but is not the only evidence signal.
# - Vision stage sends prompt + selected image files to `qwen3.5`.
# - Fallback routing (`4b` -> `9b`) increases robustness when primary call fails.
# - `granite4.1:8b` provides consistent judge scoring across sections.

# %% [markdown]
# ## Workflow Diagram
#
# ```text
# [Build Graph + Chunks]
#     -> [Build Image/Table Assets]
#     -> [OCR All Image Assets with glm-ocr]
#     -> [Index Asset Records]
#     -> [Retrieve text + multimodal evidence]
#     -> [Vision answer generation]
#     -> [Judge + metric evaluation]
#     -> [Save section artifact]
# ```

# %% [markdown]
# ## Component-by-component breakdown
#
# - `VisionMultimodalThreatIntelAssistant`: orchestrates text retrieval, multimodal retrieval, and vision generation.
# - `OllamaVisionGenerator`: calls vision chat endpoint with primary/fallback routing.
# - `GLMOCRClient`: extracts image text that improves multimodal retrieval context.
# - `PipelineEvaluator`: computes required metric suite and judge outputs.
# - Section artifact writer: persists results for cross-section comparison.

# %% [markdown]
# ## When should it be used in real-world systems?
#
# Use vision multimodal when:
# - analysts need interpretation of charts/maps/diagram structures,
# - OCR alone is insufficient,
# - false grounding risk must be reduced with direct visual evidence.
#
# Prefer OCR-metadata multimodal (NB07) when latency budget is tight.
# Prefer vision multimodal (NB08) when quality on visual evidence is critical.

# %% [markdown]
# ## Advantages and disadvantages
#
# Advantages:
# - direct visual grounding from retrieved assets
# - better support for chart/diagram interpretation
# - improved robustness when OCR misses key cues
#
# Disadvantages:
# - higher latency and compute cost
# - model fallback complexity
# - additional observability requirements for image routing/debugging

# %% [markdown]
# ## Comparison against standard RAG and other implemented variants
#
# - Standard vector RAG: no visual grounding.
# - Hybrid GraphRAG (NB06): stronger textual retrieval, still text generation.
# - OCR Multimodal (NB07): multimodal evidence but text-first generation.
# - Vision Multimodal (this notebook): multimodal evidence with direct image reasoning.
# - Agentic GraphRAG: focuses on control-flow and retrieval correction logic.

# %% [markdown]
# ## Implementation details and design decisions used in this project
#
# - Vision model primary: `qwen3.5:4b`; fallback: `qwen3.5:9b`.
# - OCR model: `glm-ocr:latest` for image text enrichment.
# - Judge model fixed to `granite4.1:8b`.
# - Pipeline remains additive and keeps existing GraphRAG modules unchanged.
# - Placeholder result blocks remain until explicit execution step.

# %% [markdown]
# ## Tradeoffs
#
# Benefits:
# - direct visual grounding
# - more robust for plots/diagrams where OCR alone is insufficient
#
# Costs:
# - higher latency and compute than metadata-only multimodal
# - possible model fallback behavior to larger vision model
# - extra complexity in pipeline observability

# %%
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

import sys

sys.path.append(str(Path.cwd().parent))

from src.benchmark_dataset import generate_and_save_gold_qa
from src.evaluator import PipelineEvaluator
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR
from src.vision_multimodal_rag_pipeline import (
    VisionMultimodalThreatIntelAssistant,
    vision_multimodal_answer_to_dict,
)
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

# %% [markdown]
# ## Step 1 - Prepare data and base dense index

# %%
_, chunks, graph = prepare_graph_and_chunks(force_update=False)
embeddings, embedding_dim, embed_seconds = embed_chunks(chunks)

print(f"Chunks: {len(chunks)}")
print(f"Embedding model: {SETTINGS.embedding_model} | dim={embedding_dim} | time={embed_seconds:.2f}s")

dense_store = index_chunks(
    chunks=chunks,
    embeddings=embeddings,
    backend="chroma",
    reset_index=True,
)

# %% [markdown]
# ## Step 2 - Initialize vision multimodal assistant
#
# Model routing:
# - primary vision model: `qwen3.5:4b`
# - fallback vision model: `qwen3.5:9b`

# %%
assistant = VisionMultimodalThreatIntelAssistant(
    graph=graph,
    vector_store=dense_store,
    fusion_mode="rrf",
    build_assets_on_init=True,
    enable_ocr=True,
)

print("Vision primary model:", SETTINGS.vision_model_primary)
print("Vision fallback model:", SETTINGS.vision_model_fallback)
print("OCR model:", SETTINGS.ocr_model)
print("Judge model:", SETTINGS.judge_model)

# %% [markdown]
# ## Step 3 - Run one representative vision query

# %%
sample_question = "Analyze campaign and CVE evidence from visuals, then map to ATT&CK context."
sample_answer = assistant.answer(query=sample_question, strategy="hybrid", top_multimodal_assets=4)
sample_payload = vision_multimodal_answer_to_dict(sample_answer)

print("Vision model used:", sample_payload["vision_model_used"])
print("Fallback used:", sample_payload["vision_fallback_used"])
print("Multimodal assets:", sample_payload["multimodal_asset_ids"])
print("\nAnswer preview:\n")
print(sample_payload["answer"][:1500])

# %% [markdown]
# ## Step 4 - Evaluate on benchmark with full metric suite
#
# Metrics:
# - Retrieval: Precision@K, Recall@K, F1, MRR, NDCG
# - Generation: EM, BLEU, ROUGE, METEOR, BERTScore
# - RAG quality: Faithfulness, Context Precision, Context Recall, Answer Relevancy
# - Judge: groundedness, relevance, completeness, hallucination risk, overall quality

# %%
qa_path = generate_and_save_gold_qa()
gold_queries = load_gold_qa(qa_path)
print(f"Benchmark questions: {len(gold_queries)}")

evaluator = PipelineEvaluator(judge_model_enabled=True)
rows = []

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
            "multimodal_asset_ids": payload.get("multimodal_asset_ids", []),
            "vision_model_used": payload.get("vision_model_used", ""),
            "vision_fallback_used": payload.get("vision_fallback_used", False),
            "judge_scores_runtime": payload.get("judge_scores", {}),
            "retrieval_debug": payload.get("retrieval", {}),
        }
    )

section_eval = evaluator.evaluate_dataset(rows)
section_eval["runtime"] = {
    "section": "section6_multimodal_vision_qwen35",
    "n_queries": len(rows),
    "mean_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].mean()) if rows else 0.0,
    "p95_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].quantile(0.95)) if rows else 0.0,
    "max_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].max()) if rows else 0.0,
}

assistant.close()
evaluator.close()

print("Aggregate metrics computed:", len(section_eval.get("aggregate", {})))

# %% [markdown]
# ## Step 5 - Save section artifact

# %%
output_path = EVALUATIONS_DIR / "section6_multimodal_vision_qwen35.json"
with open(output_path, "w", encoding="utf-8") as fh:
    json.dump(section_eval, fh, indent=2)

print("Saved:", output_path)

# %% [markdown]
# ## Step 6 - Aggregate metric preview

# %%
aggregate = section_eval.get("aggregate", {})
summary_rows = []
for metric, stats in aggregate.items():
    summary_rows.append({"metric": metric, "mean": stats.get("mean"), "std": stats.get("std")})

summary_df = pd.DataFrame(summary_rows).sort_values("metric")
print(summary_df.to_string(index=False))

# %% [markdown]
# ## Placeholder Results Block (Fill After Real Run)
#
# | Area | Placeholder |
# |---|---|
# | Vision model usage | `<fill primary/fallback frequency>` |
# | Retrieval metrics | `<fill precision/recall/F1/MRR/NDCG>` |
# | Generation metrics | `<fill EM/BLEU/ROUGE/METEOR/BERTScore>` |
# | RAG quality metrics | `<fill faithfulness/context precision/context recall/answer relevancy>` |
# | Judge metrics | `<fill groundedness/relevance/completeness/hallucination risk/overall>` |
# | Latency | `<fill mean and p95>` |

# %% [markdown]
# ## Screenshot Checklist
#
# 1. OCR-enriched image asset sample
# 2. Vision model used/fallback trace sample
# 3. Per-query multimodal evidence sample
# 4. Final section metric table

# %% [markdown]
# ## Post-run analysis template (Fill After Real Execution)
#
# ### Actual outputs and retrieval quality
# - Add examples where vision-based reasoning changed answer quality.
# - Show retrieved assets and explain why they influenced the final answer.
# - Document fallback usage frequency and conditions.
#
# ### Metric interpretation
# - Interpret retrieval metrics and compare against NB06/NB07.
# - Interpret generation quality metrics for visual-evidence-heavy queries.
# - Interpret RAG quality metrics with query-level groundedness observations.
# - Interpret judge metrics and hallucination risk behavior.
#
# ### Latency and quality tradeoff
# - Report mean/p95/max latency and compare to OCR-only multimodal.
# - Quantify quality gains versus added inference cost.
#
# ### Lessons learned and practical takeaways
# - Identify which CTI query classes benefit most from vision models.
# - Identify cases where vision adds complexity with minimal gain.
#
# ### Final conclusion (based on measured results)
# - Decide recommended production policy:
#   - always-on vision,
#   - conditional routing to vision,
#   - OCR-first with vision fallback.

# %% [markdown]
# ## Completion Checklist (Section 6)
# - [x] Vision multimodal RAG pipeline integrated
# - [x] OCR (`glm-ocr`) integrated into asset evidence path
# - [x] Vision fallback logic configured (`qwen3.5:4b` -> `qwen3.5:9b`)
# - [x] Judge fixed to `granite4.1:8b`
# - [x] Full evaluation code present with placeholder outputs
