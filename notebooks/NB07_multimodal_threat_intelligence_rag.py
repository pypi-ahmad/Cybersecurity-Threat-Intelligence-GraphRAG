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
# # NB07 - Multimodal RAG for Threat Intelligence (Text + Visual CTI Assets)
#
# This notebook is a full tutorial for **Multimodal RAG** in cybersecurity.
#
# ## What is this technique?
# Multimodal RAG extends retrieval beyond text by including visual and tabular evidence.
# In this project, multimodal means we retrieve:
# - text chunks from GraphRAG retrieval,
# - generated cybersecurity visuals/tables:
#   - threat actor relationship map,
#   - campaign relationship chart,
#   - CVE linkage table/chart,
#   - MITRE ATT&CK coverage chart,
# - OCR text extracted from generated images via `glm-ocr:latest`.
#
# ## Definition and core concepts
# - Text retrieval: graph-aware chunk retrieval over ATT&CK/STIX-derived content.
# - Asset retrieval: dense+sparse retrieval over multimodal asset metadata.
# - OCR enrichment: extracted image text becomes retrievable evidence.
# - Context composition: text + multimodal evidence fused before generation.
#
# ## Why was this technique developed?
# Cybersecurity analysts do not work from text only. They rely on:
# - relationship graphs,
# - campaign timelines,
# - vulnerability tables,
# - ATT&CK visual summaries.
#
# ## What limitations of traditional RAG does it solve?
# - Text-only RAG can miss structure shown better in visuals and tables.
# - Some CTI evidence is encoded as chart/table layouts, not plain prose.
# - OCR extraction helps recover explicit indicators embedded inside images.

# %% [markdown]
# ## Why multimodal RAG in cybersecurity?
#
# Threat intelligence work is rarely plain text only.
# Analysts routinely use:
# - attack-chain diagrams,
# - actor relationship graphs,
# - vulnerability tables,
# - ATT&CK mapping visuals.
#
# Multimodal RAG helps when answers need:
# - structural relationship explanation,
# - pattern summarization from charts/tables,
# - transparent evidence references to analyst-facing assets.

# %% [markdown]
# ## Architecture Diagram (Multimodal Section)
#
# ```text
# User Query
#    |
#    +--> Text GraphRAG Retriever (local/global/hybrid)
#    |
#    +--> Multimodal Asset Retriever
#           - image/table metadata records
#           - dense + sparse fusion over asset descriptions
#    |
#    +--> Context Composer (Text Evidence + Multimodal Evidence)
#    |
#    +--> Generator (granite4.1:8b)
#    |
#    +--> LLM Judge (granite4.1:8b)
# ```

# %% [markdown]
# ## Architecture diagram explanation
#
# - Text GraphRAG and multimodal asset retrieval run as complementary branches.
# - Multimodal branch retrieves image/table assets using metadata and OCR text.
# - Both branches feed a single context composer for grounded answer generation.
# - `granite4.1:8b` is used for both answer generation and judge scoring.

# %% [markdown]
# ## Workflow Diagram
#
# ```text
# [Build Threat Graph]
#      -> [Generate Visual/Table Assets]
#      -> [Index Asset Metadata]
#      -> [Run Text GraphRAG Retrieval]
#      -> [Run Multimodal Asset Retrieval]
#      -> [Compose Unified Context]
#      -> [Generate Answer + Judge]
#      -> [Evaluate + Save Artifacts]
# ```

# %% [markdown]
# ## Component-by-component breakdown
#
# - `build_multimodal_assets`: generates CTI visuals/tables from graph state.
# - `enrich_assets_with_ocr`: extracts text from image assets via `glm-ocr`.
# - `MultimodalAssetRetriever`: retrieves multimodal assets with dense+sparse fusion.
# - `MultimodalThreatIntelAssistant`: joins text GraphRAG + multimodal evidence.
# - `PipelineEvaluator`: computes retrieval, generation, RAG, and judge metrics.

# %% [markdown]
# ## When should it be used in real-world systems?
#
# Use OCR-enhanced multimodal RAG when:
# - analysts need evidence from figures, maps, and tables,
# - image-contained text matters (IOC lists, CVE table labels),
# - report-style outputs must cite visual artifacts.
#
# Text-only GraphRAG may be sufficient for lightweight Q&A.
# Multimodal is preferred for analyst reporting and evidence-driven investigations.

# %% [markdown]
# ## Advantages and disadvantages
#
# Advantages:
# - richer evidence grounding beyond plain text
# - better support for diagram/table-driven CTI communication
# - OCR lifts text signals from image artifacts into retrievable context
#
# Disadvantages:
# - additional preprocessing and storage for assets
# - longer prompts and potentially higher latency
# - OCR quality sensitivity for complex diagrams

# %% [markdown]
# ## Comparison against standard RAG and other implemented variants
#
# - Standard vector RAG: text-only, faster, no visual evidence.
# - Hybrid GraphRAG (NB06): stronger lexical+semantic retrieval but still text-centric.
# - OCR Multimodal GraphRAG (this notebook): text-centric generation with visual/table evidence support.
# - Vision Multimodal GraphRAG (NB08): adds direct pixel-aware reasoning via a vision model.

# %% [markdown]
# ## Implementation details and design decisions used in this project
#
# - Keep generator/judge fixed to `granite4.1:8b` for cross-section comparability.
# - Use `glm-ocr:latest` to convert visual text into searchable context.
# - Use fusion mode `rrf` for stable multimodal retrieval behavior.
# - Keep this section additive without modifying baseline GraphRAG components.

# %% [markdown]
# ## Tradeoffs
#
# Benefits:
# - richer evidence grounding for analyst workflows
# - explicit references to charts/tables supporting conclusions
#
# Costs:
# - extra preprocessing to build assets
# - additional retrieval pass and longer prompts
# - careful metadata design required to keep multimodal retrieval meaningful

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
from src.multimodal_asset_builder import build_multimodal_assets, multimodal_assets_to_records
from src.multimodal_rag_pipeline import MultimodalThreatIntelAssistant, multimodal_answer_to_dict
from src.multimodal_retriever import MultimodalAssetRetriever, multimodal_hits_to_dict
from src.utils import EVALUATIONS_DIR
from src.workflows import embed_chunks, index_chunks, load_gold_qa, prepare_graph_and_chunks

# %% [markdown]
# ## Step 1 - Prepare graph/chunks and dense text index
#
# We keep the same data preparation path as other sections for fair comparison.

# %%
_, chunks, graph = prepare_graph_and_chunks(force_update=False)
embeddings, embedding_dim, embed_seconds = embed_chunks(chunks)

print(f"Chunks: {len(chunks)} | Embedding dim: {embedding_dim} | Embedding time: {embed_seconds:.2f}s")
print("Graph stats:", graph.stats())

dense_store = index_chunks(
    chunks=chunks,
    embeddings=embeddings,
    backend="chroma",
    reset_index=True,
)

# %% [markdown]
# ## Step 2 - Generate multimodal cybersecurity assets
#
# Assets produced:
# - threat actor relationship graph image
# - campaign relationship chart image
# - CVE linkage table + chart
# - MITRE ATT&CK coverage chart

# %%
assets = build_multimodal_assets(graph=graph)
asset_records = multimodal_assets_to_records(assets)

assets_df = pd.DataFrame(
    [
        {
            "asset_id": asset.asset_id,
            "modality": asset.modality,
            "title": asset.title,
            "file_path": asset.file_path,
            "tags": ", ".join(asset.tags),
        }
        for asset in assets
    ]
)

print(assets_df.to_string(index=False))

# %% [markdown]
# ## Step 3 - Inspect multimodal retrieval behavior
#
# Before full QA runs, we validate that asset retrieval selects relevant visual evidence.

# %%
asset_retriever = MultimodalAssetRetriever(fusion_mode="rrf")
asset_retriever.index(asset_records)

mm_query = "Show CVE linkage evidence and ATT&CK mapping visuals for campaign analysis."
mm_hits = asset_retriever.search(mm_query, top_k=4)

print("Multimodal hits:")
print(pd.DataFrame(multimodal_hits_to_dict(mm_hits))[["asset_id", "title", "modality", "fused_score"]].to_string(index=False))

# %% [markdown]
# ## Step 4 - Run one multimodal assistant query
#
# We now combine text GraphRAG evidence and multimodal evidence in generation context.

# %%
assistant = MultimodalThreatIntelAssistant(
    graph=graph,
    vector_store=dense_store,
    fusion_mode="rrf",
    build_assets_on_init=True,
    enable_ocr=True,
)

sample_question = "Analyze campaign behavior and include CVE linkage evidence with ATT&CK context."
sample_answer = assistant.answer(query=sample_question, strategy="hybrid", top_multimodal_assets=4)
sample_payload = multimodal_answer_to_dict(sample_answer)

print("Strategy:", sample_payload["strategy"])
print("Retrieved text IDs:", len(sample_payload["retrieved_ids"]))
print("Retrieved multimodal assets:", sample_payload["multimodal_asset_ids"])
print("\nAnswer preview:\n")
print(sample_payload["answer"][:1500])

# %% [markdown]
# ## Step 5 - Benchmark evaluation (full required metric suite)
#
# We evaluate:
# - Retrieval metrics
# - Generation metrics
# - RAG quality metrics
# - LLM-as-a-Judge dimensions with granite4.1:8b

# %%
qa_path = generate_and_save_gold_qa()
gold_queries = load_gold_qa(qa_path)
print(f"Benchmark queries: {len(gold_queries)}")

evaluator = PipelineEvaluator(judge_model_enabled=True)
rows = []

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
            "multimodal_asset_ids": payload.get("multimodal_asset_ids", []),
            "judge_scores_runtime": payload.get("judge_scores", {}),
            "retrieval_debug": payload.get("retrieval", {}),
        }
    )

section_eval = evaluator.evaluate_dataset(rows)
section_eval["runtime"] = {
    "section": "section5_multimodal_graphrag_ocr",
    "n_queries": len(rows),
    "mean_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].mean()) if rows else 0.0,
    "p95_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].quantile(0.95)) if rows else 0.0,
    "max_latency_seconds": float(pd.DataFrame(rows)["latency_seconds"].max()) if rows else 0.0,
}

assistant.close()
evaluator.close()

print("Aggregate metric count:", len(section_eval.get("aggregate", {})))

# %% [markdown]
# ## Step 6 - Save multimodal section artifacts

# %%
output_path = EVALUATIONS_DIR / "section5_multimodal_graphrag_ocr.json"
with open(output_path, "w", encoding="utf-8") as fh:
    json.dump(section_eval, fh, indent=2)

print("Saved:", output_path)

# %% [markdown]
# ## Step 7 - Aggregate metric preview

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
# | Multimodal retrieval quality | `<fill with real top asset examples + relevance>` |
# | Retrieval metrics | `<fill precision/recall/F1/MRR/NDCG>` |
# | Generation metrics | `<fill EM/BLEU/ROUGE/METEOR/BERTScore>` |
# | RAG quality metrics | `<fill faithfulness/context precision/context recall/answer relevancy>` |
# | Judge metrics | `<fill groundedness/relevance/completeness/hallucination risk/overall>` |
# | Latency | `<fill mean and p95>` |

# %% [markdown]
# ## Screenshot Checklist (Populate Later)
#
# Capture these for README after execution:
# 1. generated threat-actor relationship graph image
# 2. campaign relationship distribution chart
# 3. CVE linkage table snapshot
# 4. multimodal retrieval hit table for at least one query
# 5. section metric summary table

# %% [markdown]
# ## Limitations and Next Improvements
#
# - This section is OCR-enhanced metadata multimodal, not direct image reasoning.
# - Pixel-level visual grounding is implemented in **NB08** using `qwen3.5` vision models.
# - Asset relevance can still be improved with cross-encoder reranking over text+asset pairs.

# %% [markdown]
# ## Post-run analysis template (Fill After Real Execution)
#
# ### Actual outputs and retrieval quality
# - Include examples where multimodal evidence changed the final answer.
# - Document which assets were retrieved and why they were relevant.
# - Add one failure case where OCR/noise affected retrieval quality.
#
# ### Metric interpretation
# - Interpret Retrieval metrics (Precision@K, Recall@K, F1@K, MRR, NDCG).
# - Interpret Generation metrics (EM, BLEU, ROUGE, METEOR, BERTScore).
# - Interpret RAG quality metrics (faithfulness, context precision/recall, answer relevancy).
# - Interpret judge metrics (groundedness, relevance, completeness, hallucination risk, overall).
#
# ### Latency and quality tradeoff
# - Compare mean/p95 latency to text-only sections.
# - Explain observed quality gains against added multimodal overhead.
#
# ### Lessons learned and practical takeaways
# - Identify when OCR-enhanced multimodal is clearly beneficial.
# - Identify when text-only or hybrid text retrieval remains enough.
#
# ### Final conclusion (based on measured results)
# - Decide whether OCR-multimodal should be default for analyst-facing workflows.

# %% [markdown]
# ## Completion Checklist (Section 5)
# - [x] Multimodal asset generation pipeline added
# - [x] Multimodal dense+sparse retrieval added
# - [x] GraphRAG + multimodal context composition added
# - [x] Full metric and judge evaluation code included
# - [x] Placeholder output structure prepared for later population
