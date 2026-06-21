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
# # NB05 - Full-System Evaluation, Cross-Section Comparison, and Interpretation
#
# This notebook executes and interprets the complete project across all required sections:
# 1. Section 1 - ChromaDB + GraphRAG
# 2. Section 2 - Pinecone + GraphRAG
# 3. Section 3 - Agentic LangGraph GraphRAG
#
# ## Why a dedicated final notebook?
# - Keeps execution and interpretation aligned with one script entrypoint.
# - Produces one comparison table for portfolio documentation.
# - Forces explicit quality/latency tradeoff analysis instead of single-metric reporting.
#
# ## Methodology reminder
# We compare sections on:
# - Retrieval quality
# - Generation quality
# - RAG grounding quality
# - Judge quality dimensions
# - Runtime latency profile
#
# This notebook is intentionally script-driven (`scripts/run_full_pipeline.py`) so CLI and notebook
# runs produce the same artifacts.

# %%
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path.cwd().parent))

from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

# %% [markdown]
# ## Step 1 - Execute full pipeline script
#
# This script:
# - rebuilds data/chunk/graph/index artifacts,
# - runs all 3 sections,
# - computes all metrics,
# - writes comparison tables and figures.
#
# If you are running this notebook later, ensure:
# - Ollama models are available,
# - Pinecone key is set,
# - environment dependencies are installed.

# %%
command = [sys.executable, "../scripts/run_full_pipeline.py"]
print("Running command:", " ".join(command))

result = subprocess.run(command, cwd=Path.cwd(), check=True, capture_output=True, text=True)
print(result.stdout[-2500:])
if result.stderr:
    print("\n[stderr tail]")
    print(result.stderr[-1500:])

# %% [markdown]
# ## Step 2 - Load generated comparison table

# %%
comparison_csv = EVALUATIONS_DIR / "full_section_comparison.csv"
comparison_df = pd.read_csv(comparison_csv)
print(comparison_df.to_string(index=False))

# %% [markdown]
# ## Step 3 - Retrieval metrics comparison

# %%
retrieval_cols = [
    f"precision@{SETTINGS.retrieval_k}",
    f"recall@{SETTINGS.retrieval_k}",
    f"f1@{SETTINGS.retrieval_k}",
    "mrr",
    "ndcg",
]

retrieval_long = comparison_df.melt(
    id_vars=["section"],
    value_vars=retrieval_cols,
    var_name="metric",
    value_name="score",
)

fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(data=retrieval_long, x="metric", y="score", hue="section", ax=ax)
ax.set_title("Retrieval Metrics Across Sections")
ax.set_ylim(0, 1)
ax.set_xlabel("")
ax.set_ylabel("Score")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 4 - Generation + RAG quality comparison

# %%
quality_cols = [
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
    "judge_overall_quality",
]

quality_long = comparison_df.melt(
    id_vars=["section"],
    value_vars=quality_cols,
    var_name="metric",
    value_name="score",
)

fig, ax = plt.subplots(figsize=(15, 6))
sns.barplot(data=quality_long, x="metric", y="score", hue="section", ax=ax)
ax.set_title("Generation + RAG Quality Metrics Across Sections")
ax.set_ylim(0, 1)
ax.set_xlabel("")
ax.set_ylabel("Score")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 5 - Judge-dimension comparison
#
# Required LLM-as-a-judge dimensions:
# - groundedness
# - relevance
# - completeness
# - hallucination risk
# - overall quality

# %%
judge_cols = [
    "judge_groundedness",
    "judge_relevance",
    "judge_completeness",
    "judge_hallucination_risk",
    "judge_overall_quality",
]

judge_long = comparison_df.melt(
    id_vars=["section"],
    value_vars=judge_cols,
    var_name="metric",
    value_name="score",
)

fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(data=judge_long, x="metric", y="score", hue="section", ax=ax)
ax.set_title("LLM Judge Metrics Across Sections")
ax.set_ylim(0, 1)
ax.set_xlabel("")
ax.set_ylabel("Score")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 6 - Latency comparison
#
# This section is critical for real deployment tradeoffs:
# - stronger orchestration can improve quality,
# - but may increase p95 latency.

# %%
latency_cols = ["mean_latency_seconds", "p95_latency_seconds"]
latency_long = comparison_df.melt(
    id_vars=["section"],
    value_vars=latency_cols,
    var_name="metric",
    value_name="seconds",
)

fig, ax = plt.subplots(figsize=(11, 5))
sns.barplot(data=latency_long, x="section", y="seconds", hue="metric", ax=ax)
ax.set_title("Latency Comparison Across Sections")
ax.set_xlabel("")
ax.set_ylabel("Seconds")
plt.xticks(rotation=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 7 - Inspect per-query diagnostics for agentic section
#
# This helps connect aggregate metrics to actual behavior and trace patterns.

# %%
with open(EVALUATIONS_DIR / "section3_agentic_langgraph_graphrag.json", "r", encoding="utf-8") as fh:
    section3 = json.load(fh)

per_query_df = pd.DataFrame(section3["per_query"])
print("Section 3 per-query sample:")
print(per_query_df.head(8).to_string(index=False))

# %% [markdown]
# ## Step 8 - Interpretation template (fill after real run)
#
# Use this exact structure in README once real numbers are available:
# 1. Best retrieval section and why
# 2. Best groundedness/quality section and why
# 3. Agentic latency cost vs quality gain
# 4. Recommendation for production default + fallback strategy
#
# Note: keep this notebook honest. Do not report placeholder values as real metrics.

# %%
print("Final comparison table:")
print(comparison_df.to_string(index=False))

print("\nSaved figure artifacts:")
for path in sorted(OUTPUTS_DIR.glob("*.png")):
    print(" -", path)

# %% [markdown]
# ## Project completion checklist
# - [x] Section 1 implemented: ChromaDB + GraphRAG
# - [x] Section 2 implemented: Pinecone + GraphRAG
# - [x] Section 3 implemented: Agentic GraphRAG with LangGraph
# - [x] Full retrieval/generation/RAG/judge metric suite integrated
# - [x] Script-driven reproducible execution path defined
# - [x] Comparison artifacts and interpretation workflow prepared
