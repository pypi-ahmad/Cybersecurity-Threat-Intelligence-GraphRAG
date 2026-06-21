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
# # NB04 - Section 3: Agentic GraphRAG with LangGraph
#
# This notebook upgrades the fixed GraphRAG pipeline into a stateful agentic workflow.
#
# ## Required workflow implemented
# Query -> Retrieval -> Retrieval Grader -> Graph Traversal -> Context Expansion ->
# Answer Generation -> Hallucination Detection -> Final Response
#
# ## Why agentic GraphRAG?
# A static pipeline can silently fail on weak retrieval contexts. Agentic control adds:
# - quality gating,
# - strategy adaptation,
# - bounded retries,
# - auditable routing traces.
#
# ## Practical design tradeoff
# Agentic flows usually improve robustness, but they can add latency. We explicitly track both
# quality and latency so this tradeoff is measurable in NB05.

# %%
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path.cwd().parent))

from src.agentic_rag import ThreatIntelAssistant
from src.benchmark_dataset import generate_and_save_gold_qa
from src.chroma_retriever import ChromaRetriever
from src.chunking import chunk_stix_objects
from src.embeddings import OllamaEmbedder
from src.evaluator import PipelineEvaluator
from src.graph_builder import ThreatKnowledgeGraph
from src.ingestion import MITRECTIIngestor
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

# %% [markdown]
# ## Step 1 - Prepare graph and Chroma index
#
# We keep Chroma here to isolate orchestration quality from cloud-network variance.

# %%
ingestor = MITRECTIIngestor()
ingestor.ensure_dataset(force_update=False)
objects = ingestor.filter_supported_objects(ingestor.load_objects())
chunks = chunk_stix_objects(objects)

graph = ThreatKnowledgeGraph().build(objects)
graph.detect_communities()
graph.save()

with OllamaEmbedder(batch_size=24) as embedder:
    embeddings = embedder.embed_documents([chunk["text"] for chunk in chunks])

chroma = ChromaRetriever()
chroma.delete_all()
chroma.add_chunks(chunks, embeddings)

print(f"Graph nodes: {graph.graph.number_of_nodes():,}")
print(f"Graph edges: {graph.graph.number_of_edges():,}")
print(f"Chroma vectors: {chroma.count():,}")

# %% [markdown]
# ## Step 2 - Initialize agentic assistant and inspect behavior on representative queries

# %%
assistant = ThreatIntelAssistant(graph=graph, vector_backend="chroma")
print("Agentic assistant initialized.")

sample_queries = [
    "Map phishing-related techniques to MITRE ATT&CK and explain likely actor usage.",
    "Show CVE linkage context and related malware or campaign entities.",
    "Analyze threat actor relationships around APT groups and tool usage.",
]

trace_rows = []
for query in sample_queries:
    start = time.time()
    response = assistant.answer(query)
    elapsed = time.time() - start

    trace_rows.append(
        {
            "query": query,
            "intent": response.intent,
            "strategy": response.strategy,
            "attempts": response.attempts,
            "retrieval_quality": response.retrieval_quality,
            "judge_overall": response.judge_scores.overall_quality if response.judge_scores else 0.0,
            "judge_groundedness": response.judge_scores.groundedness if response.judge_scores else 0.0,
            "latency_seconds": elapsed,
            "trace": " -> ".join(response.trace),
            "answer_preview": response.answer[:180],
        }
    )

trace_df = pd.DataFrame(trace_rows)
print(trace_df.to_string(index=False))

# %% [markdown]
# ## Step 3 - Run full benchmark with agentic pipeline

# %%
qa_path = generate_and_save_gold_qa()
with open(qa_path, "r", encoding="utf-8") as fh:
    gold_queries = json.load(fh)["queries"]

rows = []
for item in gold_queries:
    started = time.time()
    response = assistant.answer(item["question"])
    latency = time.time() - started

    retrieved_ids = [hit.metadata.get("stix_id", hit.hit_id) for hit in response.retrieval.vector_hits]

    rows.append(
        {
            "query_id": item["query_id"],
            "query": item["question"],
            "reference_answer": item["reference_answer"],
            "answer": response.answer,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": item["relevant_ids"],
            "context_text": assistant.graphrag.build_context_text(response.retrieval),
            "strategy": response.strategy,
            "intent": response.intent,
            "attempts": response.attempts,
            "trace": response.trace,
            "retrieval_quality": response.retrieval_quality,
            "latency_seconds": latency,
            "judge_scores_runtime": {
                "groundedness": response.judge_scores.groundedness if response.judge_scores else 0.0,
                "relevance": response.judge_scores.relevance if response.judge_scores else 0.0,
                "completeness": response.judge_scores.completeness if response.judge_scores else 0.0,
                "hallucination_risk": response.judge_scores.hallucination_risk if response.judge_scores else 1.0,
                "overall_quality": response.judge_scores.overall_quality if response.judge_scores else 0.0,
            },
        }
    )

print(f"Section 3 benchmark queries executed: {len(rows)}")

# %% [markdown]
# ## Step 4 - Evaluate full metric suite

# %%
evaluator = PipelineEvaluator(judge_model_enabled=True)
results = evaluator.evaluate_dataset(rows, k=SETTINGS.retrieval_k)
evaluator.close()

aggregate_df = pd.DataFrame(
    [
        {
            "metric": metric,
            "mean": values["mean"],
            "std": values["std"],
            "min": values["min"],
            "max": values["max"],
        }
        for metric, values in results["aggregate"].items()
    ]
).sort_values("metric")

print("Section 3 aggregate metrics:")
print(aggregate_df.to_string(index=False))

# %% [markdown]
# ## Step 5 - Analyze routing/retry diagnostics

# %%
routing_df = pd.DataFrame(rows)
print("Intent distribution:")
print(routing_df["intent"].value_counts().to_string())

print("\nStrategy distribution:")
print(routing_df["strategy"].value_counts().to_string())

print("\nRetry attempts distribution:")
print(routing_df["attempts"].value_counts().sort_index().to_string())

print("\nRetrieval quality summary:")
print(routing_df["retrieval_quality"].describe().to_string())

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.countplot(data=routing_df, x="strategy", ax=axes[0], palette="viridis")
axes[0].set_title("Agentic Final Strategy Distribution")
axes[0].set_xlabel("Final strategy")
axes[0].set_ylabel("Query count")

sns.histplot(data=routing_df, x="attempts", bins=[1, 2, 3, 4], discrete=True, ax=axes[1], color="teal")
axes[1].set_title("Agentic Retry Attempts")
axes[1].set_xlabel("Attempts")
axes[1].set_ylabel("Frequency")

sns.histplot(data=routing_df, x="retrieval_quality", bins=10, ax=axes[2], color="slateblue")
axes[2].set_title("Retrieval Grader Quality Distribution")
axes[2].set_xlabel("Retrieval quality")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 6 - Save Section 3 artifacts

# %%
EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

section3_path = EVALUATIONS_DIR / "section3_agentic_langgraph_graphrag.json"
with open(section3_path, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)

routing_path = OUTPUTS_DIR / "section3_agentic_routing_trace.csv"
routing_df.to_csv(routing_path, index=False)

print(f"Saved Section 3 evaluation: {section3_path}")
print(f"Saved routing trace: {routing_path}")

selected = aggregate_df[
    aggregate_df["metric"].isin(
        [
            f"precision@{SETTINGS.retrieval_k}",
            f"recall@{SETTINGS.retrieval_k}",
            f"f1@{SETTINGS.retrieval_k}",
            "mrr",
            "ndcg",
            "faithfulness",
            "answer_relevancy",
            "judge_overall_quality",
        ]
    )
]

fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(data=selected, x="metric", y="mean", ax=ax, palette="rocket")
ax.set_title("Section 3 (Agentic GraphRAG) Key Metrics")
ax.set_xlabel("")
ax.set_ylabel("Mean score")
ax.set_ylim(0, 1)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

fig_path = OUTPUTS_DIR / "section3_agentic_key_metrics.png"
fig.savefig(fig_path, dpi=180)
print(f"Saved chart: {fig_path}")

assistant.close()

# %% [markdown]
# ## Section 3 summary
# - LangGraph orchestration adds retrieval grading + hallucination gating + bounded retries.
# - Routing traces provide production diagnostics beyond aggregate metrics.
# - Section artifacts are ready for final cross-section interpretation in NB05.
#
# Final notebook: **NB05 - Unified cross-section evaluation and interpretation**.
