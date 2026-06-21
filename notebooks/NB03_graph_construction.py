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
# # NB03 - Section 2: Pinecone + GraphRAG (Cloud Vector Backend)
#
# This section keeps GraphRAG logic fixed while swapping vector infrastructure from local Chroma
# to managed Pinecone.
#
# ## Why this comparison is important
# If we change retrieval logic and storage at the same time, we cannot isolate what caused
# metric differences. Here we hold chunking, embeddings, graph expansion, prompts, and evaluation
# constant while only changing vector backend.
#
# ## Controlled variables
# - Same ATT&CK object scope and chunking
# - Same embedding model (`qwen3-embedding:4b`)
# - Same graph builder and retriever logic
# - Same benchmark query set
# - Same full metric suite

# %%
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path.cwd().parent))

from src.benchmark_dataset import generate_and_save_gold_qa
from src.chunking import chunk_stix_objects
from src.embeddings import OllamaEmbedder
from src.evaluator import PipelineEvaluator
from src.graph_builder import ThreatKnowledgeGraph
from src.ingestion import MITRECTIIngestor
from src.pinecone_retriever import PineconeRetriever
from src.section_runners import PineconeGraphRAGRunner
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

# %% [markdown]
# ## Step 1 - Pinecone preflight
#
# The notebook reads `PINECONE_API_KEY` from environment variables or `.env` through settings.
# We fail early with a clear message so results remain reproducible and comparable.

# %%
if not (SETTINGS.pinecone_api_key or os.environ.get("PINECONE_API_KEY")):
    raise EnvironmentError(
        "PINECONE_API_KEY is required for Section 2. Set it in your environment before running this notebook."
    )

print("Pinecone key detected.")
print(f"Pinecone index: {SETTINGS.pinecone_index_name}")
print(f"Pinecone namespace: {SETTINGS.pinecone_namespace}")

# %% [markdown]
# ## Step 2 - Build ATT&CK objects, chunks, and graph (same logic as Section 1)

# %%
ingestor = MITRECTIIngestor()
ingestor.ensure_dataset(force_update=False)
objects = ingestor.filter_supported_objects(ingestor.load_objects())
chunks = chunk_stix_objects(objects)

print(f"Objects: {len(objects):,}")
print(f"Chunks: {len(chunks):,}")

graph = ThreatKnowledgeGraph().build(objects)
graph.detect_communities()
print(f"Graph nodes: {graph.graph.number_of_nodes():,}")
print(f"Graph edges: {graph.graph.number_of_edges():,}")

# %% [markdown]
# ## Step 3 - Embed chunks and index into Pinecone
#
# We derive embedding dimension dynamically from the embedder output to avoid model-lock assumptions.

# %%
start = time.time()
with OllamaEmbedder(batch_size=24) as embedder:
    embeddings = embedder.embed_documents([chunk["text"] for chunk in chunks])
    dim = embedder.dimension()

print(f"Embeddings: {len(embeddings):,}, dim={dim}, runtime={time.time() - start:.2f}s")

pinecone = PineconeRetriever(dimension=dim)
pinecone.delete_all()
upserted = pinecone.add_chunks(chunks, embeddings)

print(f"Upserted vectors: {upserted:,}")
print(f"Namespace vector count: {pinecone.count():,}")
print("Pinecone stats:")
print(json.dumps(pinecone.stats(), indent=2)[:1200])

# %% [markdown]
# ## Step 4 - Run benchmark queries using Pinecone GraphRAG runner

# %%
qa_path = generate_and_save_gold_qa()
with open(qa_path, "r", encoding="utf-8") as fh:
    gold_queries = json.load(fh)["queries"]

runner = PineconeGraphRAGRunner(graph=graph, strategy="hybrid")
rows = []
for item in gold_queries:
    begin = time.time()
    output = runner.answer(item["question"])
    elapsed = time.time() - begin

    rows.append(
        {
            "query_id": item["query_id"],
            "query": item["question"],
            "reference_answer": item["reference_answer"],
            "answer": output["answer"],
            "retrieved_ids": output["retrieved_ids"],
            "relevant_ids": item["relevant_ids"],
            "context_text": output["context_text"],
            "latency_seconds": elapsed,
            "judge_scores_runtime": output["judge_scores"],
        }
    )

runner.close()
print(f"Executed {len(rows)} benchmark queries on Pinecone GraphRAG")

# %% [markdown]
# ## Step 5 - Evaluate Section 2 with full metric suite

# %%
evaluator = PipelineEvaluator(judge_model_enabled=True)
results = evaluator.evaluate_dataset(rows, k=SETTINGS.retrieval_k)
evaluator.close()

aggregate_df = pd.DataFrame(
    [
        {
            "metric": metric,
            "mean": stats["mean"],
            "std": stats["std"],
            "min": stats["min"],
            "max": stats["max"],
        }
        for metric, stats in results["aggregate"].items()
    ]
).sort_values("metric")

print("Section 2 aggregate metrics:")
print(aggregate_df.to_string(index=False))

# %% [markdown]
# ## Step 6 - Save evaluation artifacts

# %%
EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

section2_path = EVALUATIONS_DIR / "section2_pinecone_graphrag.json"
with open(section2_path, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)

print(f"Saved Section 2 evaluation: {section2_path}")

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
sns.barplot(data=selected, x="metric", y="mean", ax=ax, palette="mako")
ax.set_title("Section 2 (Pinecone + GraphRAG) Key Metrics")
ax.set_xlabel("")
ax.set_ylabel("Mean score")
ax.set_ylim(0, 1)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

fig_path = OUTPUTS_DIR / "section2_pinecone_key_metrics.png"
fig.savefig(fig_path, dpi=180)
print(f"Saved chart: {fig_path}")

# %% [markdown]
# ## Section 2 summary
# - GraphRAG algorithm stayed fixed while vector backend changed to Pinecone.
# - Metrics are now stored for direct section-to-section comparison.
# - We are ready to evaluate agentic orchestration on top of this retrieval foundation.
#
# Next notebook: **NB04 - Section 3: Agentic GraphRAG with LangGraph**.
