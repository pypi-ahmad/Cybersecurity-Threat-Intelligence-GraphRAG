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
# # NB02 - Section 1: ChromaDB + GraphRAG (Local, Global, and Hybrid Retrieval)
#
# This notebook implements Section 1 of the project with a fully local retrieval stack.
#
# ## Section objective
# Build and evaluate a GraphRAG threat-intelligence assistant using:
# - **Embeddings**: `qwen3-embedding:4b`
# - **Generator**: `granite4.1:8b`
# - **Judge**: `granite4.1:8b`
# - **Vector backend**: ChromaDB
#
# ## Why Chroma first?
# Chroma is ideal for local iteration and educational workflows:
# - no cloud dependency,
# - deterministic local persistence,
# - fast experimentation loop.
#
# ## Why still graph-aware at baseline?
# In threat intelligence, many practical questions are multi-hop
# (actor -> tool -> technique -> campaign -> CVE). A pure vector baseline is useful for ablation,
# but the production target in this project is GraphRAG behavior from day one.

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

from src.benchmark_dataset import generate_and_save_gold_qa
from src.chroma_retriever import ChromaRetriever
from src.chunking import chunk_stix_objects
from src.embeddings import OllamaEmbedder
from src.evaluator import PipelineEvaluator
from src.graph_builder import ThreatKnowledgeGraph
from src.ingestion import MITRECTIIngestor
from src.retrieval import GraphRAGRetriever
from src.section_runners import ChromaGraphRAGRunner
from src.settings import SETTINGS
from src.utils import EVALUATIONS_DIR, OUTPUTS_DIR

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

# %% [markdown]
# ## Step 1 - Load ATT&CK data and create chunk corpus
#
# ### Chunking strategy used
# - Character-based windowing with overlap.
# - Metadata-rich chunks (entity type, ATT&CK IDs, CVEs, source domains).
#
# ### Why this strategy
# - Fast and deterministic.
# - Keeps chunk-size control tight.
# - Good first production baseline before LLM/semantic chunking complexity.

# %%
ingestor = MITRECTIIngestor()
ingestor.ensure_dataset(force_update=False)
objects = ingestor.filter_supported_objects(ingestor.load_objects())
chunks = chunk_stix_objects(objects)

print(f"Supported objects: {len(objects):,}")
print(f"Chunk count: {len(chunks):,}")
print(f"Configured domains: {SETTINGS.attack_domain_list}")

# %% [markdown]
# ## Step 2 - Build graph and global community summaries
#
# GraphRAG retrieval here will use:
# - local neighborhood expansion around vector hits,
# - global community summaries for broad thematic grounding.

# %%
graph = ThreatKnowledgeGraph().build(objects)
communities = graph.detect_communities()
graph.save()

print(f"Graph nodes: {graph.graph.number_of_nodes():,}")
print(f"Graph edges: {graph.graph.number_of_edges():,}")
print(f"Communities: {len(communities):,}")

# %% [markdown]
# ## Step 3 - Generate chunk embeddings (`qwen3-embedding:4b`)
#
# The embedding step is usually the heaviest preprocessing stage.
# In production runs, cache embeddings on disk to avoid re-embedding unchanged chunks.

# %%
started = time.time()
with OllamaEmbedder(batch_size=24) as embedder:
    embeddings = embedder.embed_documents([chunk["text"] for chunk in chunks])
    embedding_dim = embedder.dimension()

embedding_seconds = time.time() - started
print(f"Embeddings generated: {len(embeddings):,}")
print(f"Embedding dimension: {embedding_dim}")
print(f"Embedding runtime: {embedding_seconds:.2f} seconds")

# %% [markdown]
# ## Step 4 - Index chunks in ChromaDB
#
# We reset collection state to keep this notebook fully reproducible.

# %%
chroma = ChromaRetriever()
chroma.delete_all()
indexed = chroma.add_chunks(chunks, embeddings)

print(f"Indexed chunks in ChromaDB: {indexed:,}")
print(f"Collection count: {chroma.count():,}")

# %% [markdown]
# ## Step 5 - Local vs global vs hybrid retrieval demonstration
#
# Use this qualitative preview to understand strategy behavior:
# - **Local**: strong for focused entity-neighborhood questions.
# - **Global**: strong for broad campaign-level narratives.
# - **Hybrid**: practical default for mixed-intent analyst queries.

# %%
retriever = GraphRAGRetriever(vector_store=chroma, graph=graph)

sample_query = "How do threat actors use phishing techniques and what campaign context is relevant?"
local_bundle = retriever.search_local(sample_query, top_k=8)
global_bundle = retriever.search_global(sample_query, top_communities=3)
hybrid_bundle = retriever.search_hybrid(sample_query, top_k=8, top_communities=2)

print("Local vector hits:", len(local_bundle.vector_hits))
print("Local graph nodes:", len(local_bundle.graph_context.nodes))
print("Global communities:", len(global_bundle.global_context))
print("Hybrid vector hits:", len(hybrid_bundle.vector_hits))
print("Hybrid global communities:", len(hybrid_bundle.global_context))

print("\nHybrid context preview:\n")
print(retriever.build_context_text(hybrid_bundle)[:1400])

# %% [markdown]
# ## Step 6 - Build benchmark query set and run Section 1 pipeline
#
# Benchmark set is generated from ATT&CK entities (no fabricated dataset rows).
# We evaluate on all queries for this section.

# %%
qa_path = generate_and_save_gold_qa()
with open(qa_path, "r", encoding="utf-8") as fh:
    qa_payload = json.load(fh)

gold_queries = qa_payload["queries"]
print(f"Gold QA queries: {len(gold_queries)}")

runner = ChromaGraphRAGRunner(graph=graph, strategy="hybrid")
rows = []
for item in gold_queries:
    start = time.time()
    output = runner.answer(item["question"])
    latency = time.time() - start

    rows.append(
        {
            "query_id": item["query_id"],
            "query": item["question"],
            "reference_answer": item["reference_answer"],
            "answer": output["answer"],
            "retrieved_ids": output["retrieved_ids"],
            "relevant_ids": item["relevant_ids"],
            "context_text": output["context_text"],
            "latency_seconds": latency,
            "judge_scores_runtime": output["judge_scores"],
        }
    )

runner.close()
print(f"Section 1 query runs: {len(rows)}")

# %% [markdown]
# ## Step 7 - Evaluate full metric suite
#
# Metrics computed here:
# - Retrieval: Precision@K, Recall@K, F1, MRR, NDCG
# - Generation: EM, BLEU, ROUGE, METEOR, BERTScore
# - RAG quality: Faithfulness, Context Precision, Context Recall, Answer Relevancy
# - LLM-as-a-Judge: groundedness, relevance, completeness, hallucination risk, overall quality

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

print("Section 1 aggregate metrics:")
print(aggregate_df.to_string(index=False))

# %% [markdown]
# ## Step 8 - Save section artifacts
#
# These artifacts feed NB05 cross-section comparison and README visuals.

# %%
EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

section1_path = EVALUATIONS_DIR / "section1_chromadb_graphrag.json"
with open(section1_path, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)

print(f"Saved Section 1 evaluation: {section1_path}")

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
sns.barplot(data=selected, x="metric", y="mean", ax=ax, palette="crest")
ax.set_title("Section 1 (ChromaDB + GraphRAG) Key Metrics")
ax.set_xlabel("")
ax.set_ylabel("Mean score")
ax.set_ylim(0, 1)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

fig_path = OUTPUTS_DIR / "section1_chromadb_key_metrics.png"
fig.savefig(fig_path, dpi=180)
print(f"Saved chart: {fig_path}")

# %% [markdown]
# ## Section 1 summary
# - We built a local GraphRAG stack with Chroma + ATT&CK graph context.
# - Retrieval supports local, global, and hybrid strategies.
# - Full evaluation outputs are now persisted for section comparison.
#
# Next notebook: **NB03 - Section 2: Pinecone + GraphRAG**.
