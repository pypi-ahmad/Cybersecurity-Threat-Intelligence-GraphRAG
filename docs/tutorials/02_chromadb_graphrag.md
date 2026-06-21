# Tutorial 02: Section 1 - ChromaDB + GraphRAG

This chapter is the baseline GraphRAG implementation using a local Chroma index.

## What Is This Technique?

ChromaDB + GraphRAG combines:

- dense vector retrieval over chunk embeddings
- graph expansion over connected CTI entities
- optional global community summary context

## Why It Exists

I use this as the first production-capable baseline because it is local, reproducible, and easy to iterate.

## What Limitation of Traditional RAG It Solves

Traditional vector-only retrieval can miss relationship context. Graph expansion recovers nearby connected entities and edges.

## Architecture Diagram

```mermaid
flowchart TD
    A[Chunks] --> B[Embedding qwen3-embedding:4b]
    B --> C[Chroma Collection]
    D[Threat Graph] --> E[GraphRAG Retriever]
    C --> E
    E --> F[Context Builder]
    F --> G[Granite Generator]
    G --> H[Granite Judge]
    H --> I[Evaluation]
```

## Workflow Diagram

```mermaid
sequenceDiagram
    participant U as User Query
    participant R as GraphRAGRetriever
    participant C as ChromaRetriever
    participant G as Threat Graph
    participant L as granite4.1:8b

    U->>R: Ask CTI question
    R->>C: Dense vector retrieval
    R->>G: Local/global graph expansion
    R->>R: Build evidence context
    R->>L: Generate answer
    L-->>R: Answer
```

## Component Breakdown

- Chroma backend: `src/chroma_retriever.py`
- Graph-aware retrieval: `src/retrieval.py`
- Section wrapper: `src/section_runners.py` (`ChromaGraphRAGRunner`)
- Notebook: `notebooks/NB02_chunking_and_embeddings.executed.ipynb`

## Real Results (Section 1)

Source: `evaluations/section1_chromadb_graphrag.json`

- Precision@10: `0.1000`
- Recall@10: `0.8750`
- F1@10: `0.1780`
- MRR: `0.3819`
- NDCG: `0.4712`
- Faithfulness: `0.1833`
- Judge overall quality: `0.1950`
- Mean latency: `31.731s`
- P95 latency: `36.644s`

## When To Use

- Local development
- Fast iteration
- Controlled on-prem experimentation

## Advantages

- No managed vector dependency
- Straightforward setup and debugging
- Good baseline recall

## Disadvantages

- Lower operational scalability than managed services
- Requires local storage and lifecycle management

## Comparison vs Standard RAG and Other Variants

- Better than standard vector-only RAG on relationship grounding.
- Lower judged quality than agentic section in this run.
- Lower ranking quality than hybrid dense+sparse section.

## Design Decisions

- Keep the retrieval interface backend-agnostic so Chroma and Pinecone can be compared fairly.
- Use identical benchmark/evaluator pipeline across sections.

## Official References

- Chroma collections docs: https://cookbook.chromadb.dev/core/collections
- GraphRAG paper: https://arxiv.org/abs/2404.16130

