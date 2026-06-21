# Tutorial 03: Section 2 - Pinecone + GraphRAG

This chapter keeps GraphRAG logic fixed and swaps vector infrastructure from local Chroma to Pinecone.

## What Is This Technique?

Pinecone + GraphRAG is a managed vector-backed GraphRAG pattern where retrieval quality is compared under near-identical logic but different operational backend.

## Why This Technique Was Developed

I use this section to answer a practical engineering question:

- Can I move from local development to managed vector search without redesigning the assistant?

## Limitation Addressed

Local indices are excellent for development but weaker for managed operations at scale (availability, managed infra lifecycle, service-level constraints).

## Architecture Diagram

```mermaid
flowchart TD
    A[Chunk Embeddings] --> B[Pinecone Index]
    C[Threat Graph + Communities] --> D[GraphRAG Retriever]
    B --> D
    D --> E[Context Builder]
    E --> F[granite4.1:8b Generation]
    F --> G[granite4.1:8b Judge]
    G --> H[Evaluation]
```

## Workflow Diagram

```mermaid
flowchart LR
    Q[Query] --> R[Dense Retrieval in Pinecone]
    R --> X[Graph Expansion]
    X --> C[Context Composition]
    C --> A[Answer Generation]
    A --> J[Judge Scoring]
```

## Component Breakdown

- Pinecone client/index ops: `src/pinecone_retriever.py`
- Graph-aware retrieval remains in: `src/retrieval.py`
- Section wrapper: `src/section_runners.py` (`PineconeGraphRAGRunner`)
- Notebook: `notebooks/NB03_graph_construction.executed.ipynb`

## Real Results (Section 2)

Source: `evaluations/section2_pinecone_graphrag.json`

- Precision@10: `0.1000`
- Recall@10: `0.8750`
- F1@10: `0.1780`
- MRR: `0.3819`
- NDCG: `0.4712`
- Faithfulness: `0.1833`
- Judge overall quality: `0.1950`
- Mean latency: `30.453s`
- P95 latency: `35.735s`

## When To Use

- Production environments needing managed vector infrastructure
- Teams requiring hosted index management and operational controls

## Advantages

- Managed vector infra
- Similar quality to section 1 in this run
- Slightly better latency than section 1 in this benchmark

## Disadvantages

- External dependency and API key requirements
- Network/service availability becomes part of runtime risk

## Comparison

- Quality parity with section 1 in this run.
- Useful primarily for operational posture rather than immediate quality gain.

## Design Decisions

- I preserved shared retrieval abstractions so backend swap stays low-risk.
- Evaluation and benchmark inputs were held constant to keep comparison fair.

## Official References

- Pinecone Python SDK docs: https://github.com/pinecone-io/python-sdk
- Pinecone quickstart examples: https://github.com/pinecone-io/python-sdk/tree/main/docs/getting-started

