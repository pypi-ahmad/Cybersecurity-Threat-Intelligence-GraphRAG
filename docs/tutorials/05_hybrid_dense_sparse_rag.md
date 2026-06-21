# Tutorial 05: Section 4 - Hybrid RAG (Dense + Sparse + Graph)

This chapter covers the additive hybrid retriever that fuses dense and sparse signals before graph expansion.

## What Is This Technique?

Hybrid RAG combines:

- dense semantic retrieval (embedding similarity)
- sparse lexical retrieval (BM25)
- rank/score fusion
- graph-aware expansion of fused seeds

## Definition and Core Concepts

- Dense retrieval captures semantic similarity.
- Sparse retrieval captures exact lexical indicators (e.g., `CVE-*`, `Txxxx`, actor aliases).
- Fusion merges both ranked lists into one robust candidate set.
- Graph expansion adds relational context around top evidence.

## Why Was This Technique Developed?

In CTI, exact identifiers carry critical meaning. Pure dense retrieval can miss rare but exact strings. Hybrid retrieval improves reliability for indicator-heavy queries.

## What Limitation of Traditional RAG Does It Solve?

- Weak exact-token sensitivity
- Lower rank quality for identifier-centric questions

## Architecture Diagram

```mermaid
flowchart TD
    Q[Query] --> D1[Dense Retrieval]
    Q --> D2[Sparse BM25 Retrieval]
    D1 --> F[Fusion RRF / Linear]
    D2 --> F
    F --> G[Graph Neighborhood Expansion]
    G --> C[Context Builder]
    C --> A[granite4.1:8b Answer]
    A --> J[granite4.1:8b Judge]
```

## Workflow Diagram

```mermaid
flowchart LR
    Q[Question] --> E[Embed Query]
    E --> V[Vector Top-K]
    Q --> S[BM25 Top-K]
    V --> R[Fuse Rankings]
    S --> R
    R --> X[Expand in Threat Graph]
    X --> P[Prompt Context]
    P --> O[Generate + Judge]
```

## Component-by-Component Breakdown

- Sparse retriever: `src/sparse_retriever_bm25.py` (`BM25SparseRetriever`)
- Fusion methods: `src/dense_sparse_fusion.py` (`reciprocal_rank_fusion`, `linear_score_fusion`)
- Hybrid pipeline: `src/hybrid_dense_sparse_pipeline.py`
- Notebook: `notebooks/NB06_hybrid_dense_sparse_rag.executed.ipynb`

## Implementation Details and Design Decisions

- BM25 parameters: `k1=1.5`, `b=0.75` (default in retriever constructor).
- Default fusion mode: `rrf`.
- Local + global graph context can both be included in hybrid mode.
- I keep sparse indexing dependency-free for reproducible local execution.

## Real Results (Section 4)

Source: `evaluations/section4_hybrid_dense_sparse_graphrag.json`

- Precision@10: `0.1000`
- Recall@10: `0.9167` (best recall)
- F1@10: `0.1793`
- MRR: `0.7917` (best)
- NDCG: `0.7953` (best)
- Faithfulness: `0.2375`
- Judge overall quality: `0.2367`
- Mean latency: `31.019s`
- P95 latency: `34.705s`

## When Should It Be Used?

Use hybrid retrieval when:

- questions contain many exact indicators
- ranking quality matters strongly
- you need balanced semantic + lexical behavior

## Advantages

- Best ranking quality in this run
- Strong exact-token robustness
- Moderate latency profile

## Disadvantages

- More moving parts than dense-only retrieval
- Requires fusion tuning (weights/method)

## Comparison Against Other Implemented Variants

- vs Section 1/2: substantially better MRR/NDCG
- vs Section 3: better ranking metrics, lower judge overall quality
- vs Sections 5/6: better retrieval ranking; multimodal variants serve different evidence needs

## Practical Takeaway from This Run

Hybrid retrieval is the best default retrieval stage for this dataset when your priority is evidence ranking quality under realistic CTI identifier usage.

## Official References

- BM25 background: https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- RRF paper: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

