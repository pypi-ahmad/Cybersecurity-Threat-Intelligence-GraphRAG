# Tutorial 04: Section 3 - Agentic GraphRAG with LangGraph

This chapter implements the state-machine assistant with corrective branching.

## What Is This Technique?

Agentic RAG is a workflow where retrieval, grading, retries, and answer validation are explicit states with conditional transitions.

In this repository, I implement it using `LangGraph` and a typed `RAGState`.

## Why This Technique Was Developed

Traditional one-shot RAG cannot adapt when retrieval quality is weak or answer risk is high. Agentic RAG adds control flow:

- detect weak retrieval
- switch strategy
- retry generation
- finalize only when acceptable

## What Limitation of Traditional RAG It Solves

- no native retry strategy
- no explicit quality gate before final answer
- weak observability of intermediate reasoning path

## Architecture Diagram

```mermaid
flowchart TD
    A[Query Analyzer] --> B[Retriever]
    B --> C[Retrieval Grader]
    C -->|low quality| D[Retry Retrieval]
    D --> B
    C -->|acceptable| E[Graph Traversal]
    E --> F[Context Expansion]
    F --> G[Answer Generation]
    G --> H[Hallucination Detection]
    H -->|risky| I[Retry Generation]
    I --> B
    H -->|acceptable| J[Final Response]
```

## Workflow Diagram (LangGraph)

```mermaid
sequenceDiagram
    participant U as User
    participant W as LangGraph Workflow
    participant R as GraphRAG Retriever
    participant L as granite4.1:8b
    participant J as granite4.1:8b Judge

    U->>W: Query
    W->>R: Retrieve context
    W->>W: Grade retrieval quality
    alt Quality low
      W->>R: Retry with next strategy
    end
    W->>L: Generate answer
    W->>J: Judge answer
    alt Judge fails threshold
      W->>R: Retry loop
    else Acceptable
      W-->>U: Final answer
    end
```

## Component-by-Component Breakdown

- State graph construction: `src/agentic_rag.py` (`_build_workflow`)
- Retrieval grading node: `_node_retrieval_grader`
- Corrective retrieval routing: `_route_after_retrieval_grader`
- Hallucination/quality routing: `_route_after_hallucination_detection`
- Section wrapper: `src/section_runners.py` (`AgenticGraphRAGRunner`)

## CRAG-Style Corrective Behavior in This Code

- Retrieval quality score is computed from hit scores, coverage, and graph/global bonuses.
- If quality is below threshold (`0.45`) and attempts remain, strategy escalates.
- Judge thresholds enforce groundedness and hallucination-risk constraints before finalize.

This is the practical CRAG behavior I audited in the run trace.

## Real Results (Section 3)

Source: `evaluations/section3_agentic_langgraph_graphrag.json`

- Precision@10: `0.0500`
- Recall@10: `0.4583`
- F1@10: `0.0896`
- MRR: `0.1806`
- NDCG: `0.2425`
- Faithfulness: `0.3000` (best among sections)
- Judge overall quality: `0.3325` (best among sections)
- Mean latency: `44.405s`
- P95 latency: `71.091s`

Routing evidence (`outputs/section3_agentic_routing_trace.csv`):

- `hybrid=10`, `global=2`
- `attempt=3` for 11/12 queries

## When To Use

- High-stakes QA where answer quality gates are more important than minimal latency
- Systems requiring explicit audit traces of retrieval/generation decisions

## Advantages

- Strongest judged quality in this run
- Explicit retry and control flow
- Good observability via trace logs

## Disadvantages

- Higher latency and p95 tail
- More configuration complexity (thresholds, retry limits)

## Comparison vs Standard RAG and Other Variants

- Better quality gating than standard one-shot RAG
- Lower ranking metrics than section 4 hybrid in this run
- Higher latency than sections 1/2/4/5

## Design Decisions

- I used deterministic temperature (`0.0`) for generation and judging.
- I implemented bounded attempts (`max_attempts`) to prevent unbounded loops.
- I preserved strategy escalation order (`local -> hybrid -> global` via helper).

## Official References

- LangGraph quickstart and state graph patterns: https://docs.langchain.com/oss/python/langgraph/quickstart
- CRAG paper: https://arxiv.org/abs/2401.15884

