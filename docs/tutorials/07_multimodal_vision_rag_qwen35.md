# Tutorial 07: Section 6 - Vision Multimodal RAG (`qwen3.5:4b`)

This chapter extends multimodal RAG with direct image-grounded generation.

## What Is This Technique?

Vision Multimodal RAG uses image inputs during answer generation, not only OCR text. The assistant retrieves relevant assets, attaches image files, and calls a vision-capable model.

## Definition and Core Concepts

- Text GraphRAG retrieval for foundational context
- Multimodal asset retrieval for relevant images/tables
- OCR text inclusion for supplemental context
- Vision model call with image payloads
- LLM judge scoring for final quality assessment

## Why Was This Technique Developed?

OCR text can miss layout and structural semantics. Vision models can interpret shapes, arrangement, and visual relationships.

## What Limitation of Traditional RAG Does It Solve?

- inability to reason directly over image evidence

## Architecture Diagram

```mermaid
flowchart TD
    A[Text GraphRAG] --> D[Vision Prompt Context]
    B[Asset Retrieval] --> C[Image Selection]
    C --> D
    D --> E[qwen3.5:4b Vision Generation]
    E --> F[granite4.1:8b Judge]
    E --> G[Fallback qwen3.5:9b if needed]
```

## Workflow Diagram

```mermaid
flowchart LR
    Q[Query] --> T[Text Retrieval]
    Q --> M[Multimodal Retrieval]
    M --> I[Collect Image Paths]
    T --> C[Compose Context]
    I --> C
    C --> V[Vision Model]
    V --> J[Judge]
```

## Component-by-Component Breakdown

- Vision generator and fallback routing: `src/llm.py` (`OllamaVisionGenerator`)
- Vision multimodal assistant: `src/vision_multimodal_rag_pipeline.py`
- Multimodal retrieval and assets: `src/multimodal_retriever.py`, `src/multimodal_asset_builder.py`
- Notebook: `notebooks/NB08_vision_multimodal_rag_qwen35.executed.ipynb`

## Implementation Details and Design Decisions

- Primary vision model is `qwen3.5:4b`.
- Fallback model is `qwen3.5:9b`.
- Context truncation is controlled by `vision_context_max_chars` in `src/settings.py`.
- Only valid image files are attached to vision calls.

## Real Results (Section 6)

Source: `evaluations/section6_multimodal_vision_qwen35.json`

- Precision@10: `0.1000`
- Recall@10: `0.8750`
- F1@10: `0.1780`
- MRR: `0.3819`
- NDCG: `0.4712`
- Faithfulness: `0.1542`
- Judge overall quality: `0.1525`
- Mean latency: `125.072s`
- P95 latency: `138.382s`

## When Should It Be Used?

Use this technique only when direct visual reasoning is required and latency budget is flexible.

## Advantages

- True image-grounded reasoning path
- Fallback model support for robustness

## Disadvantages

- Largest latency cost in this run
- No quality gain over OCR multimodal in this benchmark

## Comparison Against Other Variants

- vs section 5 OCR multimodal: far slower in this run
- vs section 3 agentic: slower and lower judge score in this benchmark
- vs section 4 hybrid: lower retrieval ranking quality for this dataset

## Practical Takeaway from This Run

Use vision multimodal as a targeted mode for image-heavy questions, not as the default path for all CTI queries.

## Official References

- Ollama model card (`qwen3.5`): https://registry.ollama.com/library/qwen3.5
- Ollama chat API with images: https://docs.ollama.com/api/chat

