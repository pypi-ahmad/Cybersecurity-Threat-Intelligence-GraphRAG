# Tutorial 06: Section 5 - Multimodal RAG with OCR (`glm-ocr`)

This chapter adds OCR-aware multimodal evidence to the text GraphRAG pipeline.

## What Is This Technique?

Multimodal OCR RAG augments text retrieval with generated visual/table CTI assets and OCR-extracted text so the model can reason with both narrative and visual evidence.

## Definition and Core Concepts

- Text retrieval: GraphRAG over chunk corpus.
- Asset generation: threat maps, campaign relationship visuals, CVE linkage tables.
- OCR enrichment: extract text from image assets via `glm-ocr`.
- Multimodal retrieval: dense+sparse retrieval over asset metadata/content.

## Why Was This Technique Developed?

Many CTI workflows rely on screenshots, diagrams, and tables. Pure text RAG ignores those artifacts.

## What Limitation of Traditional RAG Does It Solve?

- Visual evidence blind spot
- Loss of tabular/diagram context from analyst-facing outputs

## Architecture Diagram

```mermaid
flowchart TD
    A[Text GraphRAG Retrieval] --> C[Combined Context]
    B[Multimodal Asset Builder] --> D[OCR Enrichment glm-ocr]
    D --> E[Multimodal Dense+Sparse Retrieval]
    E --> C
    C --> F[granite4.1:8b Generation]
    F --> G[granite4.1:8b Judge]
```

## Workflow Diagram

```mermaid
flowchart LR
    Q[Query] --> T[Text GraphRAG]
    Q --> M[Asset Retriever]
    M --> O[OCR Text + Metadata]
    T --> C[Context Merge]
    O --> C
    C --> A[Answer]
    A --> J[Judge]
```

## Component-by-Component Breakdown

- Asset build and export: `src/multimodal_asset_builder.py`
- OCR client: `src/ocr_glm.py` (`GLMOCRClient`)
- Asset retrieval: `src/multimodal_retriever.py`
- End-to-end assistant: `src/multimodal_rag_pipeline.py`
- Notebook: `notebooks/NB07_multimodal_threat_intelligence_rag.executed.ipynb`

## Implementation Details and Design Decisions

- OCR command path uses `ollama run glm-ocr:latest`.
- OCR cache is persisted at `outputs/multimodal/glm_ocr_cache.json`.
- OCR can be toggled by `enable_ocr` in assistant initialization.
- Multimodal retrieval uses the same fusion options (`rrf` or `linear`).

## Real Run Evidence

- OCR cache entries: `13`
- OCR success count: `13`
- CVE linkage table rows: `22`

Artifacts:

- `outputs/multimodal/glm_ocr_cache.json`
- `outputs/multimodal/multimodal_cve_linkage_table.csv`
- `outputs/multimodal/multimodal_threat_actor_relationship_graph.png`
- `outputs/multimodal/multimodal_campaign_relationship_distribution.png`

## Real Results (Section 5)

Source: `evaluations/section5_multimodal_graphrag_ocr.json`

- Precision@10: `0.1000`
- Recall@10: `0.8750`
- F1@10: `0.1780`
- MRR: `0.3819`
- NDCG: `0.4712`
- Faithfulness: `0.2292`
- Judge overall quality: `0.1517`
- Mean latency: `29.452s` (fastest)
- P95 latency: `33.880s` (fastest)

## When Should It Be Used?

Use OCR multimodal RAG when:

- visual/table CTI artifacts are core evidence
- you need low-latency multimodal augmentation without full vision reasoning on every query

## Advantages

- Adds visual/table evidence channel
- Keeps latency relatively low in this run
- OCR cache reduces repeated extraction cost

## Disadvantages

- OCR quality is model/input dependent
- Not full visual reasoning; mostly text extracted from visuals

## Comparison Against Other Variants

- vs text-only sections: adds multimodal evidence channel
- vs section 6 vision: much lower latency
- vs section 4 hybrid: weaker ranking quality, different objective

## Practical Takeaway from This Run

If you need multimodal context with manageable latency, OCR-first multimodal RAG is a strong intermediate step before full vision reasoning.

## Official References

- `glm-ocr` model card and usage: https://registry.ollama.com/library/glm-ocr
- Ollama CLI docs: https://docs.ollama.com/cli
- Ollama chat/generate API docs: https://docs.ollama.com/api

