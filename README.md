# Cybersecurity Threat Intelligence GraphRAG

Production-oriented, tutorial-first Threat Intelligence Assistant built from MITRE ATT&CK STIX data with GraphRAG, hybrid retrieval, multimodal RAG, and agentic workflows.

This repository is documented from the **real executed run artifacts** already present in this project. No placeholder metrics are used in this README.

## What I Built

I implemented and documented six runnable RAG sections plus a decision guide:

1. Section 1: ChromaDB + GraphRAG (local/global/hybrid retrieval)
2. Section 2: Pinecone + GraphRAG
3. Section 3: Agentic GraphRAG with LangGraph routing
4. Section 4: Hybrid RAG (dense + sparse BM25 + graph expansion)
5. Section 5: Multimodal RAG with OCR (`glm-ocr` via Ollama)
6. Section 6: Vision Multimodal RAG (`qwen3.5:4b` with fallback routing)
7. Section 7 (NB09): Unsloth/PEFT/TRL decision guide (docs-only, no forced fine-tuning)

## Model Stack

- Embeddings: `qwen3-embedding:4b` (Ollama)
- Generator: `granite4.1:8b` (Ollama)
- LLM Judge: `granite4.1:8b` (Ollama)
- OCR (multimodal): `glm-ocr:latest` (Ollama)
- Vision (multimodal): `qwen3.5:4b` primary, `qwen3.5:9b` fallback

## Cyber Threat Graph Scope

Canonical entity types used across the pipeline:

- Threat Actor
- Malware
- Vulnerability
- CVE
- Campaign
- Tool
- Technique
- Organization

Capabilities covered:

- MITRE ATT&CK mapping
- Threat actor relationship graph
- Campaign analysis graph
- CVE linkage graph

## End-to-End Architecture

```mermaid
flowchart TD
    A[MITRE ATT&CK STIX Ingestion] --> B[Chunking + Metadata]
    B --> C[Embeddings qwen3-embedding:4b]
    B --> D[Threat Knowledge Graph]
    C --> E1[Chroma Index]
    C --> E2[Pinecone Index]

    E1 --> F[GraphRAG Retrieval]
    E2 --> F
    D --> F

    F --> G[Section 3 Agentic LangGraph Orchestration]
    F --> H[Section 4 Hybrid Dense+Sparse Fusion]
    F --> I[Section 5 Multimodal OCR Fusion]
    F --> J[Section 6 Vision Multimodal Fusion]

    G --> K[Generation granite4.1:8b]
    H --> K
    I --> K
    J --> L[Vision Generation qwen3.5:4b]

    K --> M[LLM Judge granite4.1:8b]
    L --> M
    M --> N[Evaluation Artifacts + Figures]
```

## Real Run Snapshot (Source of Truth)

Source files:

- `evaluations/full_section_comparison.csv`
- `evaluations/missing_techniques_comparison.csv`

| Section | Precision@10 | Recall@10 | F1@10 | MRR | NDCG | Faithfulness | Judge Overall | Mean Latency (s) | P95 Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| section1_chromadb_graphrag | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1833 | 0.1950 | 31.731 | 36.644 |
| section2_pinecone_graphrag | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1833 | 0.1950 | 30.453 | 35.735 |
| section3_agentic_langgraph_graphrag | 0.0500 | 0.4583 | 0.0896 | 0.1806 | 0.2425 | 0.3000 | 0.3325 | 44.405 | 71.091 |
| section4_hybrid_dense_sparse_graphrag | 0.1000 | 0.9167 | 0.1793 | 0.7917 | 0.7953 | 0.2375 | 0.2367 | 31.019 | 34.705 |
| section5_multimodal_graphrag_ocr | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.2292 | 0.1517 | 29.452 | 33.880 |
| section6_multimodal_vision_qwen35 | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1542 | 0.1525 | 125.072 | 138.382 |

### Key Observations

- Best retrieval ranking quality (`MRR`, `NDCG`): **Section 4 hybrid dense+sparse GraphRAG**.
- Best judge-based quality and faithfulness: **Section 3 agentic GraphRAG**.
- Fastest section by latency: **Section 5 multimodal OCR**.
- Most expensive latency profile: **Section 6 vision multimodal**.
- Exact Match is `0.0` across sections for this 12-query benchmark, so interpretation should emphasize semantic metrics (ROUGE/BERTScore/faithfulness/judge) rather than EM alone.

## Agentic Routing (Real Trace)

Source: `outputs/section3_agentic_routing_trace.csv`

- Rows: 12
- Strategy frequency: `hybrid=10`, `global=2`
- Attempt count: `3 attempts=11 queries`, `1 attempt=1 query`
- Retrieval quality mean: `0.8114`

This confirms active corrective branching (retrieval grading + retry loops) in the LangGraph workflow.

## Multimodal Execution Evidence

- OCR cache file: `outputs/multimodal/glm_ocr_cache.json`
  - Entries: `13`
  - Success count: `13`
- CVE linkage table: `outputs/multimodal/multimodal_cve_linkage_table.csv`
  - Rows: `22`

## Notebook Sequence

- `notebooks/NB01_data_exploration.executed.ipynb`
- `notebooks/NB02_chunking_and_embeddings.executed.ipynb`
- `notebooks/NB03_graph_construction.executed.ipynb`
- `notebooks/NB04_vector_store_and_retrieval.executed.ipynb`
- `notebooks/NB05_full_pipeline_evaluation.executed.ipynb`
- `notebooks/NB06_hybrid_dense_sparse_rag.executed.ipynb`
- `notebooks/NB07_multimodal_threat_intelligence_rag.executed.ipynb`
- `notebooks/NB08_vision_multimodal_rag_qwen35.executed.ipynb`
- `notebooks/NB09_unsloth_peft_trl_decision_guide.executed.ipynb`

## Minimal Setup

```bash
cd /home/ahmad/AI/Cybersecurity-Threat-Intelligence-GraphRAG
uv python install 3.12.10
uv venv --python 3.12.10 .venv
source .venv/bin/activate
uv sync
```

Pull required Ollama models:

```bash
ollama pull qwen3-embedding:4b
ollama pull granite4.1:8b
ollama pull glm-ocr:latest
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
```

Environment:

```bash
cp .env.example .env
# set PINECONE_API_KEY for section 2
```

## Run Commands

Full baseline sections:

```bash
source .venv/bin/activate
python scripts/run_full_pipeline.py
```

Missing techniques sections (hybrid + multimodal):

```bash
source .venv/bin/activate
python scripts/run_missing_techniques.py --mode full
```

Notebook execution:

```bash
source .venv/bin/activate
bash scripts/execute_notebooks.sh
```

## Artifact Map

- Evaluation JSON/CSV: `evaluations/`
- Cross-section figures: `outputs/*_comparison.png`
- Section-specific plots: `outputs/section*_key_metrics.png`
- Agentic routing diagnostics: `outputs/section3_agentic_routing_trace.csv`
- Multimodal assets + OCR cache: `outputs/multimodal/`
- Graph artifacts: `graphs/cti_graph.gpickle`, `graphs/cti_graph.communities.json`

## Documentation Set

- Master handbook: `docs/HANDBOOK.md`
- Tutorials: `docs/tutorials/`
- PDF source: `docs/documentation.md`
- PDF export: `docs/documentation.pdf`

## Official References

- MITRE ATT&CK data and tools: https://attack.mitre.org/resources/attack-data-and-tools/
- GraphRAG paper: https://arxiv.org/abs/2404.16130
- Microsoft GraphRAG repository/docs: https://github.com/microsoft/graphrag
- CRAG paper: https://arxiv.org/abs/2401.15884
- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/quickstart
- Ollama API: https://docs.ollama.com/api
- Ollama `/api/embed`: https://docs.ollama.com/api/embed
- Ollama `/api/generate`: https://docs.ollama.com/api/generate
- Ollama `/api/chat`: https://docs.ollama.com/api/chat
- `glm-ocr` model card: https://registry.ollama.com/library/glm-ocr
- `qwen3.5` model card: https://registry.ollama.com/library/qwen3.5
- Pinecone Python SDK: https://github.com/pinecone-io/python-sdk
- Chroma collections docs: https://cookbook.chromadb.dev/core/collections
- Ragas faithfulness metric docs: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness
- PEFT docs: https://huggingface.co/docs/peft
- TRL docs: https://huggingface.co/docs/trl
- Unsloth docs: https://docs.unsloth.ai/

<p align="center">Made with ❤️ by Ahmad Mujtaba</p>
