# Cybersecurity Threat Intelligence GraphRAG Documentation

Author voice: this document is written as a teach-through implementation handbook from the executed project artifacts.

## Table of Contents

1. Project Purpose
2. System Architecture
3. Data and Graph Model
4. Implemented Sections (1-6)
5. Agentic and Corrective Routing
6. Evaluation Methodology
7. Real Results and Interpretation
8. Unsloth/PEFT/TRL Decision Outcome
9. Practical Deployment Guidance
10. Artifact Index
11. Official References

---

## 1) Project Purpose

I built this project to deliver a complete threat-intelligence assistant that is:

- graph-aware (GraphRAG local + global reasoning)
- backend-flexible (Chroma + Pinecone)
- agentic (LangGraph state-machine workflow)
- multimodal (OCR and vision variants)
- evaluated with retrieval, generation, RAG-quality, and judge metrics

Primary entity classes:

- Threat Actor, Malware, Vulnerability, CVE, Campaign, Tool, Technique, Organization

---

## 2) System Architecture

```mermaid
flowchart TD
    A[MITRE ATT&CK STIX Ingestion] --> B[Chunking + Metadata]
    B --> C[Embedding qwen3-embedding:4b]
    B --> D[Threat Graph + Communities]
    C --> E1[Chroma]
    C --> E2[Pinecone]
    E1 --> F[GraphRAG Retrieval]
    E2 --> F
    D --> F

    F --> G[Agentic LangGraph]
    F --> H[Hybrid Dense+Sparse]
    F --> I[Multimodal OCR]
    F --> J[Multimodal Vision]

    G --> K[granite4.1:8b]
    H --> K
    I --> K
    J --> L[qwen3.5 vision generation]

    K --> M[granite4.1:8b Judge]
    L --> M
    M --> N[Evaluation + Comparison Artifacts]
```

---

## 3) Data and Graph Model

Core implementation files:

- `src/ingestion.py`
- `src/chunking.py`
- `src/graph_builder.py`
- `src/retrieval.py`

Persisted graph artifacts:

- `graphs/cti_graph.gpickle`
- `graphs/cti_graph.communities.json`

Key visuals produced from executed run:

- `outputs/graph_entity_distribution.png`
- `outputs/graph_relationship_distribution.png`

---

## 4) Implemented Sections (1-6)

### Section 1: Chroma + GraphRAG

- Notebook: `notebooks/NB02_chunking_and_embeddings.executed.ipynb`
- Runner path: `src/section_runners.py` -> `ChromaGraphRAGRunner`

### Section 2: Pinecone + GraphRAG

- Notebook: `notebooks/NB03_graph_construction.executed.ipynb`
- Runner path: `src/section_runners.py` -> `PineconeGraphRAGRunner`

### Section 3: Agentic GraphRAG with LangGraph

- Notebook: `notebooks/NB04_vector_store_and_retrieval.executed.ipynb`
- Workflow path: `src/agentic_rag.py`

### Section 4: Hybrid Dense+Sparse GraphRAG

- Notebook: `notebooks/NB06_hybrid_dense_sparse_rag.executed.ipynb`
- Pipeline path: `src/hybrid_dense_sparse_pipeline.py`

### Section 5: Multimodal OCR GraphRAG

- Notebook: `notebooks/NB07_multimodal_threat_intelligence_rag.executed.ipynb`
- OCR path: `src/ocr_glm.py`
- Assistant path: `src/multimodal_rag_pipeline.py`

### Section 6: Vision Multimodal GraphRAG

- Notebook: `notebooks/NB08_vision_multimodal_rag_qwen35.executed.ipynb`
- Vision path: `src/vision_multimodal_rag_pipeline.py`

---

## 5) Agentic and Corrective Routing

Section 3 implements corrective behavior with explicit gates:

- retrieval grading
- strategy retry/escalation
- hallucination/quality validation before finalization

Trace evidence:

- `outputs/section3_agentic_routing_trace.csv`
- rows: `12`
- strategy counts: `hybrid=10`, `global=2`
- attempts: `3 attempts` for 11/12 queries

---

## 6) Evaluation Methodology

Implemented metric groups in `src/evaluator.py`:

- Retrieval: Precision@K, Recall@K, F1@K, MRR, NDCG
- Generation: EM, BLEU, ROUGE-1/2/L, METEOR, BERTScore
- RAG quality: Faithfulness, Context Precision, Context Recall, Answer Relevancy
- LLM judge: groundedness, relevance, completeness, hallucination risk, overall quality

Judge implementation:

- `src/llm.py` -> `GraniteLLMJudge`

---

## 7) Real Results and Interpretation

Ground-truth source tables:

- `evaluations/full_section_comparison.csv`
- `evaluations/missing_techniques_comparison.csv`

### Consolidated Metrics (rounded)

| Section | P@10 | R@10 | F1@10 | MRR | NDCG | Faithfulness | Judge Overall | Mean Latency (s) | P95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| section1_chromadb_graphrag | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1833 | 0.1950 | 31.731 | 36.644 |
| section2_pinecone_graphrag | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1833 | 0.1950 | 30.453 | 35.735 |
| section3_agentic_langgraph_graphrag | 0.0500 | 0.4583 | 0.0896 | 0.1806 | 0.2425 | 0.3000 | 0.3325 | 44.405 | 71.091 |
| section4_hybrid_dense_sparse_graphrag | 0.1000 | 0.9167 | 0.1793 | 0.7917 | 0.7953 | 0.2375 | 0.2367 | 31.019 | 34.705 |
| section5_multimodal_graphrag_ocr | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.2292 | 0.1517 | 29.452 | 33.880 |
| section6_multimodal_vision_qwen35 | 0.1000 | 0.8750 | 0.1780 | 0.3819 | 0.4712 | 0.1542 | 0.1525 | 125.072 | 138.382 |

### What these results show

- Best retrieval ranking quality: Section 4 hybrid.
- Best judged and faithfulness quality: Section 3 agentic.
- Fastest latency profile: Section 5 OCR multimodal.
- Highest latency cost: Section 6 vision multimodal.

Benchmark size note:

- `12` gold queries (`data/processed/gold_qa.json`), so these are reliable for this scope and should be expanded for broader generalization claims.

---

## 8) Unsloth/PEFT/TRL Decision Outcome

Notebook: `notebooks/NB09_unsloth_peft_trl_decision_guide.executed.ipynb`

Outcome for this run:

- Documented decision framework completed.
- No fine-tuning integrated into inference runtime.
- No metric deltas attributable to adapter training in this run.

---

## 9) Practical Deployment Guidance

- Default retrieval-centric deployment: Section 4
- High-assurance quality path: Section 3 (accept latency overhead)
- Low-latency multimodal evidence augmentation: Section 5
- Vision mode: enable selectively for image-heavy analyst questions

---

## 10) Artifact Index

- Evaluations: `evaluations/`
- Plots: `outputs/*_comparison.png`
- Agentic trace: `outputs/section3_agentic_routing_trace.csv`
- Multimodal assets: `outputs/multimodal/`
- Notebooks: `notebooks/*.executed.ipynb`
- Graph store: `graphs/`

---

## 11) Official References

- MITRE ATT&CK data/tools: https://attack.mitre.org/resources/attack-data-and-tools/
- GraphRAG paper: https://arxiv.org/abs/2404.16130
- CRAG paper: https://arxiv.org/abs/2401.15884
- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/quickstart
- Ollama API docs: https://docs.ollama.com/api
- Ollama embed: https://docs.ollama.com/api/embed
- Ollama generate: https://docs.ollama.com/api/generate
- Ollama chat: https://docs.ollama.com/api/chat
- `glm-ocr` model: https://registry.ollama.com/library/glm-ocr
- `qwen3.5` model: https://registry.ollama.com/library/qwen3.5
- Pinecone Python SDK: https://github.com/pinecone-io/python-sdk
- Chroma docs: https://cookbook.chromadb.dev/core/collections
- Ragas faithfulness docs: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness
- PEFT docs: https://huggingface.co/docs/peft
- TRL docs: https://huggingface.co/docs/trl
- Unsloth docs: https://docs.unsloth.ai/

