# Threat Intelligence GraphRAG Handbook

I wrote this handbook to teach the exact implementation that exists in this repository, using the executed artifacts as ground truth.

## 1) How to Use This Handbook

- If you are new: read in order from NB01 to NB09.
- If you are implementing in production: jump to Sections 7, 8, and 10.
- If you are comparing RAG variants: jump to Sections 9 and 11.

This handbook is synchronized with:

- Executed notebooks in `notebooks/*.executed.ipynb`
- Evaluations in `evaluations/*.csv` and `evaluations/*.json`
- Run outputs in `outputs/`

## 2) Project Ground Truth

### Dataset

- Source: local MITRE CTI STIX repository at `data/raw/mitre-cti`
- Active ATT&CK domains: enterprise, mobile, ICS (configured in `src/settings.py`)

### Core Models

- Embedding model: `qwen3-embedding:4b`
- Generator model: `granite4.1:8b`
- Judge model: `granite4.1:8b`
- OCR model: `glm-ocr:latest`
- Vision models: `qwen3.5:4b` with fallback `qwen3.5:9b`

Model configuration is centralized in `src/settings.py`.

### Canonical CTI Entity Schema

Entity set in this project:

- Threat Actor
- Malware
- Vulnerability
- CVE
- Campaign
- Tool
- Technique
- Organization

Graph build logic is implemented in `src/graph_builder.py` (`ThreatKnowledgeGraph`).

## 3) Why GraphRAG for Threat Intelligence

Traditional vector RAG helps with local fact lookup, but CTI questions are often relational:

- Which actor uses which tool and malware in which campaign?
- How does one CVE connect to ATT&CK techniques and impacted organizations?
- What are corpus-level campaign themes?

GraphRAG solves this by combining:

- local neighborhood traversal over entity relationships
- global community summaries over the entire graph

Implementation entrypoints:

- retrieval core: `src/retrieval.py` (`GraphRAGRetriever`)
- graph: `src/graph_builder.py`
- section runners: `src/section_runners.py`

## 4) End-to-End Pipeline Walkthrough (NB01-NB05)

### NB01: Foundations and graph construction

I load and normalize ATT&CK STIX objects, map to canonical entity classes, and build a directed threat graph.

Code references:

- ingestion: `src/ingestion.py` (`MITRECTIIngestor`)
- canonical mapping helpers: `src/utils.py`
- graph creation: `src/graph_builder.py`

### NB02: Chroma + GraphRAG

I create chunked text, embed with Ollama, index in Chroma, and run local/global/hybrid graph-aware retrieval.

Code references:

- chunking: `src/chunking.py`
- embeddings: `src/embeddings.py` (`OllamaEmbedder`)
- Chroma index/query: `src/chroma_retriever.py`

### NB03: Pinecone + GraphRAG

I reuse the same retrieval logic and swap backend to Pinecone for managed vector infrastructure.

Code references:

- Pinecone client and index flow: `src/pinecone_retriever.py`

### NB04: Agentic GraphRAG with LangGraph

I implement state-based routing:

- query analysis -> retrieval -> retrieval grading
- retry when retrieval quality is low
- graph traversal -> context expansion -> generation
- judge-based hallucination gate -> retry/finalize

Code references:

- workflow graph: `src/agentic_rag.py` (`ThreatIntelAssistant._build_workflow`)
- routing conditions: `_route_after_retrieval_grader`, `_route_after_hallucination_detection`

### NB05: Cross-section evaluation and interpretation

I aggregate section metrics and plot comparisons.

Code references:

- evaluation pipeline: `src/evaluator.py` (`PipelineEvaluator`)
- orchestration script: `scripts/run_full_pipeline.py`

## 5) Additive Techniques (NB06-NB09)

### NB06: Hybrid RAG (Dense + Sparse + Graph)

What it is:

- Dense semantic retrieval + sparse BM25 lexical retrieval, fused before graph expansion.

Why it exists:

- Threat intelligence has critical exact tokens (`CVE-*`, ATT&CK IDs, actor aliases) that pure dense retrieval can underweight.

How it appears in code:

- sparse BM25 retriever: `src/sparse_retriever_bm25.py`
- fusion (RRF/linear): `src/dense_sparse_fusion.py`
- end-to-end hybrid runner: `src/hybrid_dense_sparse_pipeline.py`

### NB07: Multimodal RAG with OCR

What it is:

- Text GraphRAG + multimodal threat artifacts (plots/tables) + OCR-enriched metadata.

Why it exists:

- Analysts often reason from visual evidence (campaign graph plots, CVE tables, ATT&CK coverage visuals).

How it appears in code:

- asset generation: `src/multimodal_asset_builder.py`
- OCR client: `src/ocr_glm.py` (`GLMOCRClient`, `ollama run glm-ocr`)
- multimodal retrieval: `src/multimodal_retriever.py`
- multimodal pipeline: `src/multimodal_rag_pipeline.py`

### NB08: Vision Multimodal RAG

What it is:

- Multimodal RAG where final answer generation uses a vision-capable model with image inputs.

Why it exists:

- OCR text alone can miss layout/diagram semantics; direct image reasoning can recover structure.

How it appears in code:

- vision generator: `src/llm.py` (`OllamaVisionGenerator`, `/api/chat` image payload)
- pipeline: `src/vision_multimodal_rag_pipeline.py`

### NB09: Unsloth + PEFT + TRL decision guide

What it is:

- A deliberate decision notebook documenting when lightweight fine-tuning is justified.

Decision in this project:

- I did not force fine-tuning into runtime because baseline objective was end-to-end GraphRAG quality and reproducibility.

Observed impact in this run:

- No run-time metric delta from Unsloth/PEFT/TRL because they were not activated in inference pipeline.
- The benefit is decision clarity: exactly when to introduce adapter training later.

## 6) CRAG Behavior in This Repository

This codebase implements corrective behavior consistent with CRAG principles:

- retrieval quality grading (`_node_retrieval_grader`)
- strategy escalation and retries (`_node_retry_retrieval`, `_node_retry_generation`)
- judge-gated finalize/retry routing

Code reference:

- `src/agentic_rag.py`

The corrective logic is explicit and auditable through `outputs/section3_agentic_routing_trace.csv`.

## 7) Metric Methodology

All section evaluations use the same benchmark and metric families.

### Retrieval Metrics

- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG

Code reference: `src/evaluator.py` (`precision_at_k`, `recall_at_k`, `f1_at_k`, `mean_reciprocal_rank`, `ndcg_at_k`)

### Generation Metrics

- Exact Match (EM)
- BLEU
- ROUGE-1/2/L
- METEOR
- BERTScore

Code reference: `src/evaluator.py` (`exact_match`, `bleu_score`, `rouge_scores`, `meteor`, `bertscore_f1`)

### RAG Quality Metrics

- Faithfulness
- Context Precision
- Context Recall
- Answer Relevancy

Code reference: `src/evaluator.py` (`faithfulness_from_judge`, `context_precision`, `context_recall`, `answer_relevancy`)

### LLM-as-a-Judge Dimensions

- groundedness
- relevance
- completeness
- hallucination risk
- overall quality

Code reference: `src/llm.py` (`GraniteLLMJudge.score`)

## 8) Real Results Analysis (6 Sections)

Ground-truth files:

- `evaluations/full_section_comparison.csv`
- `evaluations/missing_techniques_comparison.csv`

### Retrieval ranking outcome

- Section 4 (hybrid) is strongest on rank-sensitive retrieval quality:
  - `MRR = 0.7917`
  - `NDCG = 0.7953`

Interpretation:

- dense+sparse fusion effectively lifts exact indicator matching while keeping semantic coverage.

### Faithfulness and judge outcome

- Section 3 (agentic) has highest:
  - `Faithfulness = 0.3000`
  - `Judge overall = 0.3325`

Interpretation:

- corrective routing and retries improve judged answer quality, but latency grows.

### Latency outcome

- Fastest mean latency: Section 5 (`29.452s`)
- Slowest mean latency: Section 6 (`125.072s`)

Interpretation:

- vision inference is expensive in this stack; it should be used when visual grounding is required, not as default.

### Caveat on benchmark size

- benchmark query count: `12` (`data/processed/gold_qa.json`)

So these numbers are valid for this run and dataset, but should be re-measured after expanding the benchmark set.

## 9) Practical Tradeoffs and Deployment Guidance

### Default production baseline

- Start with Section 4 (hybrid GraphRAG) for strongest retrieval ranking and stable latency.

### If higher answer-quality robustness is priority

- Use Section 3 (agentic) with strict latency SLO monitoring.

### If your analysts rely on tables and map-style visuals

- Use Section 5 selectively for OCR-grounded multimodal evidence.

### If direct visual reasoning is mandatory

- Use Section 6 only for visual-heavy queries; keep it off critical low-latency paths.

## 10) Failure Modes I Observed

- Metric divergence: better retrieval rank does not always imply best judge score.
- Vision multimodal can increase latency dramatically without guaranteed quality gain.
- EM can be misleadingly low for semantically correct CTI answers.
- Small benchmark size (12) increases variance and sensitivity.

## 11) What Changed Because of Unsloth/PEFT/TRL

In this run:

- Runtime pipeline unchanged.
- No fine-tuned adapters were trained or loaded.
- No measured metric improvements attributable to Unsloth/PEFT/TRL.

Value provided now:

- NB09 gives a deployment-safe decision boundary for when adapter fine-tuning should be introduced.

## 12) Code Map

- `src/settings.py`: central runtime/model/index config
- `src/ingestion.py`: ATT&CK STIX loading and normalization
- `src/chunking.py`: chunk creation
- `src/embeddings.py`: Ollama embedding client
- `src/graph_builder.py`: CTI graph build and community summaries
- `src/retrieval.py`: GraphRAG retrieval logic
- `src/agentic_rag.py`: LangGraph state machine and corrective routing
- `src/sparse_retriever_bm25.py`: sparse lexical retrieval
- `src/dense_sparse_fusion.py`: dense+sparse fusion
- `src/hybrid_dense_sparse_pipeline.py`: hybrid section runner
- `src/multimodal_asset_builder.py`: visual/table asset creation
- `src/ocr_glm.py`: OCR client (`glm-ocr`)
- `src/multimodal_rag_pipeline.py`: OCR multimodal assistant
- `src/vision_multimodal_rag_pipeline.py`: vision assistant
- `src/evaluator.py`: unified metrics implementation

## 13) Reference Docs and Papers

- MITRE ATT&CK data/tools: https://attack.mitre.org/resources/attack-data-and-tools/
- GraphRAG paper: https://arxiv.org/abs/2404.16130
- CRAG paper: https://arxiv.org/abs/2401.15884
- LangGraph docs: https://docs.langchain.com/oss/python/langgraph/quickstart
- Ollama API docs: https://docs.ollama.com/api
- Ollama embed endpoint: https://docs.ollama.com/api/embed
- Ollama generate endpoint: https://docs.ollama.com/api/generate
- Ollama chat endpoint: https://docs.ollama.com/api/chat
- glm-ocr model: https://registry.ollama.com/library/glm-ocr
- qwen3.5 model: https://registry.ollama.com/library/qwen3.5
- Pinecone Python SDK: https://github.com/pinecone-io/python-sdk
- Chroma collections docs: https://cookbook.chromadb.dev/core/collections
- Ragas faithfulness docs: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness
- BLEU (ACL): https://aclanthology.org/P02-1040/
- ROUGE (ACL): https://aclanthology.org/W04-1013/
- METEOR paper: https://www.cs.cmu.edu/~alavie/METEOR/pdf/Banerjee-Lavie-2005-METEOR.pdf
- BERTScore paper: https://arxiv.org/abs/1904.09675
- PEFT docs: https://huggingface.co/docs/peft
- TRL docs: https://huggingface.co/docs/trl
- Unsloth docs: https://docs.unsloth.ai/

