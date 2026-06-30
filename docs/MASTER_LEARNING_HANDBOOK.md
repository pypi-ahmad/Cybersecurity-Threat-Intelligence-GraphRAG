# 📘 MASTER LEARNING HANDBOOK: Cybersecurity Threat Intelligence GraphRAG

> Evidence policy: this handbook is strictly grounded in repository files and local on-disk artifacts. No runtime claims are inferred beyond what is explicitly present in code, configs, scripts, notebooks, and saved outputs.

---

## 🌐 Module 1: Theoretical Foundations & Architecture

### 1.1 CS Theory & Definitions (with concrete implementation anchors)

| Concept | Definition | Exact Repository Implementation |
|---|---|---|
| Object-Oriented Programming (OOP) | Organizing behavior and state into classes/objects. | `ThreatKnowledgeGraph` in `src/graph_builder.py`, `GraphRAGRetriever` in `src/retrieval.py`, `ThreatIntelAssistant` in `src/agentic_rag.py`, `PineconeRetriever` in `src/pinecone_retriever.py`, `ChromaRetriever` in `src/chroma_retriever.py`. |
| Functional decomposition | Breaking logic into deterministic functions with explicit I/O. | Metrics functions in `src/evaluator.py` (`precision_at_k`, `recall_at_k`, `ndcg_at_k`, `bleu_score`, etc.), utility extractors in `src/utils.py` (`extract_cves_from_text`, `flatten_kill_chain_phases`, etc.). |
| Directed graph model | Graph where edges have direction (`u -> v`) and semantics. | `self.graph = nx.DiGraph()` in `src/graph_builder.py`; relationship edges are inserted via `_add_relationship_edge`. |
| Graph community detection | Partitioning a graph into dense subgraphs for global signals. | `louvain_communities(...)` in `ThreatKnowledgeGraph.detect_communities` (`src/graph_builder.py`). |
| Retrieval-Augmented Generation (RAG) | Retrieve evidence first, then condition generation on that context. | `GraphRAGRetriever.build_context_text(...)` -> `OllamaGenerator.generate(...)` path in `src/section_runners.py` and `src/retrieval.py`. |
| GraphRAG (local + global) | RAG that combines local neighborhood expansion and global corpus/community summaries. | `search_local`, `search_global`, `search_hybrid` in `src/retrieval.py`; `community_summaries` and `local_subgraph` in `src/graph_builder.py`. |
| Agentic workflow / finite-state control | Explicit state machine with conditional transitions and retries. | `StateGraph(RAGState)` in `src/agentic_rag.py`; nodes include `retrieval_grader`, `retry_retrieval`, `hallucination_detection`, `retry_generation`. |
| Typed state contract | Shared state schema for deterministic graph-node communication. | `class RAGState(TypedDict)` in `src/agentic_rag.py` with keys like `query`, `strategy`, `attempt`, `retrieval_quality`, `judge`. |
| Dense retrieval | Semantic nearest-neighbor search in embedding space. | Embeddings from `OllamaEmbedder` (`src/embeddings.py`) + vector query through `ChromaRetriever.query` / `PineconeRetriever.query`. |
| Sparse retrieval (BM25) | Lexical relevance scoring with term frequency and inverse document frequency. | `BM25SparseRetriever` in `src/sparse_retriever_bm25.py` (`k1=1.5`, `b=0.75`). |
| Rank fusion | Combining ranked lists from multiple retrievers. | `reciprocal_rank_fusion(...)` and `linear_score_fusion(...)` in `src/dense_sparse_fusion.py`. |
| RRF (Reciprocal Rank Fusion) | Score each item by `1/(k+rank)` and sum across retrievers. | `rrf_k=60` default in `reciprocal_rank_fusion` (`src/dense_sparse_fusion.py`). |
| OCR pipeline | Convert image text into machine-readable text to expand retrievable context. | `GLMOCRClient.extract_text` in `src/ocr_glm.py`, cache at `outputs/multimodal/glm_ocr_cache.json`. |
| Multimodal RAG | Retrieval + reasoning over text plus non-text assets (images/tables). | `MultimodalThreatIntelAssistant` (`src/multimodal_rag_pipeline.py`) and `VisionMultimodalThreatIntelAssistant` (`src/vision_multimodal_rag_pipeline.py`). |
| Fallback routing | Retry with alternate model when primary model call fails. | `OllamaVisionGenerator.generate` tries `primary_model` then `fallback_model` in `src/llm.py`. |
| LLM-as-a-Judge | Model-generated scalar quality assessments under a rubric. | `GraniteLLMJudge.score(...)` returns `JudgeScores` with `groundedness`, `relevance`, `completeness`, `hallucination_risk`, `overall_quality` (`src/llm.py`). |

### 1.2 Canonical domain model in this project

Exact STIX-to-canonical mapping in `src/utils.py` (`CANONICAL_STIX_TO_ENTITY`):

- `intrusion-set -> Threat Actor`
- `malware -> Malware`
- `vulnerability -> Vulnerability`
- `campaign -> Campaign`
- `tool -> Tool`
- `attack-pattern -> Technique`
- `identity -> Organization`

Graph-specific synthetic CVE nodes are created in `ThreatKnowledgeGraph._add_cve_nodes_and_edges` (`src/graph_builder.py`) with IDs like `cve::CVE-2024-12345`.

### 1.3 System Topology (ASCII)

```text
                           +-------------------------------+
                           | data/raw/mitre-cti (STIX)     |
                           +---------------+---------------+
                                           |
                                           v
+----------------------+       +---------------------------+
| src/ingestion.py     | ----> | src/chunking.py           |
| MITRECTIIngestor     |       | chunk_stix_objects        |
+----------------------+       +-------------+-------------+
                                              |
                                              v
                                   +------------------------+
                                   | src/embeddings.py      |
                                   | OllamaEmbedder         |
                                   +-----------+------------+
                                               |
                      +------------------------+------------------------+
                      |                                                 |
                      v                                                 v
          +----------------------------+                    +----------------------------+
          | src/chroma_retriever.py    |                    | src/pinecone_retriever.py  |
          | local vector backend       |                    | managed vector backend      |
          +--------------+-------------+                    +--------------+-------------+
                         |                                                 |
                         +-------------------+-----------------------------+
                                             v
                                   +------------------------+
                                   | src/retrieval.py       |
                                   | GraphRAGRetriever      |
                                   +-----------+------------+
                                               |
                          +--------------------+--------------------+
                          |                                         |
                          v                                         v
         +----------------------------------+         +----------------------------------+
         | src/agentic_rag.py               |         | src/hybrid_dense_sparse_pipeline |
         | LangGraph state machine          |         | BM25 + fusion + graph expansion  |
         +----------------------------------+         +----------------------------------+
                          |                                         |
                          +--------------------+--------------------+
                                               v
                                  +-------------------------+
                                  | src/llm.py              |
                                  | Generator + Judge       |
                                  +-----------+-------------+
                                              |
                                +-------------+--------------------+
                                |                                  |
                                v                                  v
               +--------------------------------+   +--------------------------------------+
               | src/multimodal_rag_pipeline.py |   | src/vision_multimodal_rag_pipeline.py|
               | OCR-enhanced multimodal RAG    |   | image-grounded vision multimodal RAG |
               +--------------------------------+   +--------------------------------------+
                                              |
                                              v
                                  +-------------------------+
                                  | src/evaluator.py        |
                                  | metric aggregation      |
                                  +-----------+-------------+
                                              |
                                              v
             +----------------------------------------------------------------+
             | evaluations/*.json, evaluations/*.csv, outputs/*.png/*.csv    |
             +----------------------------------------------------------------+
```

### 1.4 Technology stack with exact runtime knobs

#### Runtime/config values (exact)

From `.env.example` and `src/settings.py`:

- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `EMBEDDING_MODEL=qwen3-embedding:4b`
- `GENERATOR_MODEL=granite4.1:8b`
- `JUDGE_MODEL=granite4.1:8b`
- `OCR_MODEL=glm-ocr:latest`
- `VISION_MODEL_PRIMARY=qwen3.5:4b`
- `VISION_MODEL_FALLBACK=qwen3.5:9b`
- `OLLAMA_TIMEOUT_SECONDS=240`
- `OLLAMA_KEEP_ALIVE_GENERATION=30m`
- `OLLAMA_KEEP_ALIVE_EMBEDDING=0s`
- `GENERATION_MAX_TOKENS=512`
- `JUDGE_MAX_TOKENS=256`
- `VISION_MAX_TOKENS=512`
- `VISION_NUM_CTX=16384`
- `VISION_CONTEXT_MAX_CHARS=12000`
- `OCR_TIMEOUT_SECONDS=180`
- `OCR_CACHE_ENABLED=true`
- `ATTACK_DOMAINS=enterprise,mobile,ics`
- `RETRIEVAL_K=10`
- `DEFAULT_GRAPH_HOPS=2`
- `MAX_CONTEXT_ITEMS=18`
- `PINECONE_INDEX_NAME=cybersecurity-cti-graphrag`
- `PINECONE_NAMESPACE=threat-intel`
- `PINECONE_CLOUD=aws`
- `PINECONE_REGION=us-east-1`

#### Library roles (from `pyproject.toml` + code)

| Library/Tool | Exact role in this repo | Parameterization visible in code |
|---|---|---|
| `langgraph` | Agentic state graph orchestration | `StateGraph(RAGState)` in `src/agentic_rag.py`; conditional edges for retries/finalization. |
| `networkx` + `python-louvain` | Directed CTI graph + community detection | `nx.DiGraph()` and `louvain_communities(..., seed=SETTINGS.random_seed)` in `src/graph_builder.py`. |
| `chromadb` | Local persistent vector index | Collection metadata `{"hnsw:space": "cosine"}` in `src/chroma_retriever.py`. |
| `pinecone` | Managed vector index | `ServerlessSpec(cloud=SETTINGS.pinecone_cloud, region=SETTINGS.pinecone_region)` in `src/pinecone_retriever.py`. |
| `httpx` | Ollama API client transport | `/api/embed`, `/api/generate`, `/api/chat` calls in `src/embeddings.py` and `src/llm.py`. |
| `ollama` CLI/API | Embedding, generation, OCR, vision inference backend | OCR uses `subprocess.run(["ollama", "run", model, prompt])` in `src/ocr_glm.py`. |
| `scikit-learn` | NDCG metric implementation | `ndcg_score` in `src/evaluator.py`. |
| `nltk`, `rouge-score`, `bert-score` | Generation metrics | BLEU/METEOR/ROUGE/BERTScore functions in `src/evaluator.py`. |
| `matplotlib`, `seaborn`, `pandas` | Reporting plots and tabular outputs | Used by notebooks and `scripts/run_full_pipeline.py`. |
| `pydantic`, `pydantic-settings` | Typed runtime config loading | `class Settings(BaseSettings)` in `src/settings.py` with `.env` support. |

---

## 📂 Module 2: Strict Repository Tour & Mapping

### 2.1 Disk snapshot (current repository state)

From static filesystem scan:

- Total files on disk under repo root: **95,164**
- Approximate size: **7.1G**
- Largest trees by file count:
  - `.venv`: 58,180 files
  - `data`: 36,509 files
  - `.git`: 180 files
  - `chroma_db`: 116 files
- Git-tracked project files: **124** (`git ls-files` snapshot)

### 2.2 Comprehensive mapping location (all files + all directories)

The full required table with columns:

- `File/Directory Path`
- `Primary Responsibility`
- `Key Classes/Functions Exported`
- `Actual Configurations/Variables Defined`

is provided in:

- `docs/MASTER_FILE_APPENDIX_ALL_ON_DISK.md`

This appendix includes **every directory and every file currently on disk**.

### 2.3 Core project map (high-signal subset)

| File/Directory Path | Primary Responsibility | Key Classes/Functions Exported | Actual Configurations/Variables Defined |
|---|---|---|---|
| `src/settings.py` | Central runtime settings contract | `Settings`, `SETTINGS` | model names, retrieval knobs, Pinecone defaults, chunking params |
| `src/utils.py` | Shared constants, paths, parsing | `ensure_dirs`, `validate_attack_domains`, `stix_object_to_text`, etc. | `CANONICAL_STIX_TO_ENTITY`, `SUPPORTED_STIX_TYPES`, regex patterns |
| `src/ingestion.py` | MITRE CTI clone/pull + load + dedupe | `MITRECTIIngestor`, `load_mitre_cti_bundle` | repo URL, domain path map usage, dedupe rules |
| `src/chunking.py` | STIX -> chunk records transformation | `chunk_stix_objects`, `prepare_chunks_from_mitre` | `chunk_size_chars`, `chunk_overlap_chars`, metadata schema |
| `src/graph_builder.py` | Threat graph build/query/persist | `ThreatKnowledgeGraph`, `CTIGraphBuilder` | CVE-node edge rule, community min size, graph stats schema |
| `src/retrieval.py` | Local/global/hybrid GraphRAG | `GraphRAGRetriever`, `retrieval_bundle_to_dict` | context template sections, top_k/hops/community parameters |
| `src/agentic_rag.py` | LangGraph state machine + corrective routing | `ThreatIntelAssistant`, `AgenticRAGPipeline`, `query_cti` | thresholds: retrieval `<0.45`, judge gate (`overall>=0.65`, `groundedness>=0.60`, `hallucination<=0.45`) |
| `src/sparse_retriever_bm25.py` | Lexical BM25 retrieval | `BM25SparseRetriever`, `SparseHit` | BM25 `k1=1.5`, `b=0.75`, token regex |
| `src/dense_sparse_fusion.py` | Dense+sparse fusion logic | `FusedHit`, `reciprocal_rank_fusion`, `linear_score_fusion` | RRF `rrf_k=60`, linear weighting defaults |
| `src/hybrid_dense_sparse_pipeline.py` | Hybrid runner and context composer | `HybridDenseSparseRetriever`, `HybridDenseSparseGraphRAGRunner` | fusion mode default `rrf`, retrieval payload schema |
| `src/multimodal_asset_builder.py` | Generate multimodal CTI assets | `MultimodalAsset`, asset builders | output filenames in `outputs/multimodal/*` |
| `src/ocr_glm.py` | OCR client with cache | `GLMOCRClient`, `OCRResult` | cache path `outputs/multimodal/glm_ocr_cache.json`, instruction text |
| `src/multimodal_retriever.py` | Dense+sparse multimodal asset retrieval | `MultimodalAssetRetriever`, `MultimodalHit` | fusion mode + dense multiplier |
| `src/multimodal_rag_pipeline.py` | OCR multimodal assistant | `MultimodalThreatIntelAssistant`, `MultimodalAnswer` | multimodal prompt contract + output keys |
| `src/vision_multimodal_rag_pipeline.py` | Vision multimodal assistant | `VisionMultimodalThreatIntelAssistant`, `VisionMultimodalAnswer` | context truncation by `VISION_CONTEXT_MAX_CHARS`, image suffix allow-list |
| `src/llm.py` | Generator/Judge/Vision model clients | `OllamaGenerator`, `GraniteLLMJudge`, `OllamaVisionGenerator` | `/api/generate`, `/api/chat`, fallback model route |
| `src/evaluator.py` | Unified metric pipeline | `PipelineEvaluator` + metric helpers | retrieval/gen/RAG/judge metric names and aggregation schema |
| `scripts/run_full_pipeline.py` | Sections 1-3 orchestration and artifact export | `main`, `_run_section` | hard fail if missing `PINECONE_API_KEY` |
| `scripts/run_missing_techniques.py` | Sections 4-6 orchestration / placeholders | `main`, `_run_full`, `_write_placeholder_artifacts` | mode switch `full|placeholders` |
| `data/processed/gold_qa.json` | Curated benchmark questions | N/A | `metadata` + `queries` schema |
| `evaluations/full_section_comparison.csv` | Cross-section metrics (1-3) | N/A | metric columns including latency |
| `evaluations/missing_techniques_comparison.csv` | Cross-section metrics (4-6) | N/A | metric columns including latency |

---

## 🔍 Module 3: Line-by-Line Code & Output Breakdown

### 3.1 Flow A: Data ingestion -> chunking -> graph

#### A.1 Ingestion and domain merge

In `src/ingestion.py`, `MITRECTIIngestor`:

- Validates requested domains using `validate_attack_domains(...)`.
- Ensures domain bundle paths exist via `ensure_domain_paths(...)`.
- Loads each domain and annotates objects with:
  - `_source_domains`
  - `_source_domain`
- Deduplicates by `id` in `deduplicate_objects(...)`:
  - Merges domain provenance
  - Keeps longer `description`
  - Merges `external_references` by `(source_name, external_id, url)`.

#### A.2 Chunk schema (exact keys)

In `src/chunking.py`, non-relationship chunk objects are built as:

```python
{
  "id": f"{stix_id}::chunk::{idx}",
  "source_stix_id": stix_id,
  "text": chunk_value,
  "name": name,
  "type": stix_type,
  "entity_type": entity_type,
  "metadata": {
    "stix_id": stix_id,
    "stix_type": stix_type,
    "entity_type": entity_type,
    "source_domain": source_domain_label,
    "source_domains": source_domains,
    "name": name,
    "chunk_index": idx,
    "chunk_count": len(windows),
    "attack_ids": attack_ids,
    "cves": cves,
    "kill_chain_phases": kill_chain,
  },
}
```

Relationship chunks (if enabled) use `id` suffix `::rel` and include `relationship_type`, `source_ref`, `target_ref` in metadata.

#### A.3 Graph build mechanics

In `src/graph_builder.py`:

- `build(objects)` first adds entity nodes, then relationship edges, then CVE synthetic nodes/edges.
- Node attributes include:
  - `id`, `name`, `label`, `type`, `node_type`, `entity_type`
  - `description`, `external_ids`, `attack_ids`, `cves`, `kill_chain_phases`
  - `platforms`, `sectors`, `source_domain`, `source_domains`
- CVE synthetic node example pattern:
  - Node ID: `cve::<CVE-ID>`
  - Edge relationship: `references-cve`
- Community detection:
  - `detect_communities(min_size=SETTINGS.min_community_size)`
  - Uses Louvain on undirected projection.

### 3.2 Flow B: Embeddings and vector indexing

#### B.1 Embedding API contract

In `src/embeddings.py` (`OllamaEmbedder`):

- Endpoint: `POST /api/embed`
- Payload keys:
  - `model`
  - `input` (batch texts)
  - `keep_alive`
  - `options` with `num_gpu`
- Guardrails:
  - Response size must equal batch size
  - Retries on timeout/retriable HTTP status
  - Recursive batch splitting on repeated failures.

#### B.2 Caching behavior

In `src/workflows.py::embed_chunks`:

- Cache path pattern:
  - `data/processed/embeddings_<model>_<chunk_count>_<cache_key>.json`
- Cache payload keys:
  - `model`
  - `dimension`
  - `chunk_count`
  - `embeddings`

Existing artifact snapshot (`data/processed/embeddings_qwen3-embedding_4b_3816_8f9cbc539900de64.json`):

- `model`: `qwen3-embedding:4b`
- `dimension`: `2560`
- `chunk_count`: `3816`

#### B.3 Vector backend adapters

- `src/chroma_retriever.py`
  - persistent collection `cti_stix_chunks`
  - query returns list of dicts with keys:
    - `id`, `text`, `score`, `distance`, `metadata`
- `src/pinecone_retriever.py`
  - index default: `cybersecurity-cti-graphrag`
  - namespace default: `threat-intel`
  - query returns list of dicts with keys:
    - `id`, `text`, `score`, `metadata`

### 3.3 Flow C: GraphRAG retrieval (local/global/hybrid)

In `src/retrieval.py`:

- `search_local(query, top_k, graph_hops, where)`
  - embeds query
  - vector query
  - normalizes seed IDs via `_to_graph_node_id`
  - expands graph neighborhood via `graph.local_subgraph(...)`
- `search_global(query, top_communities)`
  - embeds community summaries once (`refresh_global_cache`)
  - cosine ranks community embeddings
- `search_hybrid(...)`
  - local + global merge.

Context composer `build_context_text(...)` produces sections:

- `## Vector Retrieval Evidence`
- `## Local Graph Neighborhood`
- `## Global Community Signals`

### 3.4 Flow D: Agentic LangGraph control loop

In `src/agentic_rag.py`:

#### D.1 State schema

`RAGState` keys include:

- `query`, `intent`, `strategy`, `attempt`, `max_attempts`
- `trace`, `retrieval`, `retrieval_quality`, `graph_context`
- `context_text`, `answer`, `judge`, `final_reason`

#### D.2 Node sequence

`_build_workflow()` registers these nodes:

- `query_analyzer`
- `retrieval`
- `retrieval_grader`
- `retry_retrieval`
- `graph_traversal`
- `context_expansion`
- `answer_generation`
- `hallucination_detection`
- `retry_generation`
- `final_response`

#### D.3 Important thresholds and gates

- Retrieval-quality retry gate (`_route_after_retrieval_grader`):
  - retry when `quality < 0.45` and `attempt < max_attempts`.
- Judge-based finalization gate (`_route_after_hallucination_detection`):
  - `overall_quality >= judge_threshold` (default `0.65`)
  - `groundedness >= groundedness_threshold` (default `0.60`)
  - `hallucination_risk <= 0.45`
  - else retry unless attempts exhausted.

#### D.4 Intent-to-filter mapping (exact)

`_intent_filter(...)`:

- `cve_linkage -> {"entity_type": "CVE"}`
- `threat_actor_relationship -> {"entity_type": "Threat Actor"}`
- `campaign_analysis -> {"entity_type": "Campaign"}`
- `vulnerability -> {"entity_type": "Vulnerability"}`
- `mitre_mapping -> {"entity_type": "Technique"}`

### 3.5 Flow E: Hybrid dense+sparse + fusion

In `src/hybrid_dense_sparse_pipeline.py`:

- Local retrieval collects:
  - dense hits from vector store (`2*top_k` candidates)
  - sparse hits from BM25 (`2*top_k` candidates)
- Fusion mode:
  - default `rrf` (`fusion_mode="rrf"`)
- Graph expansion uses fused seeds normalized to source STIX IDs.

`HybridRetrievalBundle.to_dict()` schema:

- `strategy`
- `dense_hits`
- `sparse_hits`
- `fused_hits`
- `graph_context`
- `global_context`

### 3.6 Flow F: Multimodal OCR pipeline

In `src/multimodal_asset_builder.py`:

Generated assets include:

- `multimodal_threat_actor_relationship_graph.png`
- `multimodal_campaign_relationship_distribution.png`
- `multimodal_cve_linkage_table.csv`
- `multimodal_cve_linkage_frequency.png`
- `multimodal_mitre_attack_coverage.png`

`MultimodalAsset.retrieval_record()` includes metadata keys:

- `asset_id`, `modality`, `title`, `file_path`, `tags`, `linked_node_ids`
- `ocr_text`, `ocr_status`, `ocr_error`

OCR in `src/ocr_glm.py`:

- command: `ollama run <model> <prompt>`
- model default: `glm-ocr:latest`
- cache key uses model + absolute path + file hash + instruction.

### 3.7 Flow G: Vision multimodal pipeline

In `src/vision_multimodal_rag_pipeline.py`:

- Retrieves text context + multimodal hits.
- Collects image paths with suffix allow-list:
  - `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif`
- Truncates context if length exceeds `SETTINGS.vision_context_max_chars` (`12000`).
- Calls vision generator; returns:
  - `vision_model_used`
  - `vision_fallback_used`

From `src/llm.py::OllamaVisionGenerator.generate`:

- model order: `[primary_model, fallback_model]` when different.

### 3.8 Evaluation and artifact schemas

In `src/evaluator.py`:

- Per-query result keys include retrieval + generation + RAG + judge metrics.
- Aggregate metrics structure:

```json
"aggregate": {
  "metric_name": {
    "mean": <float>,
    "std": <float>,
    "min": <float>,
    "max": <float>,
    "n": <int>
  }
}
```

- Dataset evaluation output root keys:
  - `per_query`
  - `aggregate`

Section scripts additionally add `runtime`:

- `section`, `n_queries`, `mean_latency_seconds`, `p95_latency_seconds`, `max_latency_seconds`

### 3.9 Real input/output examples from repository artifacts

#### Gold QA input schema (`data/processed/gold_qa.json`)

- Root keys: `metadata`, `queries`
- `metadata.attack_domains`: `enterprise`, `mobile`, `ics`
- `metadata.num_queries`: `12`

Example `queries[0]` keys:

- `query_id`
- `question`
- `reference_answer`
- `relevant_ids`
- `tags`

#### Section runtime outputs

From `evaluations/section*_*.json`:

- Section 1 mean/p95 latency: `31.7310 / 36.6440`
- Section 2 mean/p95 latency: `30.4533 / 35.7353`
- Section 3 mean/p95 latency: `44.4047 / 71.0914`
- Section 4 mean/p95 latency: `31.0190 / 34.7050`
- Section 5 OCR mean/p95 latency: `29.4522 / 33.8802`
- Section 6 vision mean/p95 latency: `125.0721 / 138.3819`

Agentic trace artifact (`outputs/section3_agentic_routing_trace.csv`) current snapshot:

- rows: `12`
- strategy counts: `hybrid=10`, `global=2`
- attempts counts: `1 => 1 query`, `3 => 11 queries`
- mean retrieval quality: `0.8113759879177077`

---

## 🛠️ Module 4: Step-by-Step Setup & Development Guide

> This section describes setup and conceptual boot sequence from repository scripts/configs. It does not claim execution in this handbook process.

### 4.1 Clean-machine prerequisites (from project files)

- Python version: `>=3.12` (`pyproject.toml`)
- Package manager/workflow: `uv` + `uv.lock`
- Runtime dependencies: listed in `[project.dependencies]` in `pyproject.toml`
- Dev dependencies: `pytest`, `ruff` in `[project.optional-dependencies].dev`

### 4.2 Environment configuration contract

Copy env template and set required keys:

```bash
cp .env.example .env
```

Mandatory/important keys:

- Ollama endpoint and models (`OLLAMA_BASE_URL`, `EMBEDDING_MODEL`, `GENERATOR_MODEL`, etc.)
- Pinecone key for Section 2 (`PINECONE_API_KEY`)
- Retrieval/evaluation knobs (`RETRIEVAL_K`, `DEFAULT_GRAPH_HOPS`, `MAX_CONTEXT_ITEMS`)

### 4.3 Conceptual boot sequence (baseline sections 1-3)

From `scripts/run_full_pipeline.py`:

1. `ensure_dirs()`
2. `prepare_graph_and_chunks(...)`
3. `embed_chunks(...)`
4. `index_chunks(..., backend="chroma")`
5. `index_chunks(..., backend="pinecone")`
6. `generate_and_save_gold_qa()` + `load_gold_qa(...)`
7. Run section runners:
   - `ChromaGraphRAGRunner`
   - `PineconeGraphRAGRunner`
   - `AgenticGraphRAGRunner`
8. `PipelineEvaluator.evaluate_dataset(...)`
9. Save JSON/CSV figures under `evaluations/` and `outputs/`

### 4.4 Conceptual boot sequence (additive sections 4-6)

From `scripts/run_missing_techniques.py` (`--mode full`):

1. Prepare graph + chunks + dense index (Chroma)
2. Run Section 4:
   - `HybridDenseSparseGraphRAGRunner.from_chunks(...)`
3. Run Section 5:
   - `MultimodalThreatIntelAssistant(..., enable_ocr=True)`
4. Run Section 6:
   - `VisionMultimodalThreatIntelAssistant(..., enable_ocr=True)`
5. Evaluate and save:
   - `section4_hybrid_dense_sparse_graphrag.json`
   - `section5_multimodal_graphrag_ocr.json`
   - `section6_multimodal_vision_qwen35.json`
   - `missing_techniques_comparison.csv/json`

### 4.5 Notebook-driven development path

Shell wrappers:

- `scripts/execute_notebooks.sh` runs NB01-NB05 via `jupyter nbconvert --execute`
- `scripts/execute_missing_techniques_notebooks.sh` runs NB06-NB09

Notebook order:

1. `NB01_data_exploration`
2. `NB02_chunking_and_embeddings`
3. `NB03_graph_construction`
4. `NB04_vector_store_and_retrieval`
5. `NB05_full_pipeline_evaluation`
6. `NB06_hybrid_dense_sparse_rag`
7. `NB07_multimodal_threat_intelligence_rag`
8. `NB08_vision_multimodal_rag_qwen35`
9. `NB09_unsloth_peft_trl_decision_guide`

---

## 💼 Module 5: Tech Interview & Hiring Preparation

### 5.1 Five core technical interview questions

1. Why did this repository split retrieval into `search_local`, `search_global`, and `search_hybrid` instead of one retrieval mode?
2. In `ThreatIntelAssistant` (`src/agentic_rag.py`), why are retrieval quality thresholds and judge thresholds separated, and what failure modes does this prevent?
3. What is the architecture rationale for keeping `ChromaRetriever` and `PineconeRetriever` behind a shared query shape consumed by `GraphRAGRetriever`?
4. Why does Section 4 use BM25 + RRF rather than replacing dense retrieval entirely with sparse retrieval?
5. Why does the vision pipeline (`src/vision_multimodal_rag_pipeline.py`) include both OCR-enriched metadata and direct image-grounded generation?

### 5.2 Three hard engineering scenarios

1. **Scenario A: Pinecone latency spikes and Section 2 SLO misses**
   - How would you optimize retrieval path while preserving behavior parity with Section 1?
2. **Scenario B: Agentic quality improves but p95 latency is unacceptable**
   - How do you redesign retry policy in `src/agentic_rag.py` without collapsing answer quality?
3. **Scenario C: Multimodal vision quality is not improving while cost/latency is very high**
   - How would you route queries between Section 5 OCR and Section 6 vision using existing signals?

### 5.3 Detailed model answers

#### Q1 model answer

The separation maps directly to two information scales in threat intelligence:

- `search_local`: evidence near retrieved entity seeds (entity-level explainability).
- `search_global`: corpus-level community summaries (theme-level context).
- `search_hybrid`: practical merge for analyst questions that need both.

This decomposition also improves debuggability because each strategy has isolated payload sections (`vector_hits`, `graph_context`, `global_context`) and can be evaluated independently.

#### Q2 model answer

Retrieval quality and answer quality are distinct error surfaces:

- Retrieval grader (`retrieval_quality`) estimates evidence adequacy before generation.
- Judge gate validates generated answer grounding/completeness/hallucination after generation.

Separating them prevents two major bugs:

- generating on obviously weak evidence repeatedly;
- accepting fluent but weakly grounded answers.

This is why retry routing occurs both after retrieval grading and after hallucination detection.

#### Q3 model answer

`GraphRAGRetriever` depends on a minimal vector-store protocol (`query(...)`) rather than backend-specific APIs. That allows:

- backend swap (`ChromaRetriever` vs `PineconeRetriever`) with no retrieval logic rewrite;
- fair section-level benchmark comparison (algorithm fixed, infra changed);
- lower coupling and easier maintenance.

This is visible in section runners where only constructor differs, not answer logic.

#### Q4 model answer

Cyber threat Q&A contains both semantic variation and exact identifiers (`CVE-*`, `Txxxx`). Dense-only underweights rare exact tokens; sparse-only misses paraphrased intent. RRF fusion keeps both retrieval signals alive without brittle handcrafted keyword routing.

In this repository, hybrid is also graph-aware, so fused seeds are expanded structurally before generation.

#### Q5 model answer

OCR metadata and vision reasoning solve different multimodal gaps:

- OCR makes image text indexable in standard retrieval.
- Vision model reasons over layout/visual semantics unavailable in OCR text alone.

Keeping both avoids all-or-nothing multimodal design and supports policy routing based on latency/quality constraints.

#### Scenario A model answer

Optimization plan grounded in existing architecture:

1. Keep `GraphRAGRetriever` unchanged; optimize backend operations in `PineconeRetriever` only.
2. Reduce request payload size where possible (`metadata.text` truncation already exists at 30k chars).
3. Apply query-level filtering (`where`) when intent classifier yields precise entity types.
4. Add a conditional fallback path: if Pinecone response exceeds timeout budget, route to Chroma for degraded-but-available service.
5. Validate parity by comparing same gold queries and metrics from `PipelineEvaluator`.

#### Scenario B model answer

Targeted retry-policy adjustments:

1. Lower max retries for low-value intents while preserving higher retries for high-risk intents.
2. Tighten retrieval retry condition only when retrieval quality is clearly low (keep current gate but add margin around 0.45).
3. Add early-stop on judge if `overall_quality` and `groundedness` exceed stronger thresholds on first pass.
4. Keep `trace` and `attempts` outputs for observability to avoid silent quality regressions.

#### Scenario C model answer

Implement dynamic multimodal routing using available features:

1. Use intent and query lexical triggers (`cve`, `diagram`, `chart`, `map`, `image`) to pre-score vision need.
2. Run OCR multimodal first (Section 5). If judge confidence is low and relevant image assets exist, escalate to Section 6.
3. Track `vision_fallback_used`, latency, and judge deltas per query class to validate that escalation actually helps.
4. Keep Section 5 as default and Section 6 as targeted escalation until measured uplift justifies always-on vision.

---

## Appendix pointers

- Full all-on-disk mapping table: `docs/MASTER_FILE_APPENDIX_ALL_ON_DISK.md`
- Existing project docs for cross-check:
  - `docs/HANDBOOK.md`
  - `docs/tutorials/*.md`
  - `README.md`
