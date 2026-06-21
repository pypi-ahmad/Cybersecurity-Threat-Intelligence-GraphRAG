# Tutorial 01: Foundations and Threat Graph Modeling

In this chapter, I establish the threat-intelligence data model and explain how ATT&CK STIX objects become a usable graph for RAG.

## What Is This Technique?

Graph-centered CTI indexing is the process of converting structured cyber intelligence objects (actors, malware, CVEs, techniques, campaigns) and their relationships into a graph that retrieval can traverse.

## Why I Use It

Traditional chunk-only retrieval answers isolated questions. Threat intelligence work needs relationship reasoning:

- actor -> campaign -> malware -> technique
- CVE -> vulnerability context -> observed campaign links

Graph structure is what preserves those chains.

## How It Appears in Code

- Ingestion: `src/ingestion.py`
- Canonical mapping helpers: `src/utils.py`
- Graph build + community summaries: `src/graph_builder.py`
- Notebook walkthrough: `notebooks/NB01_data_exploration.executed.ipynb`

## Core Workflow

```mermaid
flowchart LR
    A[Load ATT&CK STIX Bundles] --> B[Normalize + Deduplicate]
    B --> C[Map to Canonical Entity Types]
    C --> D[Build Directed Threat Graph]
    D --> E[Run Capability Checks]
    E --> F[Persist Graph + Community Artifacts]
```

## Component-by-Component Breakdown

1. Ingest STIX objects from enterprise/mobile/ICS scopes.
2. Normalize identifiers and textual fields.
3. Map STIX types into canonical CTI entity classes.
4. Add nodes and typed edges to a directed graph.
5. Derive community summaries for global retrieval.
6. Persist graph artifacts for downstream sections.

## Real Run Evidence

- Graph artifact: `graphs/cti_graph.gpickle`
- Community summaries: `graphs/cti_graph.communities.json`
- Entity distribution plot: `outputs/graph_entity_distribution.png`
- Relationship distribution plot: `outputs/graph_relationship_distribution.png`

## When To Use In Real Systems

Use this pattern when your domain has explicit relationships that matter for correctness (cyber threat intel, fraud networks, bioentity pipelines).

## Advantages

- Preserves relational evidence
- Enables local neighborhood expansion
- Enables global corpus-level summarization

## Disadvantages

- More preprocessing complexity than plain vector RAG
- Graph quality depends on extraction/mapping quality
- Additional storage and traversal overhead

## Comparison vs Standard RAG

- Standard RAG: high simplicity, weaker relationship reasoning
- Graph-centered RAG: higher implementation complexity, better multi-hop CTI explanations

## Design Decisions in This Project

- I kept explicit canonical entity classes to avoid fuzzy labels.
- I used a directed graph for relationship semantics.
- I persisted graph artifacts so all sections share the same base state.

## Official References

- ATT&CK data and tools: https://attack.mitre.org/resources/attack-data-and-tools/
- STIX context in ATT&CK docs: https://attack.mitre.org/resources/attack-data-and-tools/

