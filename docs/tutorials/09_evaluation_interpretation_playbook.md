# Tutorial 09: Evaluation and Interpretation Playbook

This chapter explains exactly how to interpret the metrics produced in this repository.

## What Is This Technique?

An evaluation playbook is a repeatable method for reading retrieval quality, generation quality, RAG grounding quality, and judge scores together.

## Why It Exists

Single metrics can mislead:

- high recall may still produce weak final answers
- strong judge score may come with high latency
- EM can be zero while semantic quality is acceptable

## Metric Families Used Here

### Retrieval Metrics

- Precision@K
- Recall@K
- F1@K
- MRR
- NDCG

Code: `src/evaluator.py`

### Generation Metrics

- Exact Match
- BLEU
- ROUGE-1/2/L
- METEOR
- BERTScore

Code: `src/evaluator.py`

### RAG Quality Metrics

- Faithfulness
- Context Precision
- Context Recall
- Answer Relevancy

Code: `src/evaluator.py`

### LLM-as-a-Judge

- groundedness
- relevance
- completeness
- hallucination risk
- overall quality

Code: `src/llm.py` and evaluator aggregation in `src/evaluator.py`

## Architecture of the Evaluation Workflow

```mermaid
flowchart TD
    A[Gold QA Benchmark] --> B[Section Runner]
    B --> C[Per-query Outputs]
    C --> D[Metric Computation]
    D --> E[Aggregate Metrics]
    E --> F[Comparison CSV/JSON]
    F --> G[Plots + Interpretation]
```

## Real Benchmark Size and Inputs

- Gold QA query count: `12`
- File: `data/processed/gold_qa.json`

## How To Read This Run

### Step 1: Start with retrieval ranking quality

- Section 4 is strongest (`MRR=0.7917`, `NDCG=0.7953`)

### Step 2: Check final answer grounding quality

- Section 3 has best judge and faithfulness (`0.3325`, `0.3000`)

### Step 3: Compare latency

- Section 5 fastest (`29.452s` mean)
- Section 6 slowest (`125.072s` mean)

### Step 4: Make a deployment decision

- default retrieval stack: Section 4
- higher-confidence gated answers: Section 3
- multimodal low-latency augmentation: Section 5
- targeted visual reasoning mode: Section 6 only when necessary

## Advantages of This Playbook

- prevents single-metric overfitting
- supports explicit quality/latency tradeoff decisions
- remains reproducible across sections

## Limitations

- benchmark set is small (12 queries)
- results should be revalidated with larger and more diverse query suites

## Official References

- BLEU: https://aclanthology.org/P02-1040/
- ROUGE: https://aclanthology.org/W04-1013/
- METEOR: https://www.cs.cmu.edu/~alavie/METEOR/pdf/Banerjee-Lavie-2005-METEOR.pdf
- BERTScore: https://arxiv.org/abs/1904.09675
- Ragas faithfulness concept: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness

