# Tutorial 08: Unsloth, PEFT, and TRL Decision Guide

This chapter explains how I evaluated Unsloth, PEFT, and TRL for this project and why they are documented but not forced into runtime.

## What Is This Technique?

### Unsloth

A performance-focused training stack for efficient LLM fine-tuning.

### PEFT

Parameter-Efficient Fine-Tuning methods (such as LoRA) that train small adapter parameters instead of full-model weights.

### TRL

A training framework for supervised fine-tuning and RL-style post-training workflows.

## Why Were These Techniques Developed?

They reduce hardware, memory, and cost burdens of full fine-tuning while allowing domain adaptation.

## What Limitation of Traditional RAG Do They Solve?

RAG improves grounding, but base model behavior may still be weak on style/domain constraints. Adapter tuning can improve output behavior without retraining full models.

## Why I Did Not Force Them Into This Runtime

Project goal for this phase:

- complete end-to-end GraphRAG assistant
- evaluate retrieval/generation/judge quality
- preserve reproducible local+notebook workflow

Given that goal, adding model training would have increased complexity and confounded section comparisons.

## Where They Are Used in This Project

- They are used in documentation and decision logic only (NB09).
- They are not active in runtime inference modules under `src/`.

## What Changed Because of Them

- Added explicit decision criteria in notebook and docs for future fine-tuning activation.
- No changes to active inference path.

## How They Affected Post-Run Results

- No direct metric change in current run because no adapters were trained or loaded.
- The effect is architectural clarity: we now have a documented trigger policy for when to adopt PEFT/TRL training.

## Architecture and Workflow Perspective

```mermaid
flowchart LR
    A[Current Runtime: GraphRAG Inference] --> B[Evaluation]
    C[Optional Future: Unsloth + PEFT + TRL Training Track] --> D[Adapter Artifacts]
    D --> E[Future Inference Variant]
```

## Component-by-Component Breakdown

- Decision notebook: `notebooks/NB09_unsloth_peft_trl_decision_guide.executed.ipynb`
- Runtime settings stay unchanged in `src/settings.py`
- No adapter loading path is active in `src/llm.py`

## When Should You Use Them in Real Systems?

Introduce Unsloth/PEFT/TRL when:

- prompt-only control is no longer sufficient
- domain style/precision requirements are stable and measurable
- you can support training/evaluation infrastructure

## Advantages

- Lower tuning cost than full fine-tuning
- Better domain adaptation potential

## Disadvantages

- Additional training complexity
- Risk of overfitting or regressions without strong eval discipline

## Comparison vs Current GraphRAG-Only Runtime

- Current runtime: simpler, inference-only, easier operational control
- Fine-tuned runtime: potentially higher domain quality, but more maintenance burden

## Official Sources

- Unsloth docs: https://docs.unsloth.ai/
- PEFT docs: https://huggingface.co/docs/peft
- TRL docs: https://huggingface.co/docs/trl

