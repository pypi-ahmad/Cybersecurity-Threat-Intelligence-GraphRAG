# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3.12
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NB09 - Unsloth, PEFT, and TRL: Decision Guide for This Project (Docs-Only Track)
#
# This notebook explains **what Unsloth, PEFT, and TRL are** and why they are
# **not integrated into the current runtime path** of this Threat Intelligence GraphRAG project.
#
# This is intentional and follows the rule:
# - use these tools only when they are genuinely required,
# - do not force fine-tuning infrastructure into a retrieval-first system unnecessarily.

# %% [markdown]
# ## Scope and decision status
#
# Decision for current implementation:
# - Unsloth: **not used in runtime**
# - PEFT: **not used in runtime**
# - TRL: **not used in runtime**
#
# Rationale:
# - current project goals are achieved by retrieval + graph reasoning + multimodal evidence,
# - generator and judge are fixed to `granite4.1:8b` via Ollama,
# - no requirement currently exists to train or adapt new model weights.

# %% [markdown]
# ## Official documentation reviewed before this decision
#
# Unsloth:
# - https://github.com/unslothai/unsloth/wiki/Home
#
# PEFT:
# - https://github.com/huggingface/peft/blob/main/docs/source/package_reference/lora.md
# - https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/quantization.md
#
# TRL:
# - https://github.com/huggingface/trl/blob/main/docs/source/quickstart.md
# - https://github.com/huggingface/trl/blob/main/examples/notebooks/sft_trl_lora_qlora.ipynb

# %% [markdown]
# ## What is this technique? (Unsloth, PEFT, TRL)
#
# - **Unsloth**: optimization-focused framework for faster/lower-VRAM fine-tuning and inference.
# - **PEFT**: parameter-efficient fine-tuning methods (LoRA/QLoRA/adapters) that avoid full model retraining.
# - **TRL**: post-training toolkit for supervised fine-tuning and preference/reinforcement-style alignment.
#
# Together, they are usually used for model adaptation workflows, not baseline retrieval orchestration.

# %% [markdown]
# ## Definition and core concepts
#
# Unsloth core concepts:
# - optimized model loading and training paths,
# - LoRA/QLoRA-friendly workflows,
# - efficient adapter save/load and inference acceleration.
#
# PEFT core concepts:
# - adapter-based fine-tuning with small trainable parameter sets,
# - target module selection (for example, attention and MLP projections),
# - adapter composition/merge patterns.
#
# TRL core concepts:
# - `SFTTrainer` for supervised tuning,
# - preference/RL trainers such as DPO/GRPO/PPO for alignment objectives,
# - experiment-driven evaluation of post-training gains.

# %% [markdown]
# ## Why were these techniques developed?
#
# Traditional full fine-tuning is expensive in:
# - VRAM footprint,
# - training time,
# - operational complexity.
#
# These frameworks were developed to reduce adaptation cost while preserving quality.

# %% [markdown]
# ## What limitations of traditional RAG do they solve?
#
# They do **not directly solve retrieval architecture limits** such as weak chunk recall.
# Instead, they can help when the generator model itself is the bottleneck:
# - domain style mismatch,
# - poor instruction-following on specialized tasks,
# - weak output consistency under targeted security taxonomy requirements.

# %% [markdown]
# ## Architecture and workflow diagram explanation
#
# ```text
# Current Runtime (Implemented)
# Query -> Retrieval (GraphRAG/Hybrid/Multimodal) -> granite4.1:8b -> Judge
#
# Optional Future Training Track (Not Implemented Now)
# Data Curation -> PEFT/TRL Training (optionally accelerated by Unsloth)
# -> Adapter Artifacts -> Offline Eval -> Optional Runtime Model Swap
# ```
#
# The current project intentionally uses the first path only.

# %% [markdown]
# ## Component-by-component breakdown
#
# Unsloth:
# - role if enabled later: speed/efficiency layer around fine-tuning and adapter inference.
#
# PEFT:
# - role if enabled later: define and train adapters instead of full-weight updates.
#
# TRL:
# - role if enabled later: training orchestration (`SFTTrainer` and preference trainers).
#
# In this project right now:
# - none of these components are on the runtime critical path.

# %% [markdown]
# ## When should it be used in real-world systems?
#
# Use Unsloth/PEFT/TRL when:
# - retrieval is already strong but generator quality remains weak,
# - you need domain adaptation that prompt engineering and RAG cannot achieve,
# - you have data governance and evaluation maturity for training workflows.
#
# Do not add them when:
# - bottleneck is retrieval coverage, graph modeling, or context construction,
# - you cannot support a reproducible training/eval lifecycle yet.

# %% [markdown]
# ## Advantages and disadvantages
#
# Advantages:
# - potential quality uplift for domain-specific generation
# - lower adaptation cost than full fine-tuning
# - better controllability over model behavior (with sufficient training data)
#
# Disadvantages:
# - additional MLOps complexity
# - extra experimentation and validation burden
# - risk of regressions if training data/evals are weak

# %% [markdown]
# ## Comparison against standard RAG and implemented RAG variants
#
# - Standard RAG / GraphRAG / Hybrid / Multimodal focus on **retrieval and grounding**.
# - Unsloth/PEFT/TRL focus on **model adaptation**.
# - These are complementary, not direct substitutes.
#
# For this repository's current state:
# - implemented variants already target retrieval and grounding improvements first.
# - adaptation stack is intentionally deferred.

# %%
from __future__ import annotations

import pandas as pd

decision_table = pd.DataFrame(
    [
        {
            "framework": "Unsloth",
            "used_now": "No",
            "where_used_now": "Docs-only tutorial",
            "runtime_change": "None",
            "future_trigger": "Need faster/lower-VRAM adapter training or inference",
        },
        {
            "framework": "PEFT",
            "used_now": "No",
            "where_used_now": "Docs-only tutorial",
            "runtime_change": "None",
            "future_trigger": "Need LoRA/QLoRA domain adaptation",
        },
        {
            "framework": "TRL",
            "used_now": "No",
            "where_used_now": "Docs-only tutorial",
            "runtime_change": "None",
            "future_trigger": "Need SFT/DPO/GRPO training orchestration",
        },
    ]
)

print(decision_table.to_string(index=False))

# %% [markdown]
# ## Implementation details and design decisions used in this project
#
# - No new training dependencies were added to runtime path.
# - No source modules were modified to introduce model fine-tuning behavior.
# - Existing model policy remains:
#   - embeddings: `qwen3-embedding:4b`
#   - generator: `granite4.1:8b`
#   - judge: `granite4.1:8b`
# - This notebook serves as architecture and methodology documentation.

# %% [markdown]
# ## What changed because of them in this project?
#
# Current state:
# - only documentation and decision transparency changed,
# - runtime behavior and outputs are unchanged by Unsloth/PEFT/TRL,
# - no adapter checkpoints or training artifacts are created.

# %% [markdown]
# ## How would they affect post-run output/results if enabled later?
#
# Possible benefits (to validate with real experiments):
# - improved answer completeness and style consistency on CTI tasks,
# - reduced hallucination risk for domain-specific phrasing,
# - potential latency or memory improvements with optimized adapter inference.
#
# Possible risks:
# - overfitting to narrow training distributions,
# - regression on broad generalization queries,
# - added model lifecycle maintenance overhead.

# %% [markdown]
# ## Post-run analysis template (for future fine-tuning track)
#
# Fill only if a future training track is actually executed:
#
# - Baseline vs fine-tuned retrieval-quality impact:
#   - `<placeholder>`
# - Baseline vs fine-tuned generation-quality impact:
#   - `<placeholder>`
# - Judge score deltas:
#   - `<placeholder>`
# - Latency and memory deltas:
#   - `<placeholder>`
# - Production recommendation based on measured outcomes:
#   - `<placeholder>`

# %% [markdown]
# ## Final conclusion
#
# For the current project objective, Unsloth/PEFT/TRL are **not required** for
# production-ready GraphRAG functionality and are therefore documented but not forced
# into runtime implementation.
#
# This keeps the system simpler, reproducible, and aligned with the "use only when needed" rule.
