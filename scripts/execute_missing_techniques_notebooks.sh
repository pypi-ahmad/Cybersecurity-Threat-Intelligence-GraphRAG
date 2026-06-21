#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate

run_nb() {
  local nb="$1"
  local out="${nb%.ipynb}.executed.ipynb"
  echo "Executing $nb"
  jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$out")" --output-dir notebooks
}

run_nb notebooks/NB06_hybrid_dense_sparse_rag.ipynb
run_nb notebooks/NB07_multimodal_threat_intelligence_rag.ipynb
run_nb notebooks/NB08_vision_multimodal_rag_qwen35.ipynb
run_nb notebooks/NB09_unsloth_peft_trl_decision_guide.ipynb

echo "Missing-technique notebook execution complete."
