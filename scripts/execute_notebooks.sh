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

run_nb notebooks/NB01_data_exploration.ipynb
run_nb notebooks/NB02_chunking_and_embeddings.ipynb
run_nb notebooks/NB03_graph_construction.ipynb
run_nb notebooks/NB04_vector_store_and_retrieval.ipynb
run_nb notebooks/NB05_full_pipeline_evaluation.ipynb

echo "Notebook execution complete."
