# Additive Technique Coverage (Implemented)

This repository now includes the previously missing techniques as real, executed additions:

1. Hybrid RAG (dense + sparse BM25 + graph expansion)
2. Multimodal RAG with OCR (`glm-ocr`)
3. Vision multimodal RAG (`qwen3.5:4b`)
4. Unsloth/PEFT/TRL decision guide (documentation track)

## Canonical Result Files

Use these files as ground truth for additive sections:

- `evaluations/section4_hybrid_dense_sparse_graphrag.json`
- `evaluations/section5_multimodal_graphrag_ocr.json`
- `evaluations/section6_multimodal_vision_qwen35.json`
- `evaluations/missing_techniques_comparison.csv`
- `evaluations/missing_techniques_comparison.json`

## Notes

- `evaluations/section5_multimodal_graphrag.json` is retained only as a deprecated compatibility placeholder.
- Full tutorial writeups are in `docs/tutorials/` and `docs/HANDBOOK.md`.

