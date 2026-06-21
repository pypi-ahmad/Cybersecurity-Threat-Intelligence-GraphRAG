#!/usr/bin/env python3
"""Generate and save the curated gold QA dataset."""

from __future__ import annotations

import logging

from src.benchmark_dataset import generate_and_save_gold_qa

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


if __name__ == "__main__":
    output_path = generate_and_save_gold_qa()
    logging.info("Saved gold QA benchmark to %s", output_path)
