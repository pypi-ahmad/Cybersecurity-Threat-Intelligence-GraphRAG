#!/usr/bin/env python3
"""Resumable embedding cache builder for long-running Ollama embed jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

from src.embeddings import OllamaEmbedder
from src.settings import SETTINGS
from src.utils import PROCESSED_DATA_DIR
from src.workflows import prepare_graph_and_chunks


def cache_paths(chunk_ids: list[str], chunk_count: int) -> tuple[Path, Path]:
    cache_key_input = "||".join(chunk_ids[:10] + [str(chunk_count), chunk_ids[-1] if chunk_ids else ""])
    cache_key = hashlib.sha256(cache_key_input.encode("utf-8")).hexdigest()[:16]
    final_cache = (
        PROCESSED_DATA_DIR
        / f"embeddings_{SETTINGS.embedding_model.replace(':', '_')}_{chunk_count}_{cache_key}.json"
    )
    parts_dir = PROCESSED_DATA_DIR / f"{final_cache.stem}_parts"
    return final_cache, parts_dir


def run_pass(batch_size: int, run_budget_seconds: int, timeout_seconds: float) -> None:
    _, chunks, _ = prepare_graph_and_chunks(force_update=False)
    texts = [chunk["text"] for chunk in chunks]
    chunk_ids = [chunk["id"] for chunk in chunks]

    final_cache, parts_dir = cache_paths(chunk_ids, len(chunks))
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(f"cache={final_cache}", flush=True)
    if final_cache.exists():
        print("final cache already exists", flush=True)
        return

    part_files = {int(path.stem): path for path in parts_dir.glob("*.pkl") if path.stem.isdigit()}
    print(f"existing parts={len(part_files)}", flush=True)

    started = time.time()
    with OllamaEmbedder(batch_size=batch_size, timeout_seconds=timeout_seconds) as embedder:
        total = len(texts)
        for start in range(0, total, batch_size):
            if start in part_files:
                continue

            batch = texts[start : start + batch_size]
            embeddings = embedder._embed_batch(batch)

            with open(parts_dir / f"{start}.pkl", "wb") as file_handle:
                pickle.dump(embeddings, file_handle, protocol=pickle.HIGHEST_PROTOCOL)

            done = min(start + batch_size, total)
            elapsed = time.time() - started
            print(
                f"saved part start={start} done={done}/{total} ({(done/total)*100:.1f}%) elapsed={elapsed:.1f}s",
                flush=True,
            )

            if elapsed >= run_budget_seconds:
                print("run budget reached; checkpointed and exiting", flush=True)
                return

    # Finalize cache only when all parts are present.
    part_files = {int(path.stem): path for path in parts_dir.glob("*.pkl") if path.stem.isdigit()}
    expected_starts = list(range(0, len(texts), batch_size))
    missing = [start for start in expected_starts if start not in part_files]
    if missing:
        print(f"still missing {len(missing)} parts", flush=True)
        return

    all_embeddings: list[list[float]] = []
    for start in expected_starts:
        with open(part_files[start], "rb") as file_handle:
            all_embeddings.extend(pickle.load(file_handle))

    dimension = len(all_embeddings[0]) if all_embeddings else 0
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(final_cache, "w", encoding="utf-8") as file_handle:
        json.dump(
            {
                "model": SETTINGS.embedding_model,
                "dimension": dimension,
                "chunk_count": len(chunks),
                "embeddings": all_embeddings,
            },
            file_handle,
        )
    print(f"final cache saved -> {final_cache}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embedding cache in resumable passes.")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size per request.")
    parser.add_argument(
        "--run-budget-seconds",
        type=int,
        default=420,
        help="Max wall-clock seconds for one pass before checkpointing.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
        help="HTTP timeout for each Ollama embedding request.",
    )
    args = parser.parse_args()
    run_pass(
        batch_size=args.batch_size,
        run_budget_seconds=args.run_budget_seconds,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    main()
