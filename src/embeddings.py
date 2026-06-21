"""Embedding generation utilities backed by local Ollama models."""

from __future__ import annotations

import logging
import time
from typing import Sequence

import httpx

from .settings import SETTINGS

logger = logging.getLogger(__name__)


class OllamaEmbedder:
    """Generate dense embeddings via the Ollama `/api/embed` endpoint."""

    def __init__(
        self,
        model: str = SETTINGS.embedding_model,
        base_url: str = SETTINGS.ollama_base_url,
        batch_size: int = 16,
        timeout_seconds: float = 600.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout_seconds)

    def health_check(self) -> None:
        """Validate that the Ollama server is reachable."""
        response = self._client.get(f"{self.base_url}/api/tags")
        response.raise_for_status()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of documents in batches."""
        embeddings: list[list[float]] = []
        total = len(texts)
        started = time.time()

        for batch_index, start in enumerate(range(0, total, self.batch_size), start=1):
            batch = list(texts[start : start + self.batch_size])
            embeddings.extend(self._embed_batch(batch))
            if batch_index % 10 == 0 or start + len(batch) >= total:
                elapsed = time.time() - started
                logger.info(
                    "Embedding progress: %d/%d texts (%.1f%%) in %.1fs",
                    start + len(batch),
                    total,
                    ((start + len(batch)) / max(total, 1)) * 100.0,
                    elapsed,
                )
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        embedded = self._embed_batch([text])
        if not embedded:
            raise RuntimeError("Ollama embedding endpoint returned an empty embedding list")
        return embedded[0]

    def dimension(self) -> int:
        """Probe embedding dimensionality using a short sample text."""
        vector = self.embed_query("dimension-probe")
        return len(vector)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaEmbedder":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": texts,
            "keep_alive": SETTINGS.ollama_keep_alive_embedding,
            "options": {"num_gpu": SETTINGS.embedding_num_gpu},
        }
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.post(f"{self.base_url}/api/embed", json=payload)
                response.raise_for_status()
                data = response.json()
                embeddings = data.get("embeddings", [])

                if len(embeddings) != len(texts):
                    raise RuntimeError(
                        "Embedding response size mismatch: "
                        f"expected {len(texts)} vectors, got {len(embeddings)}"
                    )
                return embeddings
            except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.ConnectTimeout) as error:
                if attempt == self.max_retries and len(texts) > 1:
                    midpoint = len(texts) // 2
                    logger.warning(
                        "Embedding batch timeout after %d attempts, splitting batch of %d into %d + %d",
                        attempt,
                        len(texts),
                        midpoint,
                        len(texts) - midpoint,
                    )
                    return self._embed_batch(texts[:midpoint]) + self._embed_batch(texts[midpoint:])
                if attempt == self.max_retries:
                    raise RuntimeError(f"Embedding request failed after retries: {error}") from error
                time.sleep(1.5 * attempt)
            except httpx.HTTPStatusError as error:
                status_code = error.response.status_code
                is_retriable = status_code in {429, 500, 502, 503, 504}
                if is_retriable and attempt == self.max_retries and len(texts) > 1:
                    midpoint = len(texts) // 2
                    logger.warning(
                        "Embedding batch HTTP %d after %d attempts, splitting batch of %d into %d + %d",
                        status_code,
                        attempt,
                        len(texts),
                        midpoint,
                        len(texts) - midpoint,
                    )
                    return self._embed_batch(texts[:midpoint]) + self._embed_batch(texts[midpoint:])
                if is_retriable and attempt < self.max_retries:
                    logger.warning(
                        "Embedding request returned HTTP %d on attempt %d/%d; retrying",
                        status_code,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(1.5 * attempt)
                    continue
                raise RuntimeError(
                    f"Embedding request failed with HTTP {status_code}: {error.response.text[:500]}"
                ) from error
