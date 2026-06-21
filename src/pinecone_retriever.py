"""Pinecone vector store adapter for CTI chunks."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from pinecone.errors.exceptions import NotFoundError

from .settings import SETTINGS

logger = logging.getLogger(__name__)


class PineconeRetriever:
    """Pinecone-backed vector retriever with a Chroma-compatible API."""

    def __init__(
        self,
        index_name: str = SETTINGS.pinecone_index_name,
        dimension: int | None = None,
        namespace: str = SETTINGS.pinecone_namespace,
        metric: str = "cosine",
    ) -> None:
        api_key = SETTINGS.pinecone_api_key or os.environ.get("PINECONE_API_KEY", "")
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required to use PineconeRetriever")

        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension

        self.pc = Pinecone(api_key=api_key)
        self._ensure_index(metric=metric)
        self._index = self.pc.index(index_name)

    def _list_index_names(self) -> set[str]:
        """Return existing index names across Pinecone SDK variants."""
        names: set[str] = set()

        listed = self.pc.list_indexes()
        # Variant A: object has .names()
        if hasattr(listed, "names"):
            names.update(listed.names())
            return names

        # Variant B: iterable of objects/dicts
        try:
            for item in listed:
                if isinstance(item, dict) and "name" in item:
                    names.add(str(item["name"]))
                elif hasattr(item, "name"):
                    names.add(str(item.name))
                else:
                    names.add(str(item))
        except TypeError:
            pass
        return names

    def _ensure_index(self, metric: str) -> None:
        existing = self._list_index_names()
        if self.index_name in existing:
            return

        if self.dimension is None:
            raise ValueError(
                f"Pinecone index '{self.index_name}' does not exist and no dimension was provided. "
                "Pass the embedding dimension when creating a new index."
            )

        logger.info(
            "Creating Pinecone index '%s' (dim=%d, metric=%s)",
            self.index_name,
            self.dimension,
            metric,
        )

        # Context7-verified API usage for current Pinecone Python SDK.
        self.pc.indexes.create(
            name=self.index_name,
            dimension=int(self.dimension),
            metric=metric,
            spec=ServerlessSpec(cloud=SETTINGS.pinecone_cloud, region=SETTINGS.pinecone_region),
        )

        # Wait for index readiness.
        for _ in range(120):
            try:
                description = self.pc.describe_index(self.index_name)
                status = description.status if hasattr(description, "status") else description.get("status", {})
                is_ready = status.get("ready", False) if isinstance(status, dict) else False
                if is_ready:
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)

        logger.warning("Timed out while waiting for Pinecone index '%s' readiness", self.index_name)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def add_chunks(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> int:
        """Upsert chunks and embeddings into Pinecone."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")

        vectors = []
        for chunk, embedding in zip(chunks, embeddings, strict=False):
            vectors.append(
                {
                    "id": chunk["id"],
                    "values": embedding,
                    "metadata": {
                        "text": chunk["text"][:30000],
                        "stix_id": chunk.get("metadata", {}).get("stix_id", chunk.get("source_stix_id", "")),
                        "stix_type": chunk.get("type", ""),
                        "entity_type": chunk.get("entity_type", ""),
                        "source_domain": chunk.get("metadata", {}).get("source_domain", ""),
                        "source_domains": ",".join(chunk.get("metadata", {}).get("source_domains", [])),
                        "name": chunk.get("name", ""),
                        "chunk_id": chunk.get("id", ""),
                    },
                }
            )

        total = 0
        batch_size = 100
        for start in range(0, len(vectors), batch_size):
            batch = vectors[start : start + batch_size]
            self._index.upsert(vectors=batch, namespace=self.namespace)
            total += len(batch)

        logger.info(
            "Upserted %d vectors into Pinecone index '%s' namespace '%s'",
            total,
            self.index_name,
            self.namespace,
        )
        return total

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def query(
        self,
        query_embedding: list[float] | None = None,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        filter_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Query vectors using a Chroma-compatible signature."""
        query_embedding = kwargs.pop("query_vector", query_embedding)
        n_results = int(kwargs.pop("top_k", n_results))
        where = kwargs.pop("where", where)
        merged_filter = where if where is not None else filter_dict

        if query_embedding is None:
            raise ValueError("query_embedding is required")

        response = self._index.query(
            vector=query_embedding,
            top_k=n_results,
            namespace=self.namespace,
            include_metadata=True,
            filter=merged_filter,
        )

        hits = []
        matches = getattr(response, "matches", response.get("matches", []))
        for match in matches:
            metadata = getattr(match, "metadata", None) or match.get("metadata", {})
            score = float(getattr(match, "score", match.get("score", 0.0)))
            hit_id = getattr(match, "id", match.get("id", ""))

            hits.append(
                {
                    "id": hit_id,
                    "text": metadata.get("text", ""),
                    "score": score,
                    "metadata": metadata,
                }
            )
        return hits

    def query_by_type(
        self,
        query_embedding: list[float],
        stix_type: str,
        n_results: int = 10,
    ) -> list[dict[str, Any]]:
        """Query with a STIX-type metadata filter."""
        return self.query(
            query_embedding=query_embedding,
            n_results=n_results,
            filter_dict={"stix_type": {"$eq": stix_type}},
        )

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------
    def delete_all(self) -> None:
        """Delete all vectors in the configured namespace."""
        try:
            self._index.delete(delete_all=True, namespace=self.namespace)
        except NotFoundError:
            # Namespace can be absent on first run; treat as already empty.
            logger.info(
                "Namespace '%s' not found in index '%s'; skipping delete_all",
                self.namespace,
                self.index_name,
            )

    def count(self) -> int:
        """Return vector count in this namespace if available."""
        stats = self.stats()
        namespaces = stats.get("namespaces", {})
        namespace_stats = namespaces.get(self.namespace, {})
        return int(namespace_stats.get("vector_count", 0))

    def stats(self) -> dict[str, Any]:
        """Return index statistics."""
        response = self._index.describe_index_stats()
        if hasattr(response, "to_dict"):
            return response.to_dict()
        if isinstance(response, dict):
            return response
        return dict(response)
