"""ChromaDB vector store adapter for CTI chunks."""

from __future__ import annotations

import logging
from typing import Any

import chromadb

from .settings import SETTINGS
from .utils import CHROMA_DIR

logger = logging.getLogger(__name__)


class ChromaRetriever:
    """Persistent ChromaDB-backed vector retriever."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = SETTINGS.chroma_collection_name,
        **kwargs: Any,
    ) -> None:
        # Backward compatibility for old constructor argument name.
        persist_directory = kwargs.pop("persist_directory", None)
        self.persist_dir = persist_directory or persist_dir or str(CHROMA_DIR)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def add_chunks(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> int:
        """Upsert chunk records and precomputed embeddings."""
        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings length mismatch: "
                f"{len(chunks)} chunks vs {len(embeddings)} embeddings"
            )

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = []
        for chunk in chunks:
            metadata = {
                "stix_id": chunk.get("metadata", {}).get("stix_id", chunk.get("source_stix_id", "")),
                "stix_type": chunk.get("type", ""),
                "entity_type": chunk.get("entity_type", ""),
                "source_domain": chunk.get("metadata", {}).get("source_domain", ""),
                "source_domains": ",".join(chunk.get("metadata", {}).get("source_domains", [])),
                "name": chunk.get("name", ""),
                "chunk_id": chunk.get("id", ""),
            }
            metadatas.append(metadata)

        total = 0
        batch_size = 500
        for start in range(0, len(ids), batch_size):
            end = min(start + batch_size, len(ids))
            self._collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )
            total += end - start

        logger.info("Upserted %d chunks to Chroma collection '%s'", total, self.collection_name)
        return total

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def query(
        self,
        query_embedding: list[float] | None = None,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Query by embedding and return ranked hits.

        Backward-compatible aliases:
            - query_vector -> query_embedding
            - top_k -> n_results
            - filter_dict -> where
        """
        query_embedding = kwargs.pop("query_vector", query_embedding)
        n_results = int(kwargs.pop("top_k", n_results))
        where = kwargs.pop("filter_dict", where)

        if query_embedding is None:
            raise ValueError("query_embedding is required")

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        hits: list[dict[str, Any]] = []
        for index, hit_id in enumerate(ids):
            distance = float(distances[index]) if index < len(distances) else 1.0
            # Convert distance to a similarity-like score where higher is better.
            score = 1.0 / (1.0 + distance)
            hits.append(
                {
                    "id": hit_id,
                    "text": docs[index] if index < len(docs) else "",
                    "score": score,
                    "distance": distance,
                    "metadata": metadatas[index] if index < len(metadatas) else {},
                }
            )
        return hits

    def query_by_type(
        self,
        query_embedding: list[float],
        stix_type: str,
        n_results: int = 10,
    ) -> list[dict[str, Any]]:
        """Query restricted to a given STIX type."""
        return self.query(
            query_embedding=query_embedding,
            n_results=n_results,
            where={"stix_type": stix_type},
        )

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------
    def count(self) -> int:
        """Return number of indexed records."""
        return self._collection.count()

    def delete_all(self) -> None:
        """Delete and recreate the configured collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Cleared Chroma collection '%s'", self.collection_name)
