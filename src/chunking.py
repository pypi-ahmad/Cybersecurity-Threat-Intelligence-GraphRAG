"""Chunking utilities for MITRE ATT&CK STIX data."""

from __future__ import annotations

import logging
from typing import Any

from .ingestion import MITRECTIIngestor, load_mitre_cti_bundle
from .settings import SETTINGS
from .utils import (
    canonical_entity_type,
    chunk_text,
    extract_attack_ids,
    extract_cves_from_object,
    flatten_kill_chain_phases,
    relationship_to_text,
    stix_object_to_text,
)

logger = logging.getLogger(__name__)


def chunk_stix_objects(
    objects: list[dict[str, Any]],
    chunk_size: int = SETTINGS.chunk_size_chars,
    chunk_overlap: int = SETTINGS.chunk_overlap_chars,
    include_relationships: bool = False,
) -> list[dict[str, Any]]:
    """Convert STIX objects into retrieval-ready chunks.

    Args:
        objects: Raw STIX objects from the ATT&CK bundle.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap in characters between adjacent chunks.
        include_relationships: Include STIX relationship objects as text chunks.

    Returns:
        List of chunk dictionaries containing text and metadata.
    """
    id_to_name = {
        obj.get("id", ""): obj.get("name", obj.get("id", ""))
        for obj in objects
        if obj.get("type") != "relationship"
    }

    chunks: list[dict[str, Any]] = []

    for obj in objects:
        stix_id = obj.get("id", "")
        stix_type = obj.get("type", "")
        source_domains = obj.get("_source_domains", [])
        source_domain_label = obj.get("_source_domain", "")
        if not stix_id:
            continue

        if stix_type == "relationship":
            if not include_relationships:
                continue

            source_id = obj.get("source_ref", "")
            target_id = obj.get("target_ref", "")
            source_name = id_to_name.get(source_id, source_id)
            target_name = id_to_name.get(target_id, target_id)
            text = relationship_to_text(obj, source_name=source_name, target_name=target_name)

            chunks.append(
                {
                    "id": f"{stix_id}::rel",
                    "source_stix_id": stix_id,
                    "text": text,
                    "name": f"{source_name} -> {target_name}",
                    "type": "relationship",
                    "entity_type": "Relationship",
                    "metadata": {
                        "stix_id": stix_id,
                        "stix_type": "relationship",
                        "entity_type": "Relationship",
                        "source_domain": source_domain_label,
                        "source_domains": source_domains,
                        "relationship_type": obj.get("relationship_type", "related-to"),
                        "source_ref": source_id,
                        "target_ref": target_id,
                    },
                }
            )
            continue

        text = stix_object_to_text(obj)
        name = obj.get("name", stix_id)
        entity_type = canonical_entity_type(stix_type)
        attack_ids = extract_attack_ids(text)
        cves = extract_cves_from_object(obj)
        kill_chain = flatten_kill_chain_phases(obj)

        windows = chunk_text(text=text, size=chunk_size, overlap=chunk_overlap)
        for idx, chunk_value in enumerate(windows):
            chunks.append(
                {
                    "id": f"{stix_id}::chunk::{idx}",
                    "source_stix_id": stix_id,
                    "text": chunk_value,
                    "name": name,
                    "type": stix_type,
                    "entity_type": entity_type,
                    "metadata": {
                        "stix_id": stix_id,
                        "stix_type": stix_type,
                        "entity_type": entity_type,
                        "source_domain": source_domain_label,
                        "source_domains": source_domains,
                        "name": name,
                        "chunk_index": idx,
                        "chunk_count": len(windows),
                        "attack_ids": attack_ids,
                        "cves": cves,
                        "kill_chain_phases": kill_chain,
                    },
                }
            )

    logger.info("Created %d chunks from %d STIX objects", len(chunks), len(objects))
    return chunks


def stix_objects_to_chunks(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible alias used by existing notebook imports."""
    return chunk_stix_objects(objects)


def prepare_chunks_from_mitre(force_update: bool = False) -> list[dict[str, Any]]:
    """One-call helper for ingestion + filtering + chunking."""
    ingestor = MITRECTIIngestor()
    ingestor.ensure_dataset(force_update=force_update)
    objects = ingestor.load_objects()
    filtered_objects = ingestor.filter_supported_objects(objects)
    return chunk_stix_objects(filtered_objects)


__all__ = [
    "chunk_stix_objects",
    "load_mitre_cti_bundle",
    "prepare_chunks_from_mitre",
    "stix_objects_to_chunks",
]
