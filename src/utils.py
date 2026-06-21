"""Shared paths, constants, and parsing utilities for CTI GraphRAG."""

from __future__ import annotations

import random
import re
from typing import Any, Iterable

import numpy as np

from .settings import SETTINGS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = SETTINGS.project_root
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
GRAPHS_DIR = PROJECT_ROOT / "graphs"
EVALUATIONS_DIR = PROJECT_ROOT / "evaluations"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

MITRE_CTI_DIR = RAW_DATA_DIR / "mitre-cti"
MITRE_ENTERPRISE_ATTACK_PATH = MITRE_CTI_DIR / "enterprise-attack" / "enterprise-attack.json"
MITRE_MOBILE_ATTACK_PATH = MITRE_CTI_DIR / "mobile-attack" / "mobile-attack.json"
MITRE_ICS_ATTACK_PATH = MITRE_CTI_DIR / "ics-attack" / "ics-attack.json"

ATTACK_DOMAIN_TO_BUNDLE_PATH: dict[str, Path] = {
    "enterprise": MITRE_ENTERPRISE_ATTACK_PATH,
    "mobile": MITRE_MOBILE_ATTACK_PATH,
    "ics": MITRE_ICS_ATTACK_PATH,
}


# ---------------------------------------------------------------------------
# CTI entity mappings
# ---------------------------------------------------------------------------
CANONICAL_STIX_TO_ENTITY: dict[str, str] = {
    "intrusion-set": "Threat Actor",
    "malware": "Malware",
    "vulnerability": "Vulnerability",
    "campaign": "Campaign",
    "tool": "Tool",
    "attack-pattern": "Technique",
    "identity": "Organization",
}

# Keep tactics to support ATT&CK mapping context, even though it is not one of
# the user-facing canonical entities.
SUPPORTED_STIX_TYPES: set[str] = set(CANONICAL_STIX_TO_ENTITY) | {
    "relationship",
    "x-mitre-tactic",
    "course-of-action",
}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
CVE_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", flags=re.IGNORECASE)
ATTACK_TECHNIQUE_PATTERN = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
ATTACK_TACTIC_PATTERN = re.compile(r"\bTA\d{4}\b")


def ensure_dirs() -> None:
    """Create all project directories used by the pipeline."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        GRAPHS_DIR,
        EVALUATIONS_DIR,
        OUTPUTS_DIR,
        CHROMA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def validate_attack_domains(domains: Iterable[str]) -> list[str]:
    """Validate and normalize ATT&CK domains in stable order."""
    normalized = [domain.strip().lower() for domain in domains if domain and domain.strip()]
    supported = set(ATTACK_DOMAIN_TO_BUNDLE_PATH)
    unknown = sorted(set(normalized) - supported)
    if unknown:
        raise ValueError(
            "Unsupported ATT&CK domain(s): "
            f"{unknown}. Supported values are: {sorted(supported)}."
        )
    if not normalized:
        raise ValueError(
            "No ATT&CK domains configured. Set at least one domain from: "
            f"{sorted(supported)}."
        )

    seen: set[str] = set()
    ordered: list[str] = []
    for domain in normalized:
        if domain not in seen:
            seen.add(domain)
            ordered.append(domain)
    return ordered


def set_global_seed(seed: int = SETTINGS.random_seed) -> None:
    """Set deterministic seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def canonical_entity_type(stix_type: str) -> str:
    """Map a STIX type to one of the canonical graph entity families."""
    return CANONICAL_STIX_TO_ENTITY.get(stix_type, "Other")


def normalize_whitespace(text: str) -> str:
    """Normalize repeated spaces and blank lines for stable chunk text."""
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    return collapsed


def extract_cves_from_text(text: str) -> list[str]:
    """Extract CVE identifiers from free text."""
    return sorted({match.upper() for match in CVE_PATTERN.findall(text or "")})


def extract_attack_ids(text: str) -> list[str]:
    """Extract ATT&CK technique/tactic identifiers from text."""
    ids = set(ATTACK_TECHNIQUE_PATTERN.findall(text or ""))
    ids.update(ATTACK_TACTIC_PATTERN.findall(text or ""))
    return sorted(ids)


def extract_external_ids(obj: dict[str, Any]) -> list[str]:
    """Collect external IDs from STIX external references."""
    external_ids: set[str] = set()
    for ref in obj.get("external_references", []):
        external_id = ref.get("external_id")
        if external_id:
            external_ids.add(str(external_id).strip())
    return sorted(external_ids)


def extract_cves_from_object(obj: dict[str, Any]) -> list[str]:
    """Extract CVEs from a STIX object's references and description."""
    text_fields = [obj.get("description", "")]
    text_fields.extend(extract_external_ids(obj))
    merged = "\n".join(field for field in text_fields if field)
    return extract_cves_from_text(merged)


def flatten_kill_chain_phases(obj: dict[str, Any]) -> list[str]:
    """Return readable kill-chain entries for ATT&CK techniques."""
    phases = []
    for phase in obj.get("kill_chain_phases", []):
        kill_chain_name = phase.get("kill_chain_name", "")
        phase_name = phase.get("phase_name", "")
        if phase_name:
            phases.append(f"{kill_chain_name}:{phase_name}" if kill_chain_name else phase_name)
    return phases


def stix_object_to_text(obj: dict[str, Any]) -> str:
    """Convert a STIX object into retrieval-friendly natural language text."""
    stix_type = obj.get("type", "unknown")
    canonical_type = canonical_entity_type(stix_type)
    name = obj.get("name") or obj.get("id", "Unnamed")
    description = normalize_whitespace(obj.get("description", ""))
    stix_id = obj.get("id", "")

    sections = [f"Entity Type: {canonical_type}", f"STIX Type: {stix_type}", f"Name: {name}"]
    if stix_id:
        sections.append(f"STIX ID: {stix_id}")
    if description:
        sections.append(f"Description: {description}")

    external_ids = extract_external_ids(obj)
    if external_ids:
        sections.append(f"External IDs: {', '.join(external_ids[:12])}")

    attack_ids = extract_attack_ids("\n".join(external_ids + [description]))
    if attack_ids:
        sections.append(f"ATT&CK IDs: {', '.join(attack_ids[:12])}")

    cves = extract_cves_from_object(obj)
    if cves:
        sections.append(f"CVEs: {', '.join(cves[:12])}")

    phases = flatten_kill_chain_phases(obj)
    if phases:
        sections.append(f"Kill Chain Phases: {', '.join(phases[:12])}")

    platforms = obj.get("x_mitre_platforms", [])
    if platforms:
        sections.append(f"Platforms: {', '.join(platforms[:12])}")

    sectors = obj.get("sectors", [])
    if sectors:
        sections.append(f"Sectors: {', '.join(sectors[:12])}")

    return "\n".join(sections)


def relationship_to_text(relationship: dict[str, Any], source_name: str, target_name: str) -> str:
    """Render a relationship edge as plain language for embedding."""
    rel_type = relationship.get("relationship_type", "related-to")
    desc = normalize_whitespace(relationship.get("description", ""))
    statement = f"{source_name} --[{rel_type}]--> {target_name}"
    if desc:
        statement = f"{statement}. Details: {desc}"
    return statement


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text by character windows with overlap, preserving order."""
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += size - overlap
    return chunks


def safe_filename(value: str) -> str:
    """Create a filesystem-safe filename from free text."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    """Remove duplicates while preserving input order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
