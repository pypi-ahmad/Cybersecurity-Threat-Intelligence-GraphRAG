"""Curated benchmark dataset generation for evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .settings import SETTINGS
from .ingestion import MITRECTIIngestor
from .utils import PROCESSED_DATA_DIR, extract_cves_from_object, extract_external_ids


def _pick_by_keyword(items: list[dict[str, Any]], keyword: str) -> dict[str, Any] | None:
    lowered = keyword.lower()
    for item in items:
        name = str(item.get("name", "")).lower()
        description = str(item.get("description", "")).lower()
        if lowered in name or lowered in description:
            return item
    return None


def _pick_first(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise RuntimeError("Cannot pick from an empty list while generating benchmark dataset")
    return items[0]


def _attack_id(obj: dict[str, Any]) -> str:
    for ext_id in extract_external_ids(obj):
        if ext_id.startswith("T") or ext_id.startswith("TA"):
            return ext_id
    return ""


def build_gold_queries(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct curated QA examples from ATT&CK objects."""
    intrusion_sets = [obj for obj in objects if obj.get("type") == "intrusion-set"]
    techniques = [obj for obj in objects if obj.get("type") == "attack-pattern"]
    campaigns = [obj for obj in objects if obj.get("type") == "campaign"]
    malware = [obj for obj in objects if obj.get("type") == "malware"]
    tools = [obj for obj in objects if obj.get("type") == "tool"]
    organizations = [obj for obj in objects if obj.get("type") == "identity"]
    vulnerabilities = [obj for obj in objects if obj.get("type") == "vulnerability"]

    actor = _pick_by_keyword(intrusion_sets, "apt29") or _pick_first(intrusion_sets)
    actor2 = _pick_by_keyword(intrusion_sets, "lazarus") or _pick_first(intrusion_sets[1:] or intrusion_sets)
    phishing_technique = _pick_by_keyword(techniques, "phishing") or _pick_first(techniques)
    supply_chain_technique = _pick_by_keyword(techniques, "supply chain") or _pick_first(techniques)
    persistence_technique = _pick_by_keyword(techniques, "scheduled task") or _pick_first(techniques)
    campaign = _pick_first(campaigns) if campaigns else actor
    malware_item = _pick_by_keyword(malware, "ransom") or _pick_first(malware)
    tool_item = _pick_by_keyword(tools, "powershell") or _pick_first(tools)
    organization = _pick_first(organizations) if organizations else actor
    vulnerability = _pick_first(vulnerabilities) if vulnerabilities else phishing_technique

    cve_candidates = []
    for obj in objects:
        cve_candidates.extend(extract_cves_from_object(obj))
    cve_candidates = sorted(set(cve_candidates))
    cve_id = cve_candidates[0] if cve_candidates else "CVE-UNKNOWN"

    queries = [
        {
            "query_id": "q001",
            "question": f"Map {phishing_technique.get('name')} to MITRE ATT&CK and explain where it fits.",
            "reference_answer": (
                f"{phishing_technique.get('name')} is a MITRE ATT&CK technique"
                f" with ATT&CK ID {_attack_id(phishing_technique) or 'unknown'}. "
                "It should be interpreted in the context of its listed kill-chain phases and related actor usage."
            ),
            "relevant_ids": [phishing_technique.get("id", "")],
            "tags": ["mitre", "technique"],
        },
        {
            "query_id": "q002",
            "question": f"What relationships does threat actor {actor.get('name')} have in ATT&CK data?",
            "reference_answer": (
                f"{actor.get('name')} is modeled as a threat actor (intrusion-set). "
                "Its ATT&CK relationships typically connect it to techniques, malware, tools, or campaigns through 'uses' and related edges."
            ),
            "relevant_ids": [actor.get("id", "")],
            "tags": ["threat_actor", "relationships"],
        },
        {
            "query_id": "q003",
            "question": f"How can campaign {campaign.get('name')} be analyzed in a graph view?",
            "reference_answer": (
                f"Campaign {campaign.get('name')} should be analyzed as a hub linked to actors, malware, tools, and techniques. "
                "Graph neighborhood expansion reveals associated operational patterns and dependencies."
            ),
            "relevant_ids": [campaign.get("id", "")],
            "tags": ["campaign", "analysis"],
        },
        {
            "query_id": "q004",
            "question": f"Show how CVE {cve_id} links to ATT&CK entities.",
            "reference_answer": (
                f"{cve_id} should appear as a CVE node linked from ATT&CK entities that reference it. "
                "These links provide a vulnerability-to-technique or vulnerability-to-malware context for threat analysis."
            ),
            "relevant_ids": [f"cve::{cve_id}"],
            "tags": ["cve", "linkage"],
        },
        {
            "query_id": "q005",
            "question": f"Which malware information is available for {malware_item.get('name')}?",
            "reference_answer": (
                f"{malware_item.get('name')} is represented as a malware entity in ATT&CK with descriptive context, "
                "plus graph relationships to actors, campaigns, or techniques where available."
            ),
            "relevant_ids": [malware_item.get("id", "")],
            "tags": ["malware"],
        },
        {
            "query_id": "q006",
            "question": f"What is known about tool usage for {tool_item.get('name')}?",
            "reference_answer": (
                f"{tool_item.get('name')} is represented as a tool entity and may connect to threat actors or techniques through usage relationships."
            ),
            "relevant_ids": [tool_item.get("id", "")],
            "tags": ["tool", "relationships"],
        },
        {
            "query_id": "q007",
            "question": f"Explain persistence technique {persistence_technique.get('name')} and its ATT&CK mapping.",
            "reference_answer": (
                f"{persistence_technique.get('name')} is an ATT&CK technique"
                f" ({_attack_id(persistence_technique) or 'unknown'}). "
                "Its mapping is defined by ATT&CK external IDs and kill-chain phase metadata."
            ),
            "relevant_ids": [persistence_technique.get("id", "")],
            "tags": ["mitre", "persistence"],
        },
        {
            "query_id": "q008",
            "question": f"How does {supply_chain_technique.get('name')} relate to campaign behavior?",
            "reference_answer": (
                f"{supply_chain_technique.get('name')} can be linked to campaign analysis through graph relationships that connect campaigns, actors, and techniques."
            ),
            "relevant_ids": [supply_chain_technique.get("id", ""), campaign.get("id", "")],
            "tags": ["campaign", "technique"],
        },
        {
            "query_id": "q009",
            "question": f"Provide a threat actor vs malware linkage summary for {actor2.get('name')}.",
            "reference_answer": (
                f"{actor2.get('name')} can be analyzed via graph relationships to associated malware and tool entities, "
                "supporting actor capability profiling."
            ),
            "relevant_ids": [actor2.get("id", ""), malware_item.get("id", "")],
            "tags": ["threat_actor", "malware"],
        },
        {
            "query_id": "q010",
            "question": f"What organization context exists for {organization.get('name')} in ATT&CK?",
            "reference_answer": (
                f"{organization.get('name')} appears as an organization/identity entity when present, "
                "providing context that can be connected to campaign or targeting analysis."
            ),
            "relevant_ids": [organization.get("id", "")],
            "tags": ["organization"],
        },
        {
            "query_id": "q011",
            "question": f"Summarize vulnerability context for {vulnerability.get('name')}.",
            "reference_answer": (
                f"{vulnerability.get('name')} is represented as a vulnerability-related entity where ATT&CK data includes it, "
                "and may map to extracted CVE nodes and linked graph entities."
            ),
            "relevant_ids": [vulnerability.get("id", "")],
            "tags": ["vulnerability"],
        },
        {
            "query_id": "q012",
            "question": "When is simple vector retrieval enough, and when is graph expansion better in threat intelligence?",
            "reference_answer": (
                "Vector retrieval is enough for direct fact lookup on a single entity. "
                "Graph expansion is better when questions require multi-hop relationships across actors, campaigns, malware, tools, techniques, and CVEs."
            ),
            "relevant_ids": [actor.get("id", ""), phishing_technique.get("id", ""), campaign.get("id", "")],
            "tags": ["methodology", "graphrag"],
        },
    ]

    for query in queries:
        query["relevant_ids"] = [item for item in query["relevant_ids"] if item]

    return queries


def generate_and_save_gold_qa(output_path: Path | None = None) -> Path:
    """Generate benchmark queries and save them to disk."""
    ingestor = MITRECTIIngestor()
    ingestor.ensure_dataset(force_update=False)
    objects = ingestor.filter_supported_objects(ingestor.load_objects())
    queries = build_gold_queries(objects)

    payload = {
        "metadata": {
            "name": "Threat Intelligence GraphRAG Gold QA",
            "description": "Curated benchmark generated from MITRE ATT&CK STIX objects.",
            "attack_domains": SETTINGS.attack_domain_list,
            "num_queries": len(queries),
        },
        "queries": queries,
    }

    path = output_path or (PROCESSED_DATA_DIR / "gold_qa.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2)
    return path
