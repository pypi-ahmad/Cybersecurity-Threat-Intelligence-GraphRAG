from __future__ import annotations

from src.chunking import chunk_stix_objects, stix_objects_to_chunks
from src.graph_builder import ThreatKnowledgeGraph


def _sample_objects() -> list[dict]:
    return [
        {
            "type": "intrusion-set",
            "id": "intrusion-set--001",
            "name": "APT Example",
            "description": "Example threat actor using phishing.",
            "external_references": [{"external_id": "G9999"}],
        },
        {
            "type": "attack-pattern",
            "id": "attack-pattern--001",
            "name": "Phishing",
            "description": "Phishing with CVE-2024-12345 evidence.",
            "external_references": [{"external_id": "T1566"}],
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "initial-access"}],
        },
        {
            "type": "malware",
            "id": "malware--001",
            "name": "ExampleMal",
            "description": "Malware sample",
        },
        {
            "type": "relationship",
            "id": "relationship--001",
            "source_ref": "intrusion-set--001",
            "target_ref": "attack-pattern--001",
            "relationship_type": "uses",
            "description": "Actor uses phishing",
        },
    ]


def test_chunking_alias_and_fields() -> None:
    objects = _sample_objects()
    chunks = chunk_stix_objects(objects)
    chunks_alias = stix_objects_to_chunks(objects)

    assert len(chunks) > 0
    assert len(chunks_alias) == len(chunks)

    first = chunks[0]
    assert "id" in first
    assert "text" in first
    assert "metadata" in first
    assert "source_domain" in first["metadata"]
    assert "source_domains" in first["metadata"]


def test_graph_build_adds_cve_linkages() -> None:
    graph = ThreatKnowledgeGraph().build(_sample_objects())

    assert "attack-pattern--001" in graph.graph
    assert "intrusion-set--001" in graph.graph

    cve_nodes = [
        node
        for node, data in graph.graph.nodes(data=True)
        if data.get("entity_type") == "CVE"
    ]
    assert "cve::CVE-2024-12345" in cve_nodes
    assert graph.graph.has_edge("attack-pattern--001", "cve::CVE-2024-12345")

    communities = graph.detect_communities(min_size=1)
    assert len(communities) >= 1
