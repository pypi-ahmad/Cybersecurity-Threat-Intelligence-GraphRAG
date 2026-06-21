from __future__ import annotations

from src.ingestion import MITRECTIIngestor
from src.utils import validate_attack_domains


def test_validate_attack_domains_order_and_dedup() -> None:
    domains = validate_attack_domains(["enterprise", "mobile", "enterprise", "ics"])
    assert domains == ["enterprise", "mobile", "ics"]


def test_validate_attack_domains_rejects_unknown() -> None:
    try:
        validate_attack_domains(["enterprise", "unknown"])
    except ValueError as exc:
        assert "Unsupported ATT&CK domain" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown ATT&CK domain")


def test_validate_attack_domains_rejects_empty() -> None:
    try:
        validate_attack_domains([])
    except ValueError as exc:
        assert "No ATT&CK domains configured" in str(exc)
    else:
        raise AssertionError("Expected ValueError for empty ATT&CK domains")


def test_deduplicate_objects_merges_domain_provenance_and_references() -> None:
    objects = [
        {
            "id": "attack-pattern--123",
            "type": "attack-pattern",
            "name": "Example Technique",
            "description": "short",
            "external_references": [
                {"source_name": "mitre-attack", "external_id": "T0001", "url": "https://a"}
            ],
            "_source_domains": ["enterprise"],
            "_source_domain": "enterprise",
        },
        {
            "id": "attack-pattern--123",
            "type": "attack-pattern",
            "name": "Example Technique",
            "description": "much longer description",
            "external_references": [
                {"source_name": "mitre-attack", "external_id": "T0001", "url": "https://a"},
                {"source_name": "mitre-attack", "external_id": "T0001", "url": "https://b"},
            ],
            "_source_domains": ["mobile"],
            "_source_domain": "mobile",
        },
    ]

    deduped = MITRECTIIngestor.deduplicate_objects(objects)
    assert len(deduped) == 1

    merged = deduped[0]
    assert merged["_source_domains"] == ["enterprise", "mobile"]
    assert merged["_source_domain"] == "enterprise,mobile"
    assert merged["description"] == "much longer description"
    assert len(merged["external_references"]) == 2
