from __future__ import annotations

from pathlib import Path

from src.multimodal_asset_builder import (
    build_multimodal_assets,
    enrich_assets_with_ocr,
    multimodal_assets_to_records,
)
from src.multimodal_retriever import MultimodalAssetRetriever
from src.ocr_glm import OCRResult


class _DummyGraph:
    @staticmethod
    def threat_actor_relationship_graph():
        return {
            "nodes": [
                {"id": "intrusion-set--001", "name": "APT Example", "entity_type": "Threat Actor"},
                {"id": "attack-pattern--001", "name": "Phishing", "entity_type": "Technique"},
            ],
            "edges": [
                {"source": "intrusion-set--001", "target": "attack-pattern--001", "relationship": "uses"},
            ],
        }

    @staticmethod
    def campaign_analysis_graph():
        return {
            "nodes": [
                {"id": "campaign--001", "name": "Operation Demo", "entity_type": "Campaign"},
                {"id": "intrusion-set--001", "name": "APT Example", "entity_type": "Threat Actor"},
            ],
            "edges": [
                {"source": "intrusion-set--001", "target": "campaign--001", "relationship": "attributed-to"},
            ],
        }

    @staticmethod
    def cve_linkage_graph():
        return {
            "nodes": [
                {"id": "attack-pattern--001", "name": "Phishing", "entity_type": "Technique"},
                {"id": "cve::CVE-2024-12345", "name": "CVE-2024-12345", "entity_type": "CVE"},
            ],
            "edges": [
                {"source": "attack-pattern--001", "target": "cve::CVE-2024-12345", "relationship": "references-cve"},
            ],
        }

    @staticmethod
    def mitre_attack_mapping():
        return {"attack-pattern--001": ["T1566"], "attack-pattern--002": ["T1190"]}


class _DummyEmbedder:
    def __enter__(self) -> "_DummyEmbedder":
        return self

    def __exit__(self, *args) -> None:
        return None

    @staticmethod
    def embed_documents(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    1.0 if "cve" in lowered else 0.0,
                    1.0 if "campaign" in lowered else 0.0,
                    1.0 if "actor" in lowered else 0.0,
                ]
            )
        return vectors

    @staticmethod
    def embed_query(query):
        lowered = query.lower()
        return [
            1.0 if "cve" in lowered else 0.0,
            1.0 if "campaign" in lowered else 0.0,
            1.0 if "actor" in lowered else 0.0,
        ]


def test_multimodal_asset_builder_creates_files_and_records(tmp_path: Path) -> None:
    assets = build_multimodal_assets(graph=_DummyGraph(), output_dir=tmp_path)
    assert len(assets) >= 4

    for asset in assets:
        assert asset.asset_id.startswith("mm_asset_")
        assert Path(asset.file_path).exists()

    records = multimodal_assets_to_records(assets)
    assert len(records) == len(assets)
    assert all("metadata" in record for record in records)
    assert any("cve" in record["text"].lower() for record in records)


def test_multimodal_retriever_returns_ranked_assets(monkeypatch) -> None:
    monkeypatch.setattr("src.multimodal_retriever.OllamaEmbedder", lambda: _DummyEmbedder())

    retriever = MultimodalAssetRetriever(fusion_mode="rrf")
    retriever.index(
        [
            {
                "id": "mm_asset_cve_table",
                "text": "CVE linkage table for campaign exploitation evidence.",
                "metadata": {
                    "modality": "table",
                    "title": "CVE Table",
                    "file_path": "outputs/mm_cve_table.csv",
                },
            },
            {
                "id": "mm_asset_actor_graph",
                "text": "Threat actor relationship graph with ATT&CK technique links.",
                "metadata": {
                    "modality": "image",
                    "title": "Actor Graph",
                    "file_path": "outputs/mm_actor_graph.png",
                },
            },
        ]
    )

    hits = retriever.search("Show CVE campaign evidence", top_k=2)
    assert len(hits) == 2
    assert hits[0].asset_id in {"mm_asset_cve_table", "mm_asset_actor_graph"}
    assert hits[0].fused_score >= hits[1].fused_score


class _DummyOCRClient:
    @staticmethod
    def extract_text(image_path: str):
        return OCRResult(
            image_path=image_path,
            model="glm-ocr:latest",
            text="Extracted text from image: T1566 CVE-2024-12345",
            success=True,
            latency_seconds=0.1,
            from_cache=False,
            cache_key="demo",
            error_message="",
        )


def test_multimodal_assets_can_be_ocr_enriched(tmp_path: Path) -> None:
    assets = build_multimodal_assets(graph=_DummyGraph(), output_dir=tmp_path)
    enriched = enrich_assets_with_ocr(assets, ocr_client=_DummyOCRClient())

    image_assets = [asset for asset in enriched if asset.modality == "image"]
    assert image_assets
    assert any(asset.ocr_status == "ok" for asset in image_assets)
    assert any("CVE-2024-12345" in asset.ocr_text for asset in image_assets)
