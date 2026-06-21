from __future__ import annotations

from pathlib import Path

from src.multimodal_retriever import MultimodalHit
from src.schemas import GraphContext, JudgeScores, RetrievalBundle, RetrievalHit
from src.vision_multimodal_rag_pipeline import VisionMultimodalThreatIntelAssistant


class _DummyTextRetriever:
    @staticmethod
    def search_hybrid(query: str) -> RetrievalBundle:
        return RetrievalBundle(
            strategy="hybrid",
            vector_hits=[
                RetrievalHit(
                    hit_id="attack-pattern--001::chunk::0",
                    text="Technique T1566 evidence.",
                    score=0.9,
                    source="vector",
                    metadata={"stix_id": "attack-pattern--001"},
                )
            ],
            graph_context=GraphContext(nodes=[], edges=[]),
            global_context=[],
        )

    @staticmethod
    def build_context_text(bundle: RetrievalBundle) -> str:
        return "Vector evidence: T1566"


class _DummyAssetRetriever:
    def __init__(self, image_path: str) -> None:
        self.image_path = image_path

    def search(self, query: str, top_k: int = 4):
        return [
            MultimodalHit(
                asset_id="mm_asset_1",
                text="Asset with OCR CVE-2024-1111",
                modality="image",
                title="Threat chart",
                file_path=self.image_path,
                fused_score=0.8,
                dense_score=0.7,
                sparse_score=0.9,
                metadata={"ocr_status": "ok", "ocr_text": "CVE-2024-1111"},
            )
        ]


class _DummyVisionGenerator:
    @staticmethod
    def generate(prompt: str, image_paths: list[str], temperature: float = 0.0):
        return {
            "response": "Vision-grounded answer",
            "model_used": "qwen3.5:4b",
            "fallback_used": False,
        }

    @staticmethod
    def close() -> None:
        return None


class _DummyJudge:
    @staticmethod
    def score(question: str, answer: str, context: str) -> JudgeScores:
        return JudgeScores(
            groundedness=0.9,
            relevance=0.88,
            completeness=0.85,
            hallucination_risk=0.1,
            overall_quality=0.87,
            rationale="good",
        )

    @staticmethod
    def close() -> None:
        return None


def test_vision_multimodal_assistant_returns_model_trace(tmp_path: Path) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    assistant = VisionMultimodalThreatIntelAssistant.__new__(VisionMultimodalThreatIntelAssistant)
    assistant.graph = None
    assistant.vector_store = None
    assistant.enable_ocr = True
    assistant.text_retriever = _DummyTextRetriever()
    assistant.asset_retriever = _DummyAssetRetriever(str(image))
    assistant.vision_generator = _DummyVisionGenerator()
    assistant.judge = _DummyJudge()
    assistant.assets = []

    result = assistant.answer("Analyze campaign image evidence", strategy="hybrid", top_multimodal_assets=1)

    assert result.answer == "Vision-grounded answer"
    assert result.vision_model_used == "qwen3.5:4b"
    assert result.vision_fallback_used is False
    assert len(result.multimodal_asset_ids) == 1
