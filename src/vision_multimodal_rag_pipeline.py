"""Vision-enhanced multimodal GraphRAG pipeline for CTI use-cases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .graph_builder import ThreatKnowledgeGraph
from .llm import GraniteLLMJudge, OllamaVisionGenerator
from .multimodal_asset_builder import (
    MultimodalAsset,
    build_multimodal_assets,
    enrich_assets_with_ocr,
    multimodal_assets_to_records,
)
from .multimodal_retriever import MultimodalAssetRetriever, MultimodalHit, multimodal_hits_to_dict
from .retrieval import GraphRAGRetriever, RetrievalBundle, retrieval_bundle_to_dict
from .settings import SETTINGS


@dataclass(slots=True)
class VisionMultimodalAnswer:
    """Structured answer from the vision multimodal pipeline."""

    answer: str
    strategy: str
    context_text: str
    retrieved_ids: list[str]
    multimodal_asset_ids: list[str]
    retrieval: dict[str, Any]
    judge_scores: dict[str, Any]
    vision_model_used: str
    vision_fallback_used: bool


class VisionMultimodalThreatIntelAssistant:
    """Multimodal assistant that grounds answers with image reasoning.

    Pipeline:
    1. Text GraphRAG retrieval.
    2. Multimodal asset retrieval (with OCR-enriched image metadata).
    3. Vision model answer generation using retrieved image assets.
    4. Granite judge scoring.
    """

    def __init__(
        self,
        graph: ThreatKnowledgeGraph,
        vector_store: Any,
        fusion_mode: str = "rrf",
        build_assets_on_init: bool = True,
        enable_ocr: bool = True,
    ) -> None:
        self.graph = graph
        self.vector_store = vector_store
        self.enable_ocr = enable_ocr

        self.text_retriever = GraphRAGRetriever(vector_store=vector_store, graph=graph)
        self.asset_retriever = MultimodalAssetRetriever(fusion_mode=fusion_mode)
        self.vision_generator = OllamaVisionGenerator()
        self.judge = GraniteLLMJudge()

        self.assets: list[MultimodalAsset] = []
        if build_assets_on_init:
            self.assets = build_multimodal_assets(graph=self.graph)
            if self.enable_ocr:
                self.assets = enrich_assets_with_ocr(self.assets)
            self.index_assets(self.assets)

    def close(self) -> None:
        self.vision_generator.close()
        self.judge.close()

    def index_assets(self, assets: list[MultimodalAsset]) -> None:
        """Index multimodal assets into dense+sparse retriever."""
        self.assets = assets
        records = multimodal_assets_to_records(assets)
        self.asset_retriever.index(records)

    def _text_retrieve(self, query: str, strategy: str) -> RetrievalBundle:
        if strategy == "local":
            return self.text_retriever.search_local(query=query)
        if strategy == "global":
            return self.text_retriever.search_global(query=query)
        return self.text_retriever.search_hybrid(query=query)

    @staticmethod
    def _build_multimodal_context(
        text_context: str,
        multimodal_hits: list[MultimodalHit],
        max_items: int = 6,
    ) -> str:
        lines = [text_context.strip(), "", "## Multimodal Evidence (With OCR)"]
        if not multimodal_hits:
            lines.append("- No multimodal assets retrieved.")
            return "\n".join(lines).strip()

        for index, hit in enumerate(multimodal_hits[:max_items], start=1):
            lines.append(
                f"[MM-{index}] {hit.title} ({hit.modality}) score={hit.fused_score:.4f} path={hit.file_path}"
            )
            ocr_status = hit.metadata.get("ocr_status", "not_run")
            if ocr_status:
                lines.append(f"OCR status: {ocr_status}")
            ocr_text = str(hit.metadata.get("ocr_text", "")).strip()
            if ocr_text:
                lines.append(f"OCR text excerpt: {ocr_text[:1200]}")
            lines.append(hit.text)
            lines.append("")

        return "\n".join(lines).strip()

    @staticmethod
    def _multimodal_image_paths(multimodal_hits: list[MultimodalHit]) -> list[str]:
        allowed_image_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
        image_paths: list[str] = []
        for hit in multimodal_hits:
            if hit.modality != "image":
                continue
            path = Path(hit.file_path)
            if path.exists() and path.suffix.lower() in allowed_image_suffixes:
                image_paths.append(str(path))
        return image_paths

    @staticmethod
    def _text_retrieved_ids(bundle: RetrievalBundle) -> list[str]:
        return [str(hit.metadata.get("stix_id", hit.hit_id)) for hit in bundle.vector_hits]

    @staticmethod
    def _build_vision_prompt(query: str, multimodal_context: str) -> str:
        return f"""
You are a cybersecurity threat intelligence analyst.
Use the provided text evidence and attached images to answer the question.
Ground claims in explicit entities and relationships:
Threat Actor, Malware, Vulnerability, CVE, Campaign, Tool, Technique, Organization.
If evidence is missing, state what is missing.

Context:
{multimodal_context}

Question:
{query}

Provide a concise but complete answer with bullet points when useful.
""".strip()

    def answer(
        self,
        query: str,
        strategy: str = "hybrid",
        top_multimodal_assets: int = 4,
    ) -> VisionMultimodalAnswer:
        """Answer query with vision-grounded multimodal retrieval."""
        text_bundle = self._text_retrieve(query=query, strategy=strategy)
        text_context = self.text_retriever.build_context_text(text_bundle)

        multimodal_hits = self.asset_retriever.search(query=query, top_k=top_multimodal_assets)
        multimodal_context = self._build_multimodal_context(text_context=text_context, multimodal_hits=multimodal_hits)
        if len(multimodal_context) > SETTINGS.vision_context_max_chars:
            multimodal_context = (
                multimodal_context[: SETTINGS.vision_context_max_chars].rstrip()
                + "\n\n[Context truncated for vision token budget.]"
            )
        image_paths = self._multimodal_image_paths(multimodal_hits)

        vision_prompt = self._build_vision_prompt(query=query, multimodal_context=multimodal_context)
        generation = self.vision_generator.generate(prompt=vision_prompt, image_paths=image_paths, temperature=0.0)
        answer_text = generation.get("response", "")
        vision_model_used = str(generation.get("model_used", ""))
        vision_fallback_used = bool(generation.get("fallback_used", False))

        judge_scores = self.judge.score(
            question=query,
            answer=answer_text,
            context=multimodal_context,
        )

        retrieval_payload = {
            "text_retrieval": retrieval_bundle_to_dict(text_bundle),
            "multimodal_hits": multimodal_hits_to_dict(multimodal_hits),
            "image_paths_used": image_paths,
        }

        return VisionMultimodalAnswer(
            answer=answer_text,
            strategy=strategy,
            context_text=multimodal_context,
            retrieved_ids=self._text_retrieved_ids(text_bundle),
            multimodal_asset_ids=[hit.asset_id for hit in multimodal_hits],
            retrieval=retrieval_payload,
            judge_scores={
                "groundedness": judge_scores.groundedness,
                "relevance": judge_scores.relevance,
                "completeness": judge_scores.completeness,
                "hallucination_risk": judge_scores.hallucination_risk,
                "overall_quality": judge_scores.overall_quality,
                "rationale": judge_scores.rationale,
            },
            vision_model_used=vision_model_used,
            vision_fallback_used=vision_fallback_used,
        )


def vision_multimodal_answer_to_dict(answer: VisionMultimodalAnswer) -> dict[str, Any]:
    """Serialize vision multimodal answer dataclass."""
    return {
        "answer": answer.answer,
        "strategy": answer.strategy,
        "context_text": answer.context_text,
        "retrieved_ids": answer.retrieved_ids,
        "multimodal_asset_ids": answer.multimodal_asset_ids,
        "retrieval": answer.retrieval,
        "judge_scores": answer.judge_scores,
        "vision_model_used": answer.vision_model_used,
        "vision_fallback_used": answer.vision_fallback_used,
    }
