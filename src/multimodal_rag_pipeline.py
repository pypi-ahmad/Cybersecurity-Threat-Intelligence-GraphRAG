"""Multimodal GraphRAG pipeline for cybersecurity threat intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph_builder import ThreatKnowledgeGraph
from .llm import GraniteLLMJudge, OllamaGenerator
from .multimodal_asset_builder import (
    MultimodalAsset,
    build_multimodal_assets,
    enrich_assets_with_ocr,
    multimodal_assets_to_records,
)
from .multimodal_retriever import MultimodalAssetRetriever, MultimodalHit, multimodal_hits_to_dict
from .retrieval import GraphRAGRetriever, RetrievalBundle, retrieval_bundle_to_dict


@dataclass(slots=True)
class MultimodalAnswer:
    """Structured output for multimodal threat-intelligence responses."""

    answer: str
    strategy: str
    context_text: str
    retrieved_ids: list[str]
    multimodal_asset_ids: list[str]
    retrieval: dict[str, Any]
    judge_scores: dict[str, Any]


class MultimodalThreatIntelAssistant:
    """GraphRAG assistant augmented with multimodal evidence retrieval.

    The assistant keeps text retrieval unchanged (GraphRAG local/global/hybrid),
    then retrieves cybersecurity visual/table artifacts relevant to the same query.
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
        self.generator = OllamaGenerator()
        self.judge = GraniteLLMJudge()

        self.assets: list[MultimodalAsset] = []
        if build_assets_on_init:
            self.assets = build_multimodal_assets(graph=self.graph)
            if self.enable_ocr:
                self.assets = enrich_assets_with_ocr(self.assets)
            self.index_assets(self.assets)

    def close(self) -> None:
        self.generator.close()
        self.judge.close()

    def index_assets(self, assets: list[MultimodalAsset]) -> None:
        """Index generated multimodal assets for retrieval."""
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
    def _build_multimodal_context_text(
        text_context: str,
        multimodal_hits: list[MultimodalHit],
        max_items: int = 6,
    ) -> str:
        lines = [text_context.strip(), "", "## Multimodal Threat Intelligence Evidence"]
        if not multimodal_hits:
            lines.append("- No multimodal assets retrieved.")
        else:
            for index, hit in enumerate(multimodal_hits[:max_items], start=1):
                lines.append(
                    f"[MM-{index}] {hit.title} ({hit.modality}) "
                    f"fused={hit.fused_score:.4f} path={hit.file_path}"
                )
                lines.append(hit.text)
                lines.append("")
        return "\n".join(lines).strip()

    @staticmethod
    def _text_retrieved_ids(bundle: RetrievalBundle) -> list[str]:
        return [
            str(hit.metadata.get("stix_id", hit.hit_id))
            for hit in bundle.vector_hits
        ]

    def answer(
        self,
        query: str,
        strategy: str = "hybrid",
        top_multimodal_assets: int = 4,
    ) -> MultimodalAnswer:
        """Answer a CTI question using text + multimodal retrieval context."""
        text_bundle = self._text_retrieve(query=query, strategy=strategy)
        text_context = self.text_retriever.build_context_text(text_bundle)

        multimodal_hits = self.asset_retriever.search(query=query, top_k=top_multimodal_assets)
        full_context = self._build_multimodal_context_text(
            text_context=text_context,
            multimodal_hits=multimodal_hits,
        )

        prompt = f"""
You are a cybersecurity threat intelligence analyst.
Use only the provided text and multimodal evidence.
If evidence is insufficient, explicitly state what is missing.
When relevant, tie findings to ATT&CK IDs, CVEs, threat actors, campaigns, malware, tools, and organizations.

Evidence:
{full_context}

Question:
{query}

Answer requirements:
- Keep the answer concise but complete.
- Cite concrete entities and relationships.
- Mention which multimodal artifact(s) support your claims when used.
""".strip()

        answer = self.generator.generate(prompt=prompt, temperature=0.0)
        judge_scores = self.judge.score(question=query, answer=answer, context=full_context)

        text_ids = self._text_retrieved_ids(text_bundle)
        multimodal_ids = [hit.asset_id for hit in multimodal_hits]

        retrieval_payload = {
            "text_retrieval": retrieval_bundle_to_dict(text_bundle),
            "multimodal_hits": multimodal_hits_to_dict(multimodal_hits),
        }

        return MultimodalAnswer(
            answer=answer,
            strategy=strategy,
            context_text=full_context,
            retrieved_ids=text_ids,
            multimodal_asset_ids=multimodal_ids,
            retrieval=retrieval_payload,
            judge_scores={
                "groundedness": judge_scores.groundedness,
                "relevance": judge_scores.relevance,
                "completeness": judge_scores.completeness,
                "hallucination_risk": judge_scores.hallucination_risk,
                "overall_quality": judge_scores.overall_quality,
                "rationale": judge_scores.rationale,
            },
        )


def multimodal_answer_to_dict(answer: MultimodalAnswer) -> dict[str, Any]:
    """Convert multimodal answer dataclass to JSON-compatible dict."""
    return {
        "answer": answer.answer,
        "strategy": answer.strategy,
        "context_text": answer.context_text,
        "retrieved_ids": answer.retrieved_ids,
        "multimodal_asset_ids": answer.multimodal_asset_ids,
        "retrieval": answer.retrieval,
        "judge_scores": answer.judge_scores,
    }
