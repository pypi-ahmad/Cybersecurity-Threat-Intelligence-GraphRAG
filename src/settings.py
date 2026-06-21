"""Runtime configuration for the Threat Intelligence GraphRAG project."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Project-wide settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    # Models (Ollama)
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "qwen3-embedding:4b"
    embedding_num_gpu: int = 0
    generator_model: str = "granite4.1:8b"
    judge_model: str = "granite4.1:8b"
    ocr_model: str = "glm-ocr:latest"
    vision_model_primary: str = "qwen3.5:4b"
    vision_model_fallback: str = "qwen3.5:9b"
    ollama_timeout_seconds: float = 240.0
    ollama_keep_alive_generation: str = "30m"
    ollama_keep_alive_embedding: str = "0s"
    generation_max_tokens: int = 512
    judge_max_tokens: int = 256
    vision_max_tokens: int = 512
    vision_num_ctx: int = 16384
    vision_context_max_chars: int = 12000

    # Data scope
    # Comma-separated ATT&CK domains from: enterprise, mobile, ics.
    attack_domains: str = "enterprise,mobile,ics"

    # Chunking
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 150

    # Graph settings
    random_seed: int = 42
    default_graph_hops: int = 2
    min_community_size: int = 4

    # Vector store settings
    chroma_collection_name: str = "cti_stix_chunks"
    pinecone_index_name: str = "cybersecurity-cti-graphrag"
    pinecone_namespace: str = "threat-intel"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_api_key: str = ""

    # Evaluation settings
    retrieval_k: int = 10
    max_context_items: int = 18
    ocr_timeout_seconds: float = 180.0
    ocr_cache_enabled: bool = True

    @property
    def attack_domain_list(self) -> list[str]:
        """Return normalized ATT&CK domains selected for this run."""
        domains = [domain.strip().lower() for domain in self.attack_domains.split(",") if domain.strip()]
        # Preserve user order while deduplicating.
        seen: set[str] = set()
        ordered: list[str] = []
        for domain in domains:
            if domain not in seen:
                seen.add(domain)
                ordered.append(domain)
        return ordered


SETTINGS = Settings()
