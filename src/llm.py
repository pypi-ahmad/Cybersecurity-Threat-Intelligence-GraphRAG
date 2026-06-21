"""LLM generation and judging helpers using Ollama-hosted Granite models."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import httpx

from .schemas import JudgeScores
from .settings import SETTINGS

logger = logging.getLogger(__name__)


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Best-effort extraction of the first JSON object from model output."""
    raw = raw.strip()
    if not raw:
        return {}

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        snippet = raw[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            return {}
    return {}


class OllamaGenerator:
    """Text generation client for Granite responses."""

    def __init__(
        self,
        model: str = SETTINGS.generator_model,
        base_url: str = SETTINGS.ollama_base_url,
        timeout_seconds: float = 240.0,
        max_tokens: int = SETTINGS.generation_max_tokens,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_seconds)

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        """Generate a deterministic response from the configured model."""
        response = self._client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": SETTINGS.ollama_keep_alive_generation,
                "options": {"temperature": temperature, "num_predict": self.max_tokens},
            },
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaGenerator":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class GraniteLLMJudge:
    """LLM-as-a-judge scoring using Granite generation models."""

    def __init__(
        self,
        model: str = SETTINGS.judge_model,
        base_url: str = SETTINGS.ollama_base_url,
        timeout_seconds: float = 240.0,
        max_tokens: int = SETTINGS.judge_max_tokens,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_seconds)

    def score(self, question: str, answer: str, context: str) -> JudgeScores:
        """Score answer quality across groundedness and relevance dimensions."""
        prompt = f"""
You are a strict cybersecurity QA judge.
Score the answer based ONLY on the supplied context and question.
Return JSON with numeric values in [0,1]:
{{
  "groundedness": float,
  "relevance": float,
  "completeness": float,
  "hallucination_risk": float,
  "overall_quality": float,
  "rationale": "brief explanation"
}}

Question:
{question}

Context:
{context[:12000]}

Answer:
{answer}
""".strip()

        response = self._client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": SETTINGS.ollama_keep_alive_generation,
                "format": "json",
                "options": {"temperature": 0.0, "num_predict": self.max_tokens},
            },
        )
        response.raise_for_status()

        raw = response.json().get("response", "")
        payload = _extract_json_object(raw)

        def _clip(name: str, default: float) -> float:
            value = payload.get(name, default)
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = default
            return max(0.0, min(1.0, value))

        return JudgeScores(
            groundedness=_clip("groundedness", 0.0),
            relevance=_clip("relevance", 0.0),
            completeness=_clip("completeness", 0.0),
            hallucination_risk=_clip("hallucination_risk", 1.0),
            overall_quality=_clip("overall_quality", 0.0),
            rationale=str(payload.get("rationale", "")),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GraniteLLMJudge":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class OllamaVisionGenerator:
    """Vision-capable generation client with primary->fallback model routing."""

    def __init__(
        self,
        primary_model: str = SETTINGS.vision_model_primary,
        fallback_model: str = SETTINGS.vision_model_fallback,
        base_url: str = SETTINGS.ollama_base_url,
        timeout_seconds: float = SETTINGS.ollama_timeout_seconds,
        max_tokens: int = SETTINGS.vision_max_tokens,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_seconds)

    @staticmethod
    def _encode_image_base64(image_path: str | Path) -> str:
        path = Path(image_path)
        with open(path, "rb") as file_handle:
            content = file_handle.read()
        return base64.b64encode(content).decode("utf-8")

    def _chat(
        self,
        model: str,
        prompt: str,
        image_paths: list[str],
        temperature: float = 0.0,
    ) -> str:
        images = [self._encode_image_base64(path) for path in image_paths]

        response = self._client.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "think": False,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": images,
                    }
                ],
                "stream": False,
                "keep_alive": SETTINGS.ollama_keep_alive_generation,
                "options": {
                    "temperature": temperature,
                    "num_predict": self.max_tokens,
                    "num_ctx": SETTINGS.vision_num_ctx,
                },
            },
        )
        response.raise_for_status()
        payload = response.json()
        message = payload.get("message", {}) if isinstance(payload, dict) else {}
        content = str(message.get("content", "")).strip()
        if content:
            return content
        # Fallback for models that return text in `thinking` even when `think=False`.
        return str(message.get("thinking", "")).strip()

    def generate(
        self,
        prompt: str,
        image_paths: list[str],
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Generate image-grounded response with fallback model routing."""
        models = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models.append(self.fallback_model)

        last_error: Exception | None = None
        for index, model in enumerate(models):
            try:
                response_text = self._chat(
                    model=model,
                    prompt=prompt,
                    image_paths=image_paths,
                    temperature=temperature,
                )
                return {
                    "response": response_text,
                    "model_used": model,
                    "fallback_used": index > 0,
                }
            except Exception as error:  # noqa: BLE001
                last_error = error
                logger.warning("Vision model call failed for '%s': %s", model, error)

        raise RuntimeError(f"All vision model attempts failed: {last_error}") from last_error

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaVisionGenerator":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
