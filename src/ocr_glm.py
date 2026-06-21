"""OCR helpers using Ollama CLI and glm-ocr."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .settings import SETTINGS
from .utils import OUTPUTS_DIR

logger = logging.getLogger(__name__)


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as file_handle:
        while True:
            chunk = file_handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(slots=True)
class OCRResult:
    """OCR result payload for one image."""

    image_path: str
    model: str
    text: str
    success: bool
    latency_seconds: float
    from_cache: bool
    cache_key: str
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "model": self.model,
            "text": self.text,
            "success": self.success,
            "latency_seconds": self.latency_seconds,
            "from_cache": self.from_cache,
            "cache_key": self.cache_key,
            "error_message": self.error_message,
        }


class GLMOCRClient:
    """OCR client that runs `ollama run glm-ocr:latest` with on-disk cache."""

    def __init__(
        self,
        model: str = SETTINGS.ocr_model,
        timeout_seconds: float = SETTINGS.ocr_timeout_seconds,
        cache_enabled: bool = SETTINGS.ocr_cache_enabled,
        cache_path: Path | None = None,
        instruction: str | None = None,
    ) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.cache_enabled = cache_enabled
        self.cache_path = cache_path or (OUTPUTS_DIR / "multimodal" / "glm_ocr_cache.json")
        self.instruction = (
            instruction
            or "Extract all visible text exactly. Keep line breaks. Do not add explanations."
        )

        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_enabled:
            self._cache = {}
            return

        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as file_handle:
                payload = json.load(file_handle)
            self._cache = payload if isinstance(payload, dict) else {}

    def _save_cache(self) -> None:
        if not self.cache_enabled:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as file_handle:
            json.dump(self._cache, file_handle, indent=2)

    def _cache_key(self, image_path: Path) -> str:
        file_hash = _hash_file(image_path)
        raw_key = f"{self.model}|{image_path.resolve()}|{file_hash}|{self.instruction}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def extract_text(self, image_path: str | Path, force_refresh: bool = False) -> OCRResult:
        """Extract OCR text from one image path using glm-ocr."""
        path = Path(image_path)
        resolved_path = str(path.resolve())
        if not path.exists():
            return OCRResult(
                image_path=resolved_path,
                model=self.model,
                text="",
                success=False,
                latency_seconds=0.0,
                from_cache=False,
                cache_key="",
                error_message=f"Image path does not exist: {resolved_path}",
            )
        if not _is_image_file(path):
            return OCRResult(
                image_path=resolved_path,
                model=self.model,
                text="",
                success=False,
                latency_seconds=0.0,
                from_cache=False,
                cache_key="",
                error_message=f"Unsupported image suffix: {path.suffix}",
            )

        cache_key = self._cache_key(path)
        if self.cache_enabled and (not force_refresh) and cache_key in self._cache:
            cached = self._cache[cache_key]
            return OCRResult(
                image_path=resolved_path,
                model=self.model,
                text=str(cached.get("text", "")),
                success=bool(cached.get("success", False)),
                latency_seconds=float(cached.get("latency_seconds", 0.0)),
                from_cache=True,
                cache_key=cache_key,
                error_message=str(cached.get("error_message", "")),
            )

        prompt = f"{resolved_path}\n{self.instruction}".strip()
        started = time.time()
        try:
            completed = subprocess.run(
                ["ollama", "run", self.model, prompt],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            latency = time.time() - started
            stdout = (completed.stdout or "").strip()
            stderr = (completed.stderr or "").strip()
            success = completed.returncode == 0 and bool(stdout)
            error_message = "" if success else (stderr or f"ollama exited with code {completed.returncode}")
            result = OCRResult(
                image_path=resolved_path,
                model=self.model,
                text=stdout,
                success=success,
                latency_seconds=latency,
                from_cache=False,
                cache_key=cache_key,
                error_message=error_message,
            )
        except Exception as error:  # noqa: BLE001
            latency = time.time() - started
            result = OCRResult(
                image_path=resolved_path,
                model=self.model,
                text="",
                success=False,
                latency_seconds=latency,
                from_cache=False,
                cache_key=cache_key,
                error_message=str(error),
            )

        if self.cache_enabled:
            self._cache[cache_key] = result.to_dict()
            self._save_cache()

        return result
