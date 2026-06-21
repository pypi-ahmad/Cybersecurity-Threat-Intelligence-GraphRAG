from __future__ import annotations

from pathlib import Path

from src.ocr_glm import GLMOCRClient


class _Completed:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_glm_ocr_extract_and_cache(monkeypatch, tmp_path: Path) -> None:
    calls = {"count": 0}

    def fake_run(cmd, capture_output, text, timeout, check):  # noqa: ANN001
        calls["count"] += 1
        return _Completed(stdout="CVE-2024-9999\nT1566", stderr="", returncode=0)

    monkeypatch.setattr("src.ocr_glm.subprocess.run", fake_run)

    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    client = GLMOCRClient(
        model="glm-ocr:latest",
        cache_enabled=True,
        cache_path=tmp_path / "cache.json",
    )

    first = client.extract_text(image_path)
    second = client.extract_text(image_path)

    assert first.success is True
    assert first.from_cache is False
    assert "CVE-2024-9999" in first.text
    assert second.success is True
    assert second.from_cache is True
    assert calls["count"] == 1


def test_glm_ocr_skips_non_image_suffix(tmp_path: Path) -> None:
    path = tmp_path / "asset.txt"
    path.write_text("not an image", encoding="utf-8")
    client = GLMOCRClient(model="glm-ocr:latest", cache_enabled=False)
    result = client.extract_text(path)

    assert result.success is False
    assert "Unsupported image suffix" in result.error_message
