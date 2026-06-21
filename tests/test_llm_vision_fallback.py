from __future__ import annotations

from src.llm import OllamaVisionGenerator


def test_vision_generator_falls_back_when_primary_fails(monkeypatch) -> None:
    calls: list[str] = []

    def fake_chat(self, model, prompt, image_paths, temperature=0.0):  # noqa: ANN001
        calls.append(model)
        if model == "qwen3.5:4b":
            raise RuntimeError("model not found")
        return "vision answer"

    monkeypatch.setattr(OllamaVisionGenerator, "_chat", fake_chat)

    generator = OllamaVisionGenerator(
        primary_model="qwen3.5:4b",
        fallback_model="qwen3.5:9b",
    )
    output = generator.generate(prompt="Analyze this image", image_paths=[])
    generator.close()

    assert output["response"] == "vision answer"
    assert output["model_used"] == "qwen3.5:9b"
    assert output["fallback_used"] is True
    assert calls == ["qwen3.5:4b", "qwen3.5:9b"]


def test_granite_guardian_alias_removed() -> None:
    import src.llm as llm_module

    assert hasattr(llm_module, "GraniteLLMJudge")
    assert not hasattr(llm_module, "GraniteGuardianJudge")
