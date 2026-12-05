"""Full-page VLM reader adapter contract (implemented in Sprint 2)."""

from __future__ import annotations

from pathlib import Path

from exam_ml.config.schemas import ModelConfig
from exam_ml.models.base import TranscriptionResult


class VLMReader:
    """Unified adapter for Qwen3-VL-4B/8B and Gemma 4 E4B full-page inference."""

    def __init__(self, config: ModelConfig, *, device: str = "auto") -> None:
        self.config = config
        self.device = device

    def predict_page(self, image_path: Path, *, prompt: str | None = None) -> TranscriptionResult:
        """Load and run configured VLM reader (Sprint 2 implementation)."""
        _ = prompt or self.config.diplomatic_prompt
        raise NotImplementedError(
            f"VLM inference for {self.config.hf_model_id} is scheduled for Sprint 2 "
            f"(input image: {image_path})."
        )
