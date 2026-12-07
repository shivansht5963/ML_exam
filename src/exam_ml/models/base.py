"""Core reader protocol and prediction data contracts."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class ConfidenceTier(str, Enum):
    """Confidence-gated HITL routing tiers."""

    AUTO_APPROVED = "AUTO_APPROVED"
    ESCALATE = "ESCALATE"
    FLAGGED_FOR_TEACHER = "FLAGGED_FOR_TEACHER"


class PageTranscription(BaseModel):
    """Text and run metadata returned before optional confidence calibration."""

    sample_id: str
    image_path: str
    predicted_text: str
    model_name: str
    latency_ms: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptionResult(PageTranscription):
    """A scored prediction for the confidence routing and inspection workflow."""

    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_tier: ConfidenceTier


@runtime_checkable
class BaseReader(Protocol):
    """Uniform interface implemented by all full-page handwriting VLM readers."""

    def predict_page(self, image_path: Path, *, prompt: str | None = None) -> PageTranscription:
        """Transcribe a single preprocessed exam page verbatim."""
        ...
