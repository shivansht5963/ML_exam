"""Confidence scoring and threshold routing helpers."""

from __future__ import annotations

from exam_ml.models.base import ConfidenceTier


def classify_confidence(
    score: float,
    *,
    auto_approve_threshold: float = 0.88,
    escalate_threshold: float = 0.65,
) -> ConfidenceTier:
    """Map a normalized [0, 1] confidence score to an operational review tier."""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Confidence score must be in [0.0, 1.0], got {score}")
    if escalate_threshold > auto_approve_threshold:
        raise ValueError("escalate_threshold cannot exceed auto_approve_threshold")
    if score >= auto_approve_threshold:
        return ConfidenceTier.AUTO_APPROVED
    if score >= escalate_threshold:
        return ConfidenceTier.ESCALATE
    return ConfidenceTier.FLAGGED_FOR_TEACHER
