"""Unit tests for CER/WER transcription metrics and confidence routing tiers."""

from __future__ import annotations

import pytest

from exam_ml.evaluation.metrics import (
    character_error_rate,
    compute_transcription_metrics,
    extract_deleted_spans,
    word_error_rate,
)
from exam_ml.models.base import ConfidenceTier
from exam_ml.models.confidence import classify_confidence


def test_cer_and_wer_exact_calculations() -> None:
    assert character_error_rate("hello", "hello") == 0.0
    assert word_error_rate("hello world", "hello world") == 0.0

    # "cat" -> "cut" is 1 substitution out of 3 chars, 1 word out of 1 word
    assert character_error_rate("cat", "cut") == pytest.approx(1 / 3)
    assert word_error_rate("the cat sat", "the cut sat") == pytest.approx(1 / 3)

    # Empty reference edge cases
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "abc") == 1.0
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "word") == 1.0


def test_diplomatic_deleted_span_extraction() -> None:
    text = "Mitochondria is [del]the power[/del] an organelle [del]in cells[/del]."
    assert extract_deleted_spans(text) == ["the power", "in cells"]

    summary = compute_transcription_metrics(
        "Energy [del]ATP[/del] molecule",
        "Energy [del]ATP[/del] moleucle",
    )
    assert summary["ref_del_count"] == 1
    assert summary["hyp_del_count"] == 1
    assert 0.0 < float(summary["cer"]) < 0.2


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.95, ConfidenceTier.AUTO_APPROVED),
        (0.88, ConfidenceTier.AUTO_APPROVED),
        (0.87, ConfidenceTier.ESCALATE),
        (0.65, ConfidenceTier.ESCALATE),
        (0.64, ConfidenceTier.FLAGGED_FOR_TEACHER),
        (0.0, ConfidenceTier.FLAGGED_FOR_TEACHER),
    ],
)
def test_confidence_tier_routing(score: float, expected: ConfidenceTier) -> None:
    assert classify_confidence(score) == expected


def test_confidence_rejects_invalid_scores() -> None:
    with pytest.raises(ValueError):
        classify_confidence(-0.01)
    with pytest.raises(ValueError):
        classify_confidence(1.01)
    with pytest.raises(ValueError):
        classify_confidence(0.8, auto_approve_threshold=0.5, escalate_threshold=0.7)
