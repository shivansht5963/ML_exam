"""Preprocessing pipeline contract for exam page image normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exam_ml.config.schemas import PreprocessConfig


@dataclass(frozen=True)
class PreprocessResult:
    """Output artifact paths and quality diagnostics from page preprocessing."""

    source_path: Path
    output_path: Path
    width: int
    height: int
    applied_steps: tuple[str, ...]


class PreprocessPipeline:
    """Sprint 1 OpenCV pipeline interface (perspective, illumination, lines, privacy mask)."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config

    def run_page(self, image_path: Path, output_path: Path) -> PreprocessResult:
        """Process a single raw exam sheet image into a normalized image."""
        raise NotImplementedError(
            "OpenCV preprocessing stages are scheduled for Sprint 1 "
            f"(target output: {output_path} from {image_path})."
        )
