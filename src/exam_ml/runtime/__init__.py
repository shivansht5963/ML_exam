"""Compute runtime detection, path resolution, and neutral artifact storage."""

from __future__ import annotations

from exam_ml.runtime.context import HardwareInfo, RuntimeContext, detect_runtime_name
from exam_ml.runtime.storage import (
    ArtifactStore,
    HuggingFaceArtifactStore,
    LocalArtifactStore,
    S3ArtifactStore,
    create_artifact_store,
)

__all__ = [
    "ArtifactStore",
    "HardwareInfo",
    "HuggingFaceArtifactStore",
    "LocalArtifactStore",
    "RuntimeContext",
    "S3ArtifactStore",
    "create_artifact_store",
    "detect_runtime_name",
]
