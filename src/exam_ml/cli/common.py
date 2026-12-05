"""Shared CLI configuration and runtime wiring helpers."""

from __future__ import annotations

from exam_ml.config.loader import load_config
from exam_ml.config.schemas import ExamMLConfig
from exam_ml.runtime.context import RuntimeContext, detect_runtime_name
from exam_ml.runtime.storage import ArtifactStore, create_artifact_store


def bootstrap_runtime(
    *,
    runtime: str | None = None,
    storage: str | None = None,
    model: str | None = None,
    experiment: str | None = None,
    overrides: list[str] | None = None,
) -> tuple[ExamMLConfig, RuntimeContext, ArtifactStore]:
    """Load validated config, initialize RuntimeContext, and construct ArtifactStore."""
    config = load_config(
        runtime=runtime or detect_runtime_name(),
        storage=storage,
        model=model,
        experiment=experiment,
        overrides=overrides,
    )
    context = RuntimeContext(config)
    store = create_artifact_store(config, context)
    return config, context, store
