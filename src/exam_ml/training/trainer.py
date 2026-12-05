"""Training orchestrator contract for compute-agnostic QLoRA runs."""

from __future__ import annotations

from dataclasses import dataclass

from exam_ml.config.schemas import ExamMLConfig
from exam_ml.runtime.context import RuntimeContext
from exam_ml.runtime.storage import ArtifactStore


@dataclass(frozen=True)
class TrainRunSummary:
    """Metadata produced by a completed fine-tuning job."""

    model_name: str
    runtime_name: str
    checkpoint_uri: str


def run_training(
    config: ExamMLConfig,
    context: RuntimeContext,
    store: ArtifactStore,
) -> TrainRunSummary:
    """Execute 4-bit QLoRA training across any RuntimeContext (Sprint 3)."""
    _ = store
    context.ensure_dirs()
    raise NotImplementedError(
        f"QLoRA training loop for {config.model.hf_model_id} on runtime={config.runtime.name} "
        "is scheduled for Sprint 3."
    )
