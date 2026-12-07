"""Validated Pydantic v2 configuration schemas for exam_ml."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    """Top-level project identity and reproducibility settings."""

    name: str = "exam-ml"
    seed: int = Field(default=42, ge=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class RuntimeConfig(BaseModel):
    """Compute-platform settings separating local, Kaggle, Colab, and cloud runners."""

    name: Literal["local", "kaggle", "colab", "cloud"] = "local"
    work_dir: str = "."
    data_dir: str = "data"
    artifact_dir: str = "artifacts"
    cache_dir: str = ".cache/exam_ml"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"
    num_workers: int = Field(default=2, ge=0, le=64)
    secret_backend: Literal["env", "kaggle", "colab"] = "env"


class StorageConfig(BaseModel):
    """Neutral artifact and checkpoint synchronization configuration."""

    backend: Literal["local", "hf_hub", "s3"] = "local"
    hf_repo_id: str | None = None
    hf_repo_type: Literal["model", "dataset"] = "model"
    s3_bucket: str | None = None
    s3_prefix: str = "exam-ml"
    s3_endpoint_url: str | None = None


class PreprocessConfig(BaseModel):
    """Deterministic OpenCV preprocessing parameters."""

    min_edge_px: int = Field(default=300, ge=64, le=2048)
    max_edge_px: int = Field(default=1000, ge=128, le=4096)
    enable_perspective_warp: bool = True
    enable_shadow_normalization: bool = True
    enable_ruled_line_suppression: bool = True
    header_mask_ratio: float = Field(default=0.12, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _validate_edge_bounds(self) -> PreprocessConfig:
        if self.min_edge_px > self.max_edge_px:
            raise ValueError(
                f"min_edge_px ({self.min_edge_px}) must be <= max_edge_px ({self.max_edge_px})"
            )
        return self


class ModelConfig(BaseModel):
    """Full-page VLM reader configuration."""

    name: str = "qwen3_vl_4b"
    family: Literal["qwen3_vl", "gemma4"] = "qwen3_vl"
    hf_model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    revision: str | None = None
    max_image_pixels: int = Field(default=1_572_864, ge=65_536)
    quantization: Literal["none", "4bit", "8bit"] = "4bit"
    max_new_tokens: int = Field(default=1024, ge=64, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    diplomatic_prompt: str = (
        "Transcribe this handwritten English exam sheet verbatim. "
        "Preserve exact student misspellings and grammar without auto-correcting. "
        "Wrap crossed-out words or lines in [del]...[/del] and insertions in ^...^."
    )


class TrainConfig(BaseModel):
    """QLoRA fine-tuning hyperparameters."""

    lora_r: int = Field(default=16, ge=4, le=256)
    lora_alpha: int = Field(default=32, ge=4, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1e-1)
    epochs: int = Field(default=3, ge=1, le=100)
    batch_size: int = Field(default=1, ge=1, le=128)
    grad_accum_steps: int = Field(default=8, ge=1, le=256)
    train_on_responses_only: bool = True
    resume_from: str = "auto"
    save_every_epochs: int = Field(default=1, ge=1, le=20)


class EvalConfig(BaseModel):
    """Antigravity Visual Inspection Bundle and confidence routing configuration."""

    bundle_dir_name: str = "eval_runs"
    copy_images: bool = True
    include_side_by_side: bool = True
    auto_approve_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    escalate_threshold: float = Field(default=0.65, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> EvalConfig:
        if self.escalate_threshold > self.auto_approve_threshold:
            raise ValueError(
                f"escalate_threshold ({self.escalate_threshold}) must be <= "
                f"auto_approve_threshold ({self.auto_approve_threshold})"
            )
        return self


class ExamMLConfig(BaseModel):
    """Complete resolved configuration for any exam_ml run."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
