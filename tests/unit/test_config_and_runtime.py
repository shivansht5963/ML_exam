"""Unit tests for config composition, validation, runtime profiles, and artifact storage."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from exam_ml.config.loader import load_config
from exam_ml.config.schemas import EvalConfig, PreprocessConfig
from exam_ml.runtime.context import RuntimeContext
from exam_ml.runtime.storage import LocalArtifactStore, create_artifact_store


@pytest.mark.parametrize(
    ("runtime_name", "expected_precision"),
    [
        ("local", "fp32"),
        ("kaggle", "fp16"),
        ("colab", "fp16"),
        ("cloud", "bf16"),
    ],
)
def test_runtime_profiles_load_cleanly(runtime_name: str, expected_precision: str) -> None:
    cfg = load_config(runtime=runtime_name)
    assert cfg.runtime.name == runtime_name
    assert cfg.runtime.precision == expected_precision


def test_experiment_and_dot_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_REPO_ID", "org/private-exam-ml")
    cfg = load_config(
        runtime="kaggle",
        storage="hf_hub",
        experiment="qwen3_vl_qlora",
        overrides=["train.epochs=7", "model.max_new_tokens=512"],
    )
    assert cfg.storage.backend == "hf_hub"
    assert cfg.storage.hf_repo_id == "org/private-exam-ml"
    assert cfg.train.epochs == 7
    assert cfg.model.max_new_tokens == 512


def test_schema_validation_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        PreprocessConfig(min_edge_px=1200, max_edge_px=800)

    with pytest.raises(ValidationError):
        EvalConfig(auto_approve_threshold=0.60, escalate_threshold=0.80)


def test_runtime_context_and_local_artifact_store_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(
        runtime="local",
        overrides=[
            f"runtime.work_dir={tmp_path.as_posix()}",
            "runtime.artifact_dir=custom_artifacts",
        ],
    )
    ctx = RuntimeContext(cfg, project_root=tmp_path)
    ctx.ensure_dirs()
    assert ctx.artifact_dir == (tmp_path / "custom_artifacts").resolve()
    assert ctx.eval_runs_dir() == (tmp_path / "custom_artifacts" / "eval_runs").resolve()

    store = create_artifact_store(cfg, ctx)
    assert isinstance(store, LocalArtifactStore)

    src_dir = tmp_path / "checkpoint_src"
    src_dir.mkdir()
    (src_dir / "adapter.json").write_text('{"r": 16}', encoding="utf-8")

    pushed_uri = store.push_directory(src_dir, "checkpoints/epoch_1")
    assert Path(pushed_uri).is_dir()

    restored_dir = tmp_path / "restored"
    store.pull_directory("checkpoints/epoch_1", restored_dir)
    assert (restored_dir / "adapter.json").read_text(encoding="utf-8") == '{"r": 16}'


def test_local_artifact_store_is_lazy_on_init(tmp_path: Path) -> None:
    lazy_root = tmp_path / "never_created" / "store"
    store = LocalArtifactStore(lazy_root)
    assert store.root_dir == lazy_root.resolve()
    assert not lazy_root.exists()


def test_local_artifact_store_rejects_traversal(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "store")
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="Unsafe remote artifact key"):
        store.push_directory(src_dir, "../escape")
