"""Compute-agnostic runtime environment, path resolution, and secret access."""

from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exam_ml.config.loader import find_project_root
from exam_ml.config.schemas import ExamMLConfig


def detect_runtime_name() -> str:
    """Infer execution environment without hardcoding platform assumptions in callers."""
    explicit = os.environ.get("EXAM_ML_RUNTIME")
    if explicit in {"local", "kaggle", "colab", "cloud"}:
        return explicit
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    return "local"


@dataclass(frozen=True)
class HardwareInfo:
    """Snapshot of CPU/GPU capabilities in the current runner."""

    os_name: str
    python_version: str
    torch_installed: bool
    cuda_available: bool
    gpu_count: int
    gpu_names: tuple[str, ...]


def detect_hardware() -> HardwareInfo:
    """Inspect Python and CUDA availability safely without requiring PyTorch."""
    torch_installed = importlib.util.find_spec("torch") is not None
    cuda_available = False
    gpu_count = 0
    gpu_names: tuple[str, ...] = ()
    if torch_installed:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            gpu_names = tuple(torch.cuda.get_device_name(i) for i in range(gpu_count))
    return HardwareInfo(
        os_name=platform.platform(),
        python_version=platform.python_version(),
        torch_installed=torch_installed,
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        gpu_names=gpu_names,
    )


class RuntimeContext:
    """Resolved workspace directories, device selection, and secret lookup."""

    def __init__(self, config: ExamMLConfig, *, project_root: Path | None = None) -> None:
        self.config = config
        self.project_root = (project_root or find_project_root()).resolve()
        self.work_dir = self._resolve_dir(config.runtime.work_dir, anchor=self.project_root)
        self.data_dir = self._resolve_dir(config.runtime.data_dir, anchor=self.work_dir)
        self.artifact_dir = self._resolve_dir(config.runtime.artifact_dir, anchor=self.work_dir)
        self.cache_dir = self._resolve_dir(config.runtime.cache_dir, anchor=self.work_dir)

    @staticmethod
    def _resolve_dir(raw: str, *, anchor: Path) -> Path:
        candidate = Path(raw)
        return candidate.resolve() if candidate.is_absolute() else (anchor / candidate).resolve()

    def ensure_dirs(self) -> None:
        """Create writable working, artifact, and cache directories."""
        for path in (self.work_dir, self.artifact_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)
        if self.config.runtime.name == "local":
            self.data_dir.mkdir(parents=True, exist_ok=True)

    def eval_runs_dir(self) -> Path:
        """Return directory where evaluation inspection bundles are saved."""
        return self.artifact_dir / self.config.eval.bundle_dir_name

    def checkpoints_dir(self) -> Path:
        """Return local directory where model checkpoints/adapters are staged."""
        return self.artifact_dir / "checkpoints"

    def resolve_device(self) -> str:
        """Resolve 'auto' into 'cuda' or 'cpu' based on runner hardware."""
        if self.config.runtime.device != "auto":
            return self.config.runtime.device
        return "cuda" if detect_hardware().cuda_available else "cpu"

    def get_secret(self, name: str, default: str | None = None) -> str | None:
        """Read secret from environment variables or optional Kaggle/Colab stores."""
        env_val = os.environ.get(name)
        if env_val:
            return env_val

        backend = self.config.runtime.secret_backend
        if backend == "kaggle":
            try:
                from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

                val = UserSecretsClient().get_secret(name)
                if val:
                    return str(val)
            except Exception:
                pass
        elif backend == "colab":
            try:
                from google.colab import userdata  # type: ignore[import-not-found]

                val = userdata.get(name)
                if val:
                    return str(val)
            except Exception:
                pass
        return default

    def summary_dict(self) -> dict[str, Any]:
        """Return non-sensitive runtime metadata for logs and diagnostics."""
        hw = detect_hardware()
        return {
            "runtime": self.config.runtime.name,
            "storage_backend": self.config.storage.backend,
            "project_root": str(self.project_root),
            "work_dir": str(self.work_dir),
            "data_dir": str(self.data_dir),
            "artifact_dir": str(self.artifact_dir),
            "resolved_device": self.resolve_device(),
            "precision": self.config.runtime.precision,
            "torch_installed": hw.torch_installed,
            "cuda_available": hw.cuda_available,
            "gpu_count": hw.gpu_count,
            "gpu_names": list(hw.gpu_names),
        }
