"""Composable YAML configuration loader with runtime/experiment selection and overrides."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from exam_ml.config.schemas import ExamMLConfig

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")
_CONFIG_GROUPS = ("runtime", "storage", "preprocess", "model", "train", "eval")


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing configs/base.yaml or pyproject.toml."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "configs" / "base.yaml").is_file():
            return candidate
    pkg_root = Path(__file__).resolve().parents[3]
    if (pkg_root / "configs" / "base.yaml").is_file():
        return pkg_root
    raise FileNotFoundError(
        f"Could not find configs/base.yaml from {origin} or package ancestor {pkg_root}"
    )


def _interpolate_env(value: Any) -> Any:
    """Expand ${VAR:default} placeholders in YAML string values."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name, default = match.group(1), match.group(2)
            return os.environ.get(var_name, default or "")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(raw).__name__}")
    return _interpolate_env(raw)


def _set_dot_path(target: dict[str, Any], dot_key: str, raw_value: str | Any) -> None:
    parts = [part.strip() for part in dot_key.split(".") if part.strip()]
    if not parts:
        raise ValueError(f"Invalid empty override key: {dot_key!r}")
    cursor = target
    for part in parts[:-1]:
        node = cursor.get(part)
        if not isinstance(node, dict):
            node = {}
            cursor[part] = node
        cursor = node
    parsed = yaml.safe_load(raw_value) if isinstance(raw_value, str) else raw_value
    cursor[parts[-1]] = parsed


def load_config(
    *,
    config_dir: Path | None = None,
    runtime: str | None = None,
    storage: str | None = None,
    preprocess: str | None = None,
    model: str | None = None,
    train: str | None = None,
    eval_profile: str | None = None,
    experiment: str | None = None,
    overrides: list[str] | dict[str, Any] | None = None,
) -> ExamMLConfig:
    """Compose base.yaml, experiment presets, config groups, and dot-notation overrides."""
    root = config_dir.resolve() if config_dir is not None else find_project_root() / "configs"
    base_data = _load_yaml(root / "base.yaml")
    defaults = base_data.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("configs/base.yaml 'defaults' must be a mapping")

    selected: dict[str, str] = {
        group: str(defaults.get(group, "")) for group in _CONFIG_GROUPS
    }
    experiment_overrides: dict[str, Any] = {}
    if experiment:
        exp_data = _load_yaml(root / "experiment" / f"{experiment}.yaml")
        for group in _CONFIG_GROUPS:
            if group in exp_data and exp_data[group]:
                selected[group] = str(exp_data[group])
        raw_exp_overrides = exp_data.get("overrides", {})
        if isinstance(raw_exp_overrides, dict):
            experiment_overrides = raw_exp_overrides

    explicit = {
        "runtime": runtime or os.environ.get("EXAM_ML_RUNTIME"),
        "storage": storage or os.environ.get("EXAM_ML_STORAGE"),
        "preprocess": preprocess,
        "model": model,
        "train": train,
        "eval": eval_profile,
    }
    for group, value in explicit.items():
        if value:
            selected[group] = value

    composed: dict[str, Any] = {"project": base_data.get("project", {})}
    for group in _CONFIG_GROUPS:
        profile_name = selected[group]
        if not profile_name:
            raise ValueError(f"No profile selected for config group {group!r}")
        composed[group] = _load_yaml(root / group / f"{profile_name}.yaml")

    for key, val in experiment_overrides.items():
        _set_dot_path(composed, key, val)

    if isinstance(overrides, dict):
        for key, val in overrides.items():
            _set_dot_path(composed, key, val)
    elif isinstance(overrides, list):
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Override {item!r} must use 'section.key=value' format")
            key, val = item.split("=", 1)
            _set_dot_path(composed, key, val)

    return ExamMLConfig.model_validate(composed)
