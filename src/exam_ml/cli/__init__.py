"""Unified CLI entrypoints for local, Kaggle, Colab, and cloud execution."""

from exam_ml.cli.main import app, resolve_runtime_and_config

__all__ = ["app", "resolve_runtime_and_config"]
