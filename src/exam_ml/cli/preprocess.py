"""Module entrypoint for `python -m exam_ml.cli.preprocess`."""

from __future__ import annotations

import typer

from exam_ml.cli.main import preprocess_cmd

if __name__ == "__main__":
    typer.run(preprocess_cmd)
