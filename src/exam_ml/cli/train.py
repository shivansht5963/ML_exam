"""Module entrypoint for `python -m exam_ml.cli.train`."""

from __future__ import annotations

import typer

from exam_ml.cli.main import train_cmd

if __name__ == "__main__":
    typer.run(train_cmd)
