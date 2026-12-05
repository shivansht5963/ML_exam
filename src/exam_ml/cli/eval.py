"""Module entrypoint for `python -m exam_ml.cli.eval`."""

from __future__ import annotations

import typer

from exam_ml.cli.main import eval_cmd

if __name__ == "__main__":
    typer.run(eval_cmd)
