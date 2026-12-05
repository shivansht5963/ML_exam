"""Module entrypoint for `python -m exam_ml.cli.infer`."""

from __future__ import annotations

import typer

from exam_ml.cli.main import infer_cmd

if __name__ == "__main__":
    typer.run(infer_cmd)
