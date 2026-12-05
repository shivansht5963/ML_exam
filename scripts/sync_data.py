"""Sync raw/processed dataset folders through the configured ArtifactStore."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import typer  # noqa: E402

from exam_ml.cli.common import bootstrap_runtime  # noqa: E402

app = typer.Typer(help="Push or pull data directories via ArtifactStore.")


@app.command()
def push(
    local_dir: Annotated[Path, typer.Argument(help="Local directory to push")],
    remote_key: Annotated[str, typer.Argument(help="Logical remote key, e.g. datasets/v1")],
    runtime: Annotated[str | None, typer.Option("--runtime")] = None,
    storage: Annotated[str | None, typer.Option("--storage")] = None,
) -> None:
    """Upload a local dataset directory to the configured ArtifactStore."""
    _, _, store = bootstrap_runtime(runtime=runtime, storage=storage)
    uri = store.push_directory(local_dir, remote_key)
    typer.echo(f"Pushed {local_dir} -> {uri}")


@app.command()
def pull(
    remote_key: Annotated[str, typer.Argument(help="Logical remote key, e.g. datasets/v1")],
    target_dir: Annotated[Path, typer.Argument(help="Destination directory")],
    runtime: Annotated[str | None, typer.Option("--runtime")] = None,
    storage: Annotated[str | None, typer.Option("--storage")] = None,
) -> None:
    """Download a dataset directory from the configured ArtifactStore."""
    _, _, store = bootstrap_runtime(runtime=runtime, storage=storage)
    dest = store.pull_directory(remote_key, target_dir)
    typer.echo(f"Pulled {remote_key} -> {dest}")


if __name__ == "__main__":
    app()
