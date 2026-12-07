"""Unified Typer CLI for compute-agnostic exam_ml workflows."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from exam_ml.cli.common import bootstrap_runtime
from exam_ml.config.loader import load_config
from exam_ml.config.schemas import ExamMLConfig
from exam_ml.evaluation.metrics import compute_transcription_metrics
from exam_ml.models.vlm_reader import VLMReader
from exam_ml.preprocess.pipeline import PreprocessPipeline
from exam_ml.runtime.context import RuntimeContext, detect_runtime_name
from exam_ml.training.trainer import run_training

app = typer.Typer(no_args_is_help=True, help="Compute-agnostic handwritten exam ML CLI.")
console = Console()

RuntimeOpt = Annotated[str | None, typer.Option("--runtime", help="local|kaggle|colab|cloud")]
StorageOpt = Annotated[str | None, typer.Option("--storage", help="local|hf_hub|s3")]
ExperimentOpt = Annotated[
    str | None,
    typer.Option("--experiment", help="Preset in configs/experiment/"),
]
OverrideOpt = Annotated[
    list[str] | None,
    typer.Option("--override", help="Dot-notation override, e.g. train.epochs=5"),
]


def resolve_runtime_and_config(
    *,
    runtime: str | None = None,
    storage: str | None = None,
    model: str | None = None,
    experiment: str | None = None,
    overrides: list[str] | None = None,
) -> tuple[ExamMLConfig, RuntimeContext]:
    """Load validated config and construct RuntimeContext without side-effect storage init."""
    cfg = load_config(
        runtime=runtime or detect_runtime_name(),
        storage=storage,
        model=model,
        experiment=experiment,
        overrides=overrides,
    )
    return cfg, RuntimeContext(cfg)


def run_doctor_checks(runtime: str | None = None) -> dict[str, object]:
    """Collect environment, dependency, and resolved path diagnostics."""
    cfg, ctx = resolve_runtime_and_config(runtime=runtime)
    ctx.ensure_dirs()
    return {
        **ctx.summary_dict(),
        "opencv_installed": importlib.util.find_spec("cv2") is not None,
        "pillow_installed": importlib.util.find_spec("PIL") is not None,
        "huggingface_hub_installed": importlib.util.find_spec("huggingface_hub") is not None,
        "hf_token_configured": bool(ctx.get_secret("HF_TOKEN")),
        "model_default": cfg.model.hf_model_id,
    }


@app.command("doctor")
def doctor_cmd(runtime: RuntimeOpt = None) -> None:
    """Verify runtime paths, GPU/CUDA availability, and installed packages."""
    report = run_doctor_checks(runtime=runtime)
    typer.echo(json.dumps(report, indent=2))


@app.command("config")
def config_cmd(
    runtime: RuntimeOpt = None,
    storage: StorageOpt = None,
    experiment: ExperimentOpt = None,
    override: OverrideOpt = None,
) -> None:
    """Print the resolved configuration JSON for inspection."""
    cfg, _ = resolve_runtime_and_config(
        runtime=runtime,
        storage=storage,
        experiment=experiment,
        overrides=override,
    )
    typer.echo(cfg.model_dump_json(indent=2))


@app.command("preprocess")
def preprocess_cmd(
    input_path: Annotated[Path, typer.Argument(help="Input raw page image path")],
    output_path: Annotated[Path, typer.Argument(help="Output cleaned image path")],
    runtime: RuntimeOpt = None,
    override: OverrideOpt = None,
) -> None:
    """Run OpenCV page normalization on an exam image (Sprint 1 implementation)."""
    cfg, ctx = resolve_runtime_and_config(runtime=runtime, overrides=override)
    ctx.ensure_dirs()
    pipeline = PreprocessPipeline(cfg.preprocess)
    try:
        result = pipeline.run_page(input_path, output_path)
    except NotImplementedError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=2) from exc
    console.print(result)


@app.command("infer")
def infer_cmd(
    image_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    runtime: RuntimeOpt = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Model profile in configs/model/")
    ] = "qwen3_vl_4b_baseline",
    override: OverrideOpt = None,
    reference_file: Annotated[
        Path | None, typer.Option("--reference-file", exists=True, dir_okay=False, readable=True)
    ] = None,
) -> None:
    """Transcribe a page with pretrained Qwen and optionally score against a UTF-8 transcript."""
    reference = None
    if reference_file is not None:
        reference = reference_file.read_text(encoding="utf-8-sig").strip()
        if not reference:
            raise typer.BadParameter("Supply a nonempty transcript or omit --reference-file.")
    cfg, ctx = resolve_runtime_and_config(runtime=runtime, model=model, overrides=override)
    reader = VLMReader(cfg.model, device=ctx.resolve_device())
    try:
        result = reader.predict_page(image_path)
    except ImportError as exc:
        raise typer.BadParameter(f"Check the .[baseline] installation: {exc}") from exc
    report = result.model_dump()
    report["reference_text"] = reference
    report["metrics"] = None
    if reference is not None:
        prediction = result.predicted_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        report["metrics"] = compute_transcription_metrics(reference, prediction)
        report["metrics"]["page_exact_match_accuracy"] = int(reference == prediction)
    typer.echo(json.dumps(report, indent=2))


@app.command("train")
def train_cmd(
    runtime: RuntimeOpt = None,
    storage: StorageOpt = None,
    experiment: ExperimentOpt = "qwen3_vl_qlora",
    override: OverrideOpt = None,
) -> None:
    """Run compute-agnostic 4-bit QLoRA fine-tuning (Sprint 3 implementation)."""
    cfg, ctx, store = bootstrap_runtime(
        runtime=runtime,
        storage=storage,
        experiment=experiment,
        overrides=override,
    )
    try:
        summary = run_training(cfg, ctx, store)
    except NotImplementedError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=2) from exc
    console.print(summary)


@app.command("eval")
def eval_cmd(
    runtime: RuntimeOpt = None,
    experiment: ExperimentOpt = "baseline_compare",
    override: OverrideOpt = None,
) -> None:
    """Verify evaluation bundle paths and prepare an evaluation run directory."""
    cfg, ctx = resolve_runtime_and_config(
        runtime=runtime,
        experiment=experiment,
        overrides=override,
    )
    ctx.ensure_dirs()
    eval_root = ctx.eval_runs_dir()
    eval_root.mkdir(parents=True, exist_ok=True)
    typer.echo(
        json.dumps(
            {
                "status": "ready",
                "runtime": cfg.runtime.name,
                "model": cfg.model.hf_model_id,
                "eval_runs_dir": str(eval_root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
