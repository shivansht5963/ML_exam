"""Unit tests for Antigravity Visual Inspection Bundles and CLI entrypoints."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from exam_ml.cli.main import app
from exam_ml.evaluation.bundle import InspectionItem, export_inspection_bundle
from exam_ml.models.base import ConfidenceTier, TranscriptionResult


def test_export_inspection_bundle_creates_review_artifacts(tmp_path: Path) -> None:
    raw_img = tmp_path / "raw_page.png"
    cleaned_img = tmp_path / "cleaned_page.png"
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(raw_img)
    Image.new("L", (64, 64), color=240).save(cleaned_img)

    prediction = TranscriptionResult(
        sample_id="page_01",
        image_path=str(raw_img),
        predicted_text="Photosinthesis [del]is[/del] occurs in plants.",
        confidence_score=0.78,
        confidence_tier=ConfidenceTier.ESCALATE,
        model_name="Qwen/Qwen3-VL-4B-Instruct",
        latency_ms=420.5,
    )
    item = InspectionItem.from_prediction(
        prediction,
        cleaned_image_path=str(cleaned_img),
        baseline_text="Photosynthesis occurs in plants.",
    )

    bundle_dir = export_inspection_bundle(
        [item],
        tmp_path / "eval_runs",
        run_id="smoke_run",
        copy_images=True,
    )

    jsonl_path = bundle_dir / "predictions.jsonl"
    review_path = bundle_dir / "review_sheet.md"
    assert jsonl_path.is_file()
    assert review_path.is_file()
    assert (bundle_dir / "images" / "raw" / "001_page_01.png").is_file()
    assert (bundle_dir / "images" / "cleaned" / "001_page_01.png").is_file()

    saved_row = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
    assert saved_row["sample_id"] == "page_01"
    assert saved_row["confidence_tier"] == "ESCALATE"

    review_md = review_path.read_text(encoding="utf-8")
    assert "Photosinthesis [del]is[/del] occurs in plants." in review_md
    assert "Baseline Output" in review_md


def test_cli_config_and_eval_commands(tmp_path: Path) -> None:
    runner = CliRunner()

    cfg_res = runner.invoke(
        app,
        ["config", "--runtime", "kaggle", "--experiment", "qwen3_vl_qlora"],
    )
    assert cfg_res.exit_code == 0, cfg_res.output
    parsed_cfg = json.loads(cfg_res.output)
    assert parsed_cfg["runtime"]["name"] == "kaggle"
    assert parsed_cfg["runtime"]["precision"] == "fp16"

    eval_res = runner.invoke(
        app,
        [
            "eval",
            "--runtime",
            "local",
            "--override",
            f"runtime.artifact_dir={(tmp_path / 'artifacts').as_posix()}",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    eval_payload = json.loads(eval_res.output)
    assert eval_payload["status"] == "ready"
    assert (tmp_path / "artifacts" / "eval_runs").is_dir()


def test_doctor_script_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "doctor.py"), "--runtime", "local"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["runtime"] == "local"
    assert payload["pillow_installed"] is True
