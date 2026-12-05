"""Export Visual Inspection Bundles so Antigravity can audit image vs prediction."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from exam_ml.models.base import ConfidenceTier, TranscriptionResult


class InspectionItem(BaseModel):
    """Single row inside an Antigravity Visual Inspection Bundle."""

    sample_id: str
    raw_image_path: str
    cleaned_image_path: str | None = None
    model_name: str
    predicted_text: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_tier: ConfidenceTier
    latency_ms: float = Field(default=0.0, ge=0.0)
    baseline_text: str | None = None

    @classmethod
    def from_prediction(
        cls,
        prediction: TranscriptionResult,
        *,
        cleaned_image_path: str | None = None,
        baseline_text: str | None = None,
    ) -> InspectionItem:
        return cls(
            sample_id=prediction.sample_id,
            raw_image_path=prediction.image_path,
            cleaned_image_path=cleaned_image_path,
            model_name=prediction.model_name,
            predicted_text=prediction.predicted_text,
            confidence_score=prediction.confidence_score,
            confidence_tier=prediction.confidence_tier,
            latency_ms=prediction.latency_ms,
            baseline_text=baseline_text,
        )


def _copy_if_present(src_str: str | None, dest_dir: Path, suffix: str) -> str | None:
    if not src_str:
        return None
    src = Path(src_str)
    if not src.is_file():
        return src_str
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{suffix}{src.suffix}"
    shutil.copy2(src, target)
    return target.as_posix()


def export_inspection_bundle(
    items: list[InspectionItem],
    output_dir: Path,
    *,
    run_id: str | None = None,
    copy_images: bool = True,
) -> Path:
    """Write predictions.jsonl and review_sheet.md into a self-contained eval folder."""
    resolved_run = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    bundle_dir = (output_dir / resolved_run).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    exported: list[InspectionItem] = []
    for idx, item in enumerate(items, start=1):
        if copy_images:
            raw_copied = _copy_if_present(
                item.raw_image_path,
                bundle_dir / "images" / "raw",
                f"{idx:03d}_{item.sample_id}",
            )
            cleaned_copied = _copy_if_present(
                item.cleaned_image_path,
                bundle_dir / "images" / "cleaned",
                f"{idx:03d}_{item.sample_id}",
            )
            exported.append(
                item.model_copy(
                    update={
                        "raw_image_path": raw_copied or item.raw_image_path,
                        "cleaned_image_path": cleaned_copied,
                    }
                )
            )
        else:
            exported.append(item)

    jsonl_lines = [entry.model_dump_json() for entry in exported]
    (bundle_dir / "predictions.jsonl").write_text(
        "\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""),
        encoding="utf-8",
    )

    md_lines = [
        f"# Visual Inspection Bundle: `{resolved_run}`",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Samples:** {len(exported)}",
        "",
        "Use this sheet with Antigravity to compare the handwritten image against model text,",
        "check for silent spelling auto-correction, and audit `[del]...[/del]` strikethroughs.",
        "",
    ]
    for entry in exported:
        md_lines.extend(
            [
                f"## Sample `{entry.sample_id}`",
                "",
                f"- **Model:** `{entry.model_name}` | "
                f"**Confidence:** `{entry.confidence_score:.3f}` "
                f"(`{entry.confidence_tier.value}`) | **Latency:** `{entry.latency_ms:.1f} ms`",
                f"- **Raw Image:** `{entry.raw_image_path}`",
            ]
        )
        if entry.cleaned_image_path:
            md_lines.append(f"- **Cleaned Image:** `{entry.cleaned_image_path}`")
        md_lines.extend(
            [
                "",
                "### Model Output",
                "```text",
                entry.predicted_text,
                "```",
            ]
        )
        if entry.baseline_text is not None:
            md_lines.extend(
                [
                    "### Baseline Output",
                    "```text",
                    entry.baseline_text,
                    "```",
                ]
            )
        md_lines.append("")

    (bundle_dir / "review_sheet.md").write_text("\n".join(md_lines), encoding="utf-8")
    return bundle_dir
