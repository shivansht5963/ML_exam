"""Evaluate a range of labeled GNHK test pages using a single Qwen reader."""

import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from exam_ml.config.loader import load_config
from exam_ml.data.gnhk import DATASET, load_test_pages
from exam_ml.evaluation.metrics import compute_transcription_metrics
from exam_ml.models.vlm_reader import VLMReader


def run(
    pages: Annotated[int, typer.Option(min=1)] = 3,
    offset: Annotated[int, typer.Option(min=0)] = 0,
    output_dir: Path = Path("/kaggle/working"),
) -> None:
    cfg = load_config(runtime="kaggle", model="qwen3_vl_4b_baseline")
    reader = VLMReader(cfg.model, device="cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="qwen-gnhk-", dir=output_dir))
    print(f"Saving this run to {folder}", flush=True)
    totals = Counter()
    samples = load_test_pages(folder / "images", offset, pages)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for page in samples:
            prediction = reader.predict_page(page.image_path)
            reference = page.reference.replace("\r\n", "\n").replace("\r", "\n").strip()
            hypothesis = prediction.predicted_text.replace("\r\n", "\n").replace("\r", "\n").strip()
            scores = compute_transcription_metrics(reference, hypothesis)
            record = dict(
                prediction.model_dump(),
                row_index=page.row_index,
                filename=page.filename,
                reference_text=page.reference,
                metrics=scores,
                dataset=DATASET,
                split="test",
                dataset_revision=page.revision,
                repo_commit=commit,
            )
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            totals.update(
                {
                    k: scores[k]
                    for k in (
                        "char_edits",
                        "word_edits",
                        "reference_chars",
                        "reference_words",
                        "page_exact_match_accuracy",
                    )
                }
            )
            print(
                f"{page.filename}  CER {scores['cer']:.2%}  WER {scores['wer']:.2%}  "
                f"exact {scores['page_exact_match_accuracy']:.0%}",
                flush=True,
            )
            if page.row_index == offset:
                print(
                    f"First page reference:\n{reference}\nQwen transcription:\n{hypothesis}",
                    flush=True,
                )
    summary = dict(
        dataset=DATASET,
        split="test",
        offset=offset,
        pages=pages,
        repo_commit=commit,
        model=cfg.model.hf_model_id,
        model_revision=cfg.model.revision,
        cer=totals["char_edits"] / totals["reference_chars"],
        wer=totals["word_edits"] / totals["reference_words"],
        page_exact_match_accuracy=totals["page_exact_match_accuracy"] / pages,
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Across {pages} pages: CER {summary['cer']:.2%}, WER {summary['wer']:.2%}, "
        f"exact page accuracy {summary['page_exact_match_accuracy']:.2%}"
    )


if __name__ == "__main__":
    typer.run(run)
