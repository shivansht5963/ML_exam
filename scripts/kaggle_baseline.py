"""Kaggle notebook setup and display functions loaded from the checked-out commit."""

from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path

from IPython.display import HTML, display
from PIL import Image, ImageOps

repo = Path(__file__).resolve().parents[1]


def prepare_environment() -> str:
    """Prepare the isolated GPU environment and return its Python executable."""
    env_dir = Path("/tmp/exam-ml-qwen-fp16")
    model_python = str(env_dir / "bin" / "python")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env_dir)], check=True)
    pip = [sys.executable, "-I", "-m", "pip", "--python", model_python]
    subprocess.run(
        [
            *pip,
            "install",
            "--no-cache-dir",
            "torch==2.8.0",
            "torchvision==0.23.0",
            "--index-url",
            "https://download.pytorch.org/whl/cu126",
        ],
        check=True,
    )
    subprocess.run([*pip, "install", "--no-cache-dir", "-e", ".[baseline]"], cwd=repo, check=True)
    subprocess.run([*pip, "check"], check=True)
    subprocess.run(
        [
            model_python,
            "-I",
            "-c",
            "import torch; "
            "from transformers import AutoProcessor, Qwen3VLForConditionalGeneration; "
            "assert torch.cuda.is_available(), 'Enable a GPU in Kaggle Session options'; "
            "print('Qwen environment ready on', torch.cuda.get_device_name(0))",
        ],
        check=True,
    )

    return model_python


def preview_page(image_path: Path) -> Image.Image:
    if not image_path.is_file():
        raise FileNotFoundError(f"Set image_path to your attached handwritten page: {image_path}")
    with Image.open(image_path) as source:
        preview = ImageOps.exif_transpose(source).convert("RGB")
    preview.thumbnail((650, 850))
    return preview


def run_page(model_python: str, image_path: Path, reference: str = "") -> Path:
    """Run the current checkout, save its report, and show the side-by-side result."""
    repo_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    preview = preview_page(image_path)
    command = [
        model_python,
        "-I",
        "-m",
        "exam_ml.cli.infer",
        str(image_path),
        "--runtime",
        "kaggle",
    ]
    with tempfile.TemporaryDirectory() as scratch:
        if reference.strip():
            ref_path = Path(scratch) / "reference.txt"
            ref_path.write_text(reference, encoding="utf-8")
            command.extend(["--reference-file", str(ref_path)])
        # Keep model download progress and errors visible on stderr.
        result = json.loads(subprocess.check_output(command, cwd=repo, text=True, encoding="utf-8"))

    result["metadata"]["repo_commit"] = repo_commit
    run_dir = Path(tempfile.mkdtemp(prefix="qwen-baseline-", dir="/kaggle/working"))
    report = run_dir / "result.json"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", report)

    buffer = BytesIO()
    preview.save(buffer, format="JPEG")
    image_data = base64.b64encode(buffer.getvalue()).decode("ascii")
    transcript = html.escape(result["predicted_text"])
    display(
        HTML(
            '<div style="display:flex;gap:1em;align-items:flex-start">'
            '<img alt="Handwritten page" style="width:48%" '
            f'src="data:image/jpeg;base64,{image_data}">'
            f'<pre style="width:48%;white-space:pre-wrap">{transcript}</pre></div>'
        )
    )
    if result["metadata"]["reached_token_limit"]:
        print("The output reached the token limit. Check the last line for truncation.")
    metrics = result["metrics"]
    if metrics is None:
        print("Transcription only. Supply a human reference to measure accuracy, CER and WER.")
    else:
        print(f"Exact page accuracy: {metrics['page_exact_match_accuracy']:.0%}")
        print(f"Character error rate: {metrics['cer']:.2%}   Word error rate: {metrics['wer']:.2%}")
    return report


if __name__ == "__main__":
    # A complete dataset run can start in a fresh notebook with no Python cell state.
    subprocess.run(
        [prepare_environment(), "-I", "-m", "exam_ml.cli.gnhk", *sys.argv[1:]],
        cwd=repo,
        check=True,
    )
