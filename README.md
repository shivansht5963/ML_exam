# `exam-ml`: Compute-Agnostic Handwritten Exam ML Engine

Standalone ML engineering repository for handwritten English exam page preprocessing, diplomatic full-page VLM transcription (`Qwen3-VL` / `Gemma 4`), confidence calibration, and Antigravity visual inspection bundles.

## Core Design Principles

1. **Compute-Agnostic Execution:** Kaggle, Google Colab, RunPod, and cloud GPUs are interchangeable runners—not dependencies. All logic lives inside `src/exam_ml/` and runs via unified CLI commands with `--runtime local|kaggle|colab|cloud`.
2. **Thin Launchers Only:** Notebooks in `notebooks/` clone the repo, `pip install -e .`, and invoke `python -m exam_ml.cli.<cmd>`. Never put core ML code inside `.ipynb` files.
3. **Config-Driven Architecture:** All paths, model IDs, preprocessing settings, and QLoRA hyperparameters live in composable YAML files under `configs/`, validated at startup with Pydantic.
4. **Neutral Artifact Storage:** Checkpoints and evaluation bundles sync via `ArtifactStore` (`local`, `hf_hub`, or `s3`), never locked inside `/kaggle/working`.
5. **Antigravity Visual Testing:** Evaluation runs export self-contained Visual Inspection Bundles (`artifacts/eval_runs/<run_id>/`) pairing handwritten images with `predictions.jsonl` and `review_sheet.md`.

## Repository Layout

- `src/exam_ml/` — Installable Python library (`config`, `runtime`, `data`, `preprocess`, `models`, `training`, `evaluation`, `cli`)
- `configs/` — Modular YAML configs (`runtime/`, `storage/`, `preprocess/`, `model/`, `train/`, `eval/`, `experiment/`)
- `data/` — Gitignored image datasets + Git-tracked JSONL manifests (`data/manifests/`)
- `notebooks/` — Thin launcher notebooks for Kaggle and Google Colab
- `scripts/` — Environment diagnostics (`doctor.py`) and helper scripts
- `tests/` — Deterministic CPU unit test suite (`pytest`)

## Quickstart (Local Development)

```powershell
# 1. Install editable package locally (use --no-deps if offline with system packages)
pip install -e ".[dev,vision]"

# 2. Check environment & resolved config paths
python scripts/doctor.py --runtime local

# 3. Run lint & unit tests
python -m ruff check src tests scripts
python -m pytest -q

# 4. Inspect composed config for any runtime or experiment
python -m exam_ml.cli.main config --runtime kaggle --experiment qwen3_vl_qlora
```

## Running on Kaggle Without Depending on Kaggle

1. Push your changes from local to GitHub (`git push origin main`).
2. Open `notebooks/01_kaggle_launcher.ipynb` on Kaggle (GPU `T4 x2`, **Save & Run All** commit mode).
3. Cell 1 clones this repo and runs `pip install -e ".[train]" --no-deps` (or full install).
4. Cell 2 runs the exact same CLI with `--runtime kaggle`:
   ```bash
   python -m exam_ml.cli.train --runtime kaggle --experiment qwen3_vl_qlora
   ```
5. Switching to Colab or a Cloud GPU later requires **zero code changes**—just change `--runtime colab` or `--runtime cloud`.
