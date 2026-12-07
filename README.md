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

## Run the Qwen baseline on Kaggle

1. Import `notebooks/01_kaggle_launcher.ipynb` from the GitHub branch `qwen-kaggle-baseline` once and save your Kaggle notebook. If upgrading an older copy, keep your image path and reference, import the updated launcher into the same notebook, then restore those values.
2. Enable a GPU and Internet in the notebook settings. Attach a handwritten page using **Add Input** and copy its path into `image_path`.
3. Optionally paste a human transcript into `reference` before looking at the prediction. Run the cells in order. The final cell displays the image beside Qwen's text.
4. Save the notebook version to retain the JSON report shown in the output. Each run records the prediction, available scores, image hash, prompt, model revision, repository commit and inference settings.

For later runs, open the same saved notebook and use **Run All**. Its first code cell checks out the latest commit on `qwen-kaggle-baseline`, prints that commit, and loads the setup and run functions from that checkout. Your input settings live in the notebook. Within a running session you can change images and rerun just the input and transcription cells to use the same code version.

The baseline uses pretrained Qwen3-VL-4B-Instruct with FP16 weights, greedy decoding, a 1.5-megapixel processor budget and up to 2,048 output tokens. It transcribes handwritten answers and answer numbers. Match the prompt's conventions for deletions and insertions when writing your reference.

Exact page accuracy is 100% for an identical transcription and 0% otherwise. Scoring ignores surrounding whitespace and treats Windows and Unix line endings equally. CER counts character edits (including internal spaces and line breaks) per reference character. WER counts word edits per reference word using whitespace tokenization. Both preserve case, punctuation and edit markup. Lower error rates are better and insertions can push an error rate above 100%. Scores apply to this page.

To run the same command from a CUDA machine with the editable `.[baseline]` extra installed:

```bash
python -m exam_ml.cli.infer page.jpg --reference-file reference.txt
```
