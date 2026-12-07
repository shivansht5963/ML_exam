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

Open the saved Kaggle notebook with Internet and a GPU enabled. The current launcher uses one code cell that fetches the branch, sets up the environment and runs inference. Its default dataset mode fetches three consecutive labeled test pages from the [GNHK page-level dataset](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel). Set `PAGES` and the zero-based `OFFSET` at the top of the cell. For one custom page, select `MODE = "single"` and set `IMAGE_PATH` and optional `REFERENCE`.

For an existing notebook with older cells, replace the old workflow with this single cell. It also works after a kernel restart.

```bash
%%bash
set -eu
repo=/kaggle/working/ML_exam
branch=qwen-kaggle-baseline
if [ ! -d "$repo/.git" ]; then
    git clone --depth 1 --branch "$branch" https://github.com/shivansht5963/ML_exam.git "$repo"
fi
cd "$repo"
git fetch --depth 1 origin "$branch"
git switch --detach FETCH_HEAD
python scripts/kaggle_baseline.py --pages 3 --offset 0
```

Each dataset run writes the page images, `predictions.jsonl` (original reference, prediction, row identity, model metadata and scores for each page) and `summary.json` under a new `/kaggle/working/qwen-gnhk-*` directory. Qwen loads once per batch. Overall CER and WER divide total edits by total reference characters and words, respectively. Exact page accuracy is the fraction of pages that match. A failed run retains completed rows and does not publish a completed summary.

The baseline uses pretrained Qwen3-VL-4B-Instruct with FP16 weights, greedy decoding, a 1.5-megapixel processor budget and up to 2,048 output tokens. It transcribes handwritten answers and answer numbers. Match the prompt's conventions for deletions and insertions when writing your reference.

Exact page accuracy is 100% for an identical transcription and 0% otherwise. Scoring ignores surrounding whitespace and treats Windows and Unix line endings equally. CER counts character edits (including internal spaces and line breaks) per reference character. WER counts word edits per reference word using whitespace tokenization. Both preserve case, punctuation and edit markup. Lower error rates are better and insertions can push an error rate above 100%. Scores apply to this page.

To run the same command from a CUDA machine with the editable `.[baseline]` extra installed:

```bash
python -m exam_ml.cli.infer page.jpg --reference-file reference.txt
```
