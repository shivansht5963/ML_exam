# Dataset Layout & Versioning Rules

- **Never commit raw images or binaries to Git.**
- Place raw photos/scans inside `data/raw/` (gitignored).
- Place OpenCV-cleaned images inside `data/interim/` (gitignored).
- Place formatted training datasets inside `data/processed/` (gitignored).
- **Commit only lightweight manifests** (`data/manifests/*.jsonl`) recording `sample_id`, `writer_id`, relative `image_path`, `sha256`, `split`, and optional `diplomatic_text`.
- Always assign splits using `exam_ml.data.splitter.split_by_writer()` so the same student's handwriting never leaks across `train`, `val`, and `test`.
