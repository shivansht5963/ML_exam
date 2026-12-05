"""Dataset manifest schemas and JSONL persistence helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

SplitName = Literal["train", "val", "test", "unassigned"]


class SampleRecord(BaseModel):
    """Single handwritten exam page metadata row inside a tracked JSONL manifest."""

    sample_id: str = Field(min_length=1)
    writer_id: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split: SplitName = "unassigned"
    diplomatic_text: str | None = None
    tags: list[str] = Field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(131_072), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[SampleRecord]:
    """Read a JSONL manifest file into validated SampleRecord models."""
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    records: list[SampleRecord] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            records.append(SampleRecord.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid manifest record at {path}:{line_no}: {exc}") from exc
    return records


def save_manifest(records: list[SampleRecord], path: Path) -> Path:
    """Write SampleRecord models deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records]
    payload = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(payload, encoding="utf-8")
    return path
