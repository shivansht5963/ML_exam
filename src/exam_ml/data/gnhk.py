"""Fetch paired page photos and transcripts from the GNHK page-level test split."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image

DATASET = "radhakrishnadeshpande/gnhk-pagelevel"


@dataclass(frozen=True)
class LabeledPage:
    row_index: int
    filename: str
    image_path: Path
    reference: str
    revision: str


def load_test_pages(directory: Path, offset: int, count: int) -> Iterator[LabeledPage]:
    if offset < 0 or count < 1:
        raise ValueError("offset must be nonnegative and count must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    end = offset + count
    revision = None
    while offset < end:
        length = min(100, end - offset)
        query = urlencode(
            dict(dataset=DATASET, config="default", split="test", offset=offset, length=length)
        )
        with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as reply:
            batch = json.load(reply)
            current_revision = reply.headers.get("X-Revision", "")
        if revision is not None and revision != current_revision:
            raise ValueError("Dataset revision changed during the run. Start a fresh run.")
        revision = current_revision
        if end > batch["num_rows_total"]:
            raise ValueError(
                f"Requested through row {end - 1}, but test has "
                f"{batch['num_rows_total']} rows (numbered from zero)."
            )
        if len(batch["rows"]) != length:
            raise ValueError(f"Incomplete dataset response at test row {offset}.")
        for entry in batch["rows"]:
            row = entry["row"]
            if (
                entry["row_idx"] != offset
                or not isinstance(row["text"], str)
                or not row["text"].strip()
            ):
                raise ValueError(f"Missing or mismatched reference at test row {offset}.")
            path = directory / f"test-{offset:04d}.jpg"
            with urlopen(row["image"]["src"], timeout=60) as source:
                path.write_bytes(source.read())
            with Image.open(path) as image:
                image.verify()
            yield LabeledPage(offset, row["filename"], path, row["text"], revision)
            offset += 1
