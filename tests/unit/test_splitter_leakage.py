"""Unit tests for dataset manifests and writer-disjoint split guarantees."""

from __future__ import annotations

from pathlib import Path

import pytest

from exam_ml.data.manifest import SampleRecord, load_manifest, save_manifest, sha256_file
from exam_ml.data.splitter import split_by_writer


def test_manifest_roundtrip_and_sha256(tmp_path: Path) -> None:
    img = tmp_path / "page1.png"
    img.write_bytes(b"fake-png-bytes")
    digest = sha256_file(img)

    records = [
        SampleRecord(
            sample_id="s1",
            writer_id="w1",
            image_path="raw/page1.png",
            sha256=digest,
            diplomatic_text="The quick [del]fox[/del] dog.",
            tags=["cursive"],
        )
    ]
    manifest_path = tmp_path / "manifests" / "sample.jsonl"
    save_manifest(records, manifest_path)
    loaded = load_manifest(manifest_path)
    assert loaded == records


def test_split_by_writer_prevents_leakage() -> None:
    digest = "a" * 64
    records = [
        SampleRecord(
            sample_id=f"s_{w}_{p}",
            writer_id=f"writer_{w}",
            image_path=f"raw/w{w}_p{p}.png",
            sha256=digest,
        )
        for w in range(10)
        for p in range(3)
    ]

    split_a = split_by_writer(records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=123)
    split_b = split_by_writer(records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=123)
    assert split_a == split_b

    writers_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in split_a:
        assert rec.split in writers_by_split
        writers_by_split[rec.split].add(rec.writer_id)

    assert all(writers_by_split.values())
    assert writers_by_split["train"].isdisjoint(writers_by_split["val"])
    assert writers_by_split["train"].isdisjoint(writers_by_split["test"])
    assert writers_by_split["val"].isdisjoint(writers_by_split["test"])


def test_split_by_writer_rejects_insufficient_writers() -> None:
    records = [
        SampleRecord(sample_id="s1", writer_id="w1", image_path="a.png", sha256="b" * 64),
        SampleRecord(sample_id="s2", writer_id="w1", image_path="b.png", sha256="b" * 64),
    ]
    with pytest.raises(ValueError, match="Need at least 3 unique writers"):
        split_by_writer(records)
